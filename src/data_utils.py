"""
data_utils.py - Dataset download, inspection, label mapping, lineage linking,
group-aware splitting and integrity checks for the neuro_mri project.

Design rules implemented here
-----------------------------
* Only RELATIVE paths (relative to config.PROJECT_ROOT) are ever stored.
* Nothing about the datasets (folder names, counts, sizes, IDs) is assumed; it
  is all discovered from the files on disk.
* Corrupt images, unsupported extensions, empty folders and exact duplicate
  files are detected and reported, never silently dropped.
* Splitting is done on GROUPS (augmented copies + their original, subject IDs,
  exact-duplicate files) so that no group is ever spread across splits.
"""
from __future__ import annotations

import hashlib
import os
import random
import re
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

try:  # works when the project root is on sys.path (notebooks do this)
    from src import config
except ImportError:  # pragma: no cover - allows `python src/data_utils.py`
    import config  # type: ignore


# =========================================================================== #
# Generic helpers
# =========================================================================== #
def set_seed(seed: int = config.SEED) -> None:
    """Seed python, numpy and (if installed) torch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def ensure_dirs() -> None:
    """Create all project folders if they do not exist."""
    for d in [
        config.RAW_DIR, config.PROCESSED_DIR, config.METADATA_DIR,
        config.MODELS_DIR, config.RESULTS_DIR, config.FIGURES_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)


def rel_path(p) -> str:
    """Return `p` as a POSIX path relative to the project root."""
    return Path(p).resolve().relative_to(config.PROJECT_ROOT.resolve()).as_posix()


def abs_path(rel: str) -> Path:
    """Inverse of rel_path: project-relative string -> absolute Path."""
    return config.PROJECT_ROOT / rel


def normalize_text(s: str) -> str:
    """Lower-case and keep only a-z0-9 (e.g. 'Very Mild-Demented' -> 'verymilddemented')."""
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def save_fig(fig, name: str, subdir: str = "", dpi: int = 200) -> Path:
    """Save a matplotlib figure under figures/<subdir>/<name>.png."""
    out_dir = config.FIGURES_DIR / subdir if subdir else config.FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}.png"
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    print(f"[saved] {rel_path(out)}")
    return out


# =========================================================================== #
# Download
# =========================================================================== #
def download_kaggle_dataset(handle: str) -> Path:
    """Download a Kaggle dataset with kagglehub and return the local folder."""
    import kagglehub  # imported lazily so the module works without it

    print(f"[download] {handle} ...")
    path = Path(kagglehub.dataset_download(handle))
    print(f"[download] finished: {handle}")
    return path


def copy_to_raw(src: Path, raw_subdir: str, overwrite: bool = False) -> Path:
    """Copy a downloaded dataset into data/raw/<raw_subdir>/ (skips if present)."""
    dest = config.RAW_DIR / raw_subdir
    already = dest.exists() and any(dest.rglob("*"))
    if already and not overwrite:
        print(f"[copy] data/raw/{raw_subdir} already populated - skipping copy.")
        return dest
    print(f"[copy] copying into data/raw/{raw_subdir} (this can take a while) ...")
    shutil.copytree(src, dest, dirs_exist_ok=True)
    return dest


def dataset_root(source: str) -> Path:
    """Folder under data/raw/ that holds the files of `source`."""
    return config.RAW_DIR / config.DATASETS[source]["raw_subdir"]


# =========================================================================== #
# Folder structure / inventory
# =========================================================================== #
def _count_images(d: Path) -> int:
    return sum(1 for f in d.rglob("*") if f.is_file() and f.suffix.lower() in config.IMAGE_EXTENSIONS)


def folder_tree(root: Path, max_depth: int = 4) -> str:
    """Printable folder tree with the (recursive) number of images per folder."""
    root = Path(root)
    if not root.exists():
        return f"[missing] {root}"
    lines = [f"{root.name}/  ({_count_images(root)} images)"]

    def walk(d: Path, depth: int, prefix: str) -> None:
        if depth > max_depth:
            return
        subdirs = sorted(x for x in d.iterdir() if x.is_dir() and not x.name.startswith("."))
        for i, sd in enumerate(subdirs):
            last = i == len(subdirs) - 1
            lines.append(f"{prefix}{'└── ' if last else '├── '}{sd.name}/  ({_count_images(sd)} images)")
            walk(sd, depth + 1, prefix + ("    " if last else "│   "))

    walk(root, 1, "")
    return "\n".join(lines)


def find_empty_dirs(root: Path) -> List[str]:
    """Folders (relative to project root) that contain no files at all (recursively)."""
    empty = []
    for d in sorted(Path(root).rglob("*")):
        if d.is_dir() and not any(f.is_file() for f in d.rglob("*")):
            empty.append(rel_path(d))
    return empty


def file_md5(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def inspect_image(path: Path, verify: bool = True) -> dict:
    """Read width/height/mode safely. Never raises: corrupt files are flagged."""
    try:
        if verify:
            with Image.open(path) as im:
                im.verify()  # integrity check (does not decode pixel data fully)
        with Image.open(path) as im:
            width, height = im.size
            mode = im.mode
        if width <= 0 or height <= 0:
            raise ValueError("empty image")
        return dict(width=width, height=height, mode=mode, is_corrupt=False, error="")
    except Exception as exc:  # noqa: BLE001 - we want to catch everything here
        return dict(width=np.nan, height=np.nan, mode=None, is_corrupt=True, error=str(exc)[:120])


def build_inventory(source: str, verify: bool = config.VERIFY_IMAGES, compute_hash: bool = True) -> pd.DataFrame:
    """
    Scan data/raw/<source>/ and return one row per file with:
    path, folder parts, extension, size, image width/height/mode, corrupt flag, md5.
    """
    root = dataset_root(source)
    if not root.exists():
        raise FileNotFoundError(f"{rel_path(root)} not found. Run notebook 01 first.")
    files = sorted(p for p in root.rglob("*") if p.is_file() and not p.name.startswith("."))
    if not files:
        raise ValueError(f"{rel_path(root)} is empty - nothing to inventory.")

    rows = []
    for p in tqdm(files, desc=f"Inventory [{source}]"):
        ext = p.suffix.lower()
        parts = p.relative_to(root).parts
        row = dict(
            source_dataset=source,
            image_path=rel_path(p),
            folder_parts="/".join(parts[:-1]),
            parent_folder=parts[-2] if len(parts) > 1 else "",
            filename=p.name,
            ext=ext,
            size_bytes=p.stat().st_size,
            is_supported_ext=ext in config.IMAGE_EXTENSIONS,
            width=np.nan, height=np.nan, mode=None, is_corrupt=False, error="", md5=None,
        )
        if row["is_supported_ext"]:
            row.update(inspect_image(p, verify=verify))
            if compute_hash and not row["is_corrupt"]:
                row["md5"] = file_md5(p)
        rows.append(row)
    return pd.DataFrame(rows)


def load_or_build_inventory(sources: Optional[Sequence[str]] = None, force: bool = False) -> pd.DataFrame:
    """Load data/metadata/file_inventory.csv or (re)build it for all `sources`."""
    sources = list(sources or config.SOURCE_NAMES)
    if config.FILE_INVENTORY_CSV.exists() and not force:
        inv = pd.read_csv(config.FILE_INVENTORY_CSV, keep_default_na=False, na_values=[""])
        if set(sources) <= set(inv["source_dataset"].unique()):
            print(f"[inventory] loaded cached {rel_path(config.FILE_INVENTORY_CSV)} ({len(inv):,} files)")
            return inv
    inv = pd.concat([build_inventory(s) for s in sources], ignore_index=True)
    inv.to_csv(config.FILE_INVENTORY_CSV, index=False)
    print(f"[inventory] saved {rel_path(config.FILE_INVENTORY_CSV)} ({len(inv):,} files)")
    return inv


def find_duplicates(inv: pd.DataFrame) -> pd.DataFrame:
    """Exact duplicate files (same MD5), within and across datasets."""
    d = inv.dropna(subset=["md5"])
    dup = d[d.duplicated("md5", keep=False)].copy()
    if dup.empty:
        return pd.DataFrame(columns=["md5", "n_copies", "n_sources", "source_dataset", "image_path"])
    dup["n_copies"] = dup.groupby("md5")["image_path"].transform("size")
    dup["n_sources"] = dup.groupby("md5")["source_dataset"].transform("nunique")
    return dup.sort_values(["md5", "image_path"])[
        ["md5", "n_copies", "n_sources", "source_dataset", "image_path"]
    ].reset_index(drop=True)


# =========================================================================== #
# Metadata derivation (label / augmentation / view / patient)
# =========================================================================== #
def map_unified_label(source: str, original_label: str) -> Optional[str]:
    """Apply config.LABEL_RULES to a folder name. Returns None if nothing matches."""
    norm = normalize_text(original_label)
    for keyword, unified in config.LABEL_RULES.get(source, []):
        if keyword in norm:
            return unified
    return None


def detect_augmented(folder_parts: str, filename: str) -> Optional[bool]:
    """True/False if the path says 'augmented'/'original'; None if it says neither."""
    text = f"{folder_parts}/{filename}".lower()
    if any(k in text for k in config.AUGMENTED_KEYWORDS):
        return True
    if any(k in text for k in config.ORIGINAL_KEYWORDS):
        return False
    return None


def infer_view(folder_parts: str, filename: str) -> str:
    """Imaging view found in the path ('axial', 'sagittal', ...) or 'unknown'."""
    text = f"{folder_parts}/{filename}".lower()
    for kw, view in config.VIEW_KEYWORDS.items():
        if kw in text:
            return view
    return "unknown"


def extract_patient_id(source: str, folder_parts: str, filename: str) -> Optional[str]:
    """Apply config.PATIENT_ID_REGEX[source] (one capture group). None if unavailable."""
    pattern = config.PATIENT_ID_REGEX.get(source)
    if not pattern:
        return None
    m = re.search(pattern, f"{folder_parts}/{filename}")
    return m.group(1) if m else None


# =========================================================================== #
# Augmented -> original lineage (perceptual hashing)
# =========================================================================== #
def _dhash_variants(path: Path, hash_size: int = config.DHASH_SIZE) -> np.ndarray:
    """dHash bits for [image, h-flipped, v-flipped] -> bool array (3, hash_size**2)."""
    with Image.open(path) as im:
        g = np.asarray(im.convert("L"))
    out = []
    for arr in (g, np.fliplr(g), np.flipud(g)):
        small = cv2.resize(arr, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
        out.append((small[:, 1:] > small[:, :-1]).flatten())
    return np.stack(out)


def compute_dhashes(rel_paths: Sequence[str], use_cache: bool = True) -> Dict[str, np.ndarray]:
    """dHash variants for many images with a small on-disk cache. Returns {rel_path: (3, 64) bool}."""
    cache: Dict[str, np.ndarray] = {}
    if use_cache and config.DHASH_CACHE_NPZ.exists():
        z = np.load(config.DHASH_CACHE_NPZ, allow_pickle=False)
        cache = dict(zip(z["paths"].tolist(), z["bits"]))
    missing = [p for p in rel_paths if p not in cache]
    for p in tqdm(missing, desc="dHash"):
        try:
            cache[p] = _dhash_variants(abs_path(p))
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] could not hash {p}: {exc}")
    if missing and use_cache and cache:
        keys = list(cache.keys())
        np.savez_compressed(config.DHASH_CACHE_NPZ, paths=np.array(keys), bits=np.stack([cache[k] for k in keys]))
    return {p: cache[p] for p in rel_paths if p in cache}


def _strip_aug_suffix(stem: str) -> str:
    """'img_001_aug_3' -> 'img_001'. Only called for names that contain 'aug'."""
    return re.sub(r"[_\-\s]*aug.*$", "", stem, flags=re.IGNORECASE)


def link_augmented_to_originals(
    df: pd.DataFrame,
    max_distance: int = config.DHASH_MAX_DISTANCE,
    use_filename: bool = config.LINK_USE_FILENAME,
    use_hash: bool = config.LINK_USE_DHASH,
) -> pd.DataFrame:
    """
    Link each augmented image to the original image it was derived from.

    `df` must contain ONE source dataset with columns:
        image_path, filename, original_label, is_augmented
    Returns one row per augmented image:
        image_path, original_image_path (None if unlinked), link_method,
        link_distance (nearest dHash distance, even if above the threshold)
    Matching is restricted to originals with the same original_label.
    """
    orig = df[~df["is_augmented"]]
    aug = df[df["is_augmented"]]
    res = pd.DataFrame({
        "image_path": aug["image_path"].values,
        "original_image_path": None,
        "link_method": "unlinked",
        "link_distance": np.nan,
    }).set_index("image_path")
    if aug.empty:
        return res.reset_index()

    # ---- Step 1: file-name based (only when the name literally contains 'aug') ----
    if use_filename:
        by_stem: Dict[tuple, List[str]] = {}
        for p, fn, lab in zip(orig["image_path"], orig["filename"], orig["original_label"]):
            by_stem.setdefault((lab, Path(fn).stem.lower()), []).append(p)
        n_linked = 0
        for p, fn, lab in zip(aug["image_path"], aug["filename"], aug["original_label"]):
            stem = Path(fn).stem.lower()
            if "aug" not in stem:
                continue
            cands = by_stem.get((lab, _strip_aug_suffix(stem)), [])
            if len(cands) == 1:  # only accept unambiguous matches
                res.loc[p, ["original_image_path", "link_method"]] = [cands[0], "filename"]
                n_linked += 1
        print(f"[link] file-name matching linked {n_linked:,} augmented images")

    # ---- Step 2: perceptual hash nearest neighbour inside the same class ----
    if use_hash:
        todo = aug[res.loc[aug["image_path"], "link_method"].values == "unlinked"]
        if not todo.empty:
            hashes = compute_dhashes(list(orig["image_path"]) + list(todo["image_path"]))
            n_linked = 0
            for label, g in todo.groupby("original_label"):
                o = orig[(orig["original_label"] == label) & orig["image_path"].isin(hashes)]
                g = g[g["image_path"].isin(hashes)]
                if o.empty or g.empty:
                    continue
                o_paths = o["image_path"].tolist()
                O = np.concatenate([hashes[p].astype(np.float32) for p in o_paths])  # (m*3, 64)
                owner = np.repeat(np.arange(len(o_paths)), 3)
                O_sum = O.sum(1)
                g_paths = g["image_path"].tolist()
                A = np.stack([hashes[p][0] for p in g_paths]).astype(np.float32)  # (n, 64)
                for start in range(0, len(A), config.LINK_CHUNK_SIZE):
                    chunk = A[start:start + config.LINK_CHUNK_SIZE]
                    dist = chunk.sum(1)[:, None] + O_sum[None, :] - 2.0 * chunk @ O.T  # Hamming
                    best = dist.argmin(1)
                    best_d = dist[np.arange(len(chunk)), best]
                    for k, (b, d) in enumerate(zip(best, best_d)):
                        p = g_paths[start + k]
                        res.loc[p, "link_distance"] = float(d)
                        if d <= max_distance:
                            res.loc[p, ["original_image_path", "link_method"]] = [o_paths[owner[b]], "dhash"]
                            n_linked += 1
            print(f"[link] dHash matching linked {n_linked:,} augmented images (max distance {max_distance})")

    return res.reset_index()


# =========================================================================== #
# Grouping & splitting
# =========================================================================== #
def build_groups(df: pd.DataFrame, key_col: str = "group_key", md5_col: str = "md5") -> pd.Series:
    """
    Union-find grouping: rows sharing `group_key` OR the same file MD5 end up in
    the same group. Returns a Series of group ids ('G000001', ...).
    """
    n = len(df)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for col in (key_col, md5_col):
        first: Dict[str, int] = {}
        for i, v in enumerate(df[col].tolist()):
            if v is None or (isinstance(v, float) and np.isnan(v)):
                continue
            if v in first:
                union(first[v], i)
            else:
                first[v] = i

    roots = [find(i) for i in range(n)]
    relabel: Dict[int, str] = {}
    out = []
    for r in roots:
        if r not in relabel:
            relabel[r] = f"G{len(relabel) + 1:06d}"
        out.append(relabel[r])
    return pd.Series(out, index=df.index, name="group_id")


def assign_group_splits(
    df: pd.DataFrame,
    group_col: str = "group_id",
    ratios: Optional[Dict[str, float]] = None,
    seed: int = config.SEED,
    strata_cols: Sequence[str] = ("source_dataset", "unified_label"),
) -> pd.Series:
    """
    Group-aware, stratified split.

    Whole groups are assigned to train/val/test, separately inside each
    (source_dataset, unified_label) stratum, so every split contains every class
    of every dataset (when the data allow it) and per-dataset evaluation is
    possible. Assignment is greedy on image counts to approximate `ratios`.
    """
    ratios = ratios or config.SPLIT_RATIOS
    names = list(ratios)
    rng = np.random.default_rng(seed)

    agg = {"n": ("image_path", "size")}
    agg.update({c: (c, "first") for c in strata_cols})
    gtab = df.groupby(group_col, sort=True).agg(**agg)

    conflicts = df.groupby(group_col)[list(strata_cols)].nunique().gt(1).any(axis=1)
    if conflicts.any():
        print(f"[warn] {int(conflicts.sum())} group(s) mix different {list(strata_cols)} values "
              "(e.g. identical files with different labels). They are placed by their first row.")

    split_of: Dict[str, str] = {}
    for _, sub in gtab.groupby(list(strata_cols), sort=True):
        ids = sub.index.to_numpy().copy()
        rng.shuffle(ids)
        sizes = sub["n"].to_dict()
        total = float(sub["n"].sum())
        target = {s: ratios[s] * total for s in names}
        got = {s: 0 for s in names}
        for gid in ids:
            s = max(names, key=lambda k: target[k] - got[k])
            split_of[gid] = s
            got[s] += sizes[gid]
    return df[group_col].map(split_of).rename("split")


def verify_split_integrity(df: pd.DataFrame, group_col: str = "group_id") -> Dict[str, object]:
    """
    Leakage checks on rows that belong to train/val/test. Returns a dict of
    results and prints a PASS/FAIL line per check.
    """
    d = df[df["split"].isin(config.SPLITS)]
    checks: Dict[str, object] = {}
    checks["groups_spanning_multiple_splits"] = int((d.groupby(group_col)["split"].nunique() > 1).sum())
    md5 = d.dropna(subset=["md5"]).groupby("md5")["split"].nunique()
    checks["identical_files_across_splits"] = int((md5 > 1).sum())

    has_o = d["original_image_path"].notna() & (d["original_image_path"].astype(str) != "")
    aug = d[d["is_augmented"] & has_o]
    split_of_path = d.set_index("image_path")["split"]
    o_split = aug["original_image_path"].map(split_of_path)
    checks["augmented_with_original_in_other_split"] = int((o_split.notna() & (o_split != aug["split"])).sum())

    pid = d.dropna(subset=["patient_id"])
    checks["patient_ids_spanning_splits"] = (
        int((pid.groupby(["source_dataset", "patient_id"])["split"].nunique() > 1).sum()) if len(pid) else 0
    )
    checks["empty_splits"] = [s for s in config.SPLITS if (d["split"] == s).sum() == 0]

    ok = True
    for name, val in checks.items():
        passed = (val == 0) if isinstance(val, int) else (len(val) == 0)
        ok &= passed
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {val}")
    checks["all_passed"] = ok
    return checks


def check_relative_paths(df: pd.DataFrame, cols: Iterable[str] = ("image_path", "original_image_path")) -> bool:
    """True if no path column contains a drive letter, leading slash or backslash."""
    bad = 0
    for c in cols:
        s = df[c].dropna().astype(str)
        s = s[s != ""]
        bad += int(s.str.contains(r"^[A-Za-z]:|^/|\\", regex=True).sum())
    print(f"[{'PASS' if bad == 0 else 'FAIL'}] relative paths only ({bad} offending values)")
    return bad == 0


# =========================================================================== #
# Plot helper
# =========================================================================== #
def plot_sample_grid(df: pd.DataFrame, group_cols: Sequence[str], n: int = 6, max_rows: int = 12,
                     seed: int = config.SEED, title: str = ""):
    """One row of `n` random sample images per distinct combination of `group_cols`."""
    import matplotlib.pyplot as plt

    groups = list(df.groupby(list(group_cols)))[:max_rows]
    if not groups:
        print("[plot] nothing to show.")
        return None
    fig, axes = plt.subplots(len(groups), n, figsize=(2.0 * n, 2.2 * len(groups)), squeeze=False)
    for r, (key, g) in enumerate(groups):
        picks = g.sample(min(n, len(g)), random_state=seed)["image_path"].tolist()
        for c in range(n):
            ax = axes[r][c]
            ax.axis("off")
            if c < len(picks):
                try:
                    with Image.open(abs_path(picks[c])) as im:
                        ax.imshow(im.convert("L"), cmap="gray")
                except Exception:  # noqa: BLE001
                    ax.text(0.5, 0.5, "unreadable", ha="center", va="center")
            if c == 0:
                label = " / ".join(map(str, key)) if isinstance(key, tuple) else str(key)
                ax.set_title(f"{label} (n={len(g):,})", fontsize=8, loc="left")
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig