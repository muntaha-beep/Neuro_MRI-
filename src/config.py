"""
config.py - Central configuration for the neuro_mri project.

Project: An Explainable and Robust Deep Learning Framework for Multi-Class
         Neurological Disease Classification from Brain MRI Images with
         Vision-Language Model Comparison.

Everything that other modules / notebooks need to agree on lives here:
project paths, image size, batch size, random seed, class names, model names,
split ratios and the rules used to map dataset-specific labels to the unified
four-class problem.

IMPORTANT
---------
* PROJECT_ROOT is computed from this file's location, so no absolute path is
  ever hard-coded. Every path written to a CSV is RELATIVE to PROJECT_ROOT.
* Nothing in this file assumes the internal folder names of the Kaggle
  datasets. The label rules below are *keyword rules* applied to the folder
  names that are discovered after download; notebook 03 prints the resulting
  mapping so you can verify it, and stops with a TODO message if any folder
  cannot be mapped.
"""
from pathlib import Path

# --------------------------------------------------------------------------- #
# 1. Project paths (all derived from this file's location)
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
METADATA_DIR = DATA_DIR / "metadata"

NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
SRC_DIR = PROJECT_ROOT / "src"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

# Metadata / result files produced by notebooks 01-03
DOWNLOAD_INFO_JSON = METADATA_DIR / "dataset_download_info.json"
FILE_INVENTORY_CSV = METADATA_DIR / "file_inventory.csv"
DUPLICATES_CSV = METADATA_DIR / "duplicate_files.csv"
LABEL_MAPPING_CSV = METADATA_DIR / "label_mapping.csv"
AUGMENTATION_LINKS_CSV = METADATA_DIR / "augmentation_links.csv"
SPLIT_GROUPS_CSV = METADATA_DIR / "split_groups.csv"
MASTER_METADATA_CSV = METADATA_DIR / "master_metadata.csv"
DHASH_CACHE_NPZ = METADATA_DIR / "dhash_cache.npz"
EXPLORATION_REPORT_TXT = RESULTS_DIR / "exploration_report.txt"
DATASET_SPLIT_SUMMARY_CSV = RESULTS_DIR / "dataset_split_summary.csv"

# Exact column order required for the master metadata CSV
MASTER_COLUMNS = [
    "image_id",
    "image_path",
    "source_dataset",
    "original_label",
    "unified_label",
    "patient_id",
    "view",
    "is_augmented",
    "original_image_path",
    "image_width",
    "image_height",
    "split",
]

# --------------------------------------------------------------------------- #
# 2. Kaggle datasets
# --------------------------------------------------------------------------- #
# Keys are the short source names that are written to the `source_dataset`
# column. `raw_subdir` is the folder under data/raw/ the files are copied to.
DATASETS = {
    "alzheimer": {
        "title": "Alzheimer's Disease MRI Dataset (original + augmented)",
        "url": "https://www.kaggle.com/datasets/uraninjo/augmented-alzheimer-mri-dataset",
        "handle": "uraninjo/augmented-alzheimer-mri-dataset",
        "raw_subdir": "alzheimer",
        "short": "alz",
    },
    "parkinson": {
        "title": "Preprocessed MRI Images of Parkinson's Disease",
        "url": "https://www.kaggle.com/datasets/irfan3464/preprocessed-mri-images-of-parkinson",
        "handle": "irfan3464/preprocessed-mri-images-of-parkinson",
        "raw_subdir": "parkinson",
        "short": "pd",
    },
    "ms": {
        "title": "Multiple Sclerosis MRI Dataset",
        "url": "https://www.kaggle.com/datasets/buraktaci/multiple-sclerosis",
        "handle": "buraktaci/multiple-sclerosis",
        "raw_subdir": "ms",
        "short": "ms",
    },
}
SOURCE_NAMES = list(DATASETS.keys())

# If True, files downloaded by kagglehub (stored in kagglehub's cache) are
# copied into data/raw/<dataset>/ so that every path in the metadata is a
# relative path inside this project.
COPY_KAGGLE_TO_RAW = True

# Image file extensions that are treated as images. Anything else is logged as
# an "unsupported file" in the inventory (never silently ignored).
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Run PIL integrity verification on every image while building the inventory.
VERIFY_IMAGES = True

# --------------------------------------------------------------------------- #
# 3. Unified four-class problem
# --------------------------------------------------------------------------- #
HEALTHY = "Healthy"
ALZHEIMER = "Alzheimer's Disease"
PARKINSON = "Parkinson's Disease"
MS = "Multiple Sclerosis"

CLASS_NAMES = [HEALTHY, ALZHEIMER, PARKINSON, MS]
NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {i: name for name, i in CLASS_TO_IDX.items()}

# Label rules: ordered (keyword, unified_label) pairs per source dataset.
# The folder name is normalised (lower-case, only a-z0-9 kept) and the FIRST
# rule whose keyword is contained in it wins. Order therefore matters, e.g.
# "nondemented" must be tested before "demented".
#
# These keywords encode the mapping requested in the project brief. They are
# NOT assumptions about the real folder names: notebook 03 prints which
# discovered folder was mapped to which class, and raises an error listing any
# folder that matched no rule. If a folder is unmapped, add a keyword here.
LABEL_RULES = {
    "alzheimer": [
        ("nondemented", HEALTHY),
        ("verymilddemented", ALZHEIMER),
        ("milddemented", ALZHEIMER),
        ("moderatedemented", ALZHEIMER),
    ],
    "parkinson": [
        ("control", HEALTHY),
        ("healthy", HEALTHY),
        ("normal", HEALTHY),
        ("parkinson", PARKINSON),
        ("pd", PARKINSON),
    ],
    "ms": [
        ("control", HEALTHY),
        ("healthy", HEALTHY),
        ("normal", HEALTHY),
        ("multiplesclerosis", MS),
        ("ms", MS),
    ],
}

# Keywords (looked for in the lower-cased folder path + file name) used to
# detect whether an image is an original or an augmented copy.
AUGMENTED_KEYWORDS = ("augment",)
ORIGINAL_KEYWORDS = ("original",)

# Keywords (looked for in the lower-cased folder path + file name) used to
# detect the imaging view. If none is found the view is stored as "unknown".
VIEW_KEYWORDS = {"axial": "axial", "sagittal": "sagittal", "coronal": "coronal"}

# --------------------------------------------------------------------------- #
# 4. Patient / subject ID extraction  (TODO - depends on real file names)
# --------------------------------------------------------------------------- #
# A regular expression with ONE capture group that extracts the subject ID from
# "<folder_parts>/<file name>" for each dataset. `None` means "patient IDs are
# not available", in which case notebook 03 falls back to the safest possible
# image-level split and clearly reports this limitation.
#
# TODO: after running notebook 02 (which prints file-name patterns), send me the
#       patterns. Do NOT guess a regex - a wrong regex would put different
#       subjects in the same group or, worse, silently fail to group images of
#       one subject.
PATIENT_ID_REGEX = {
    "alzheimer": None,
    "parkinson": None,
    "ms": None,
}

# --------------------------------------------------------------------------- #
# 5. Augmented -> original lineage (Alzheimer's dataset)
# --------------------------------------------------------------------------- #
# Augmented images must stay in the same split as the original they came from.
# Lineage is recovered in two steps (see data_utils.link_augmented_to_originals):
#   1. file-name based (only if the name literally contains an "aug" suffix)
#   2. perceptual difference-hash (dHash) nearest neighbour inside the same
#      class folder, also testing horizontally / vertically flipped originals.
LINK_USE_FILENAME = True
LINK_USE_DHASH = True
DHASH_SIZE = 8                 # 8x8 -> 64-bit hash
DHASH_MAX_DISTANCE = 6         # max Hamming distance (0-64) to accept a link
LINK_CHUNK_SIZE = 1000

# What to do with augmented images whose original could not be identified.
#   "exclude" -> split = "excluded" (kept in the metadata, never used for
#                training / validation / testing). This is the leakage-safe
#                choice and the default.
UNLINKED_AUGMENTED_POLICY = "exclude"

# --------------------------------------------------------------------------- #
# 6. Training / experiment settings (used by later notebooks)
# --------------------------------------------------------------------------- #
IMAGE_SIZE = 224               # square input, required by ViT-B/16
BATCH_SIZE = 32
NUM_WORKERS = 2
NUM_CHANNELS = 3               # grayscale MRI is replicated to 3 channels
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

SEED = 42                      # seed that defines the ONE fixed data split
EXPERIMENT_SEEDS = [42, 43, 44]  # >= 3 training seeds for mean +/- std

MODEL_NAMES = ["custom_cnn", "resnet50", "efficientnet_b0", "vit_b_16"]

# --------------------------------------------------------------------------- #
# 7. Train / validation / test split
# --------------------------------------------------------------------------- #
SPLITS = ["train", "val", "test"]
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
EXCLUDED_SPLIT = "excluded"    # value used for rows that are not used anywhere
assert abs(sum(SPLIT_RATIOS.values()) - 1.0) < 1e-9, "Split ratios must sum to 1."