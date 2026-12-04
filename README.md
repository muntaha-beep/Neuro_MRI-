# An Explainable and Robust Deep Learning Framework for Multi-Class Neurological Disease Classification from Brain MRI Images with Vision-Language Model Comparison

> **Research use only.** This is an academic experimental study on public, retrospective MRI datasets. It is **not** a clinically validated diagnostic tool, and Grad-CAM regions are *model attention regions*, not clinically validated biomarkers.

## 1. Goal

Classify brain MRI images into four unified classes:

1. Healthy
2. Alzheimer's Disease
3. Parkinson's Disease
4. Multiple Sclerosis

The study (i) integrates three public Kaggle datasets, (ii) compares a Custom CNN, ResNet50, EfficientNetB0 and a Vision Transformer under identical conditions, (iii) tests robustness to missing visual information (test-time masking), (iv) explains predictions with Grad-CAM / Grad-CAM++, and (v) compares the trained models with a vision-capable LLM (zero-shot).

## 2. Datasets (public, Kaggle)

| Key | Dataset | Kaggle handle |
|---|---|---|
| `alzheimer` | Alzheimer's Disease MRI (original + augmented) | `uraninjo/augmented-alzheimer-mri-dataset` |
| `parkinson` | Preprocessed MRI images of Parkinson's disease | `irfan3464/preprocessed-mri-images-of-parkinson` |
| `ms` | Multiple Sclerosis MRI | `buraktaci/multiple-sclerosis` |

URLs: see `src/config.py`. Please read each dataset's licence / terms on Kaggle. **The images are not redistributed in this repository** (`data/raw/` is git-ignored); re-create them with notebook 01.

Unified label mapping (implemented as keyword rules in `src/config.py` and printed for verification in notebook 03):

| Source | Original label | Unified label |
|---|---|---|
| Alzheimer's | Non-Demented | Healthy |
| Alzheimer's | Very Mild / Mild / Moderate Demented | Alzheimer's Disease |
| Parkinson's | Control / Healthy | Healthy |
| Parkinson's | Parkinson's Disease | Parkinson's Disease |
| Multiple Sclerosis | Control / Healthy | Healthy |
| Multiple Sclerosis | Multiple Sclerosis | Multiple Sclerosis |

The original Alzheimer's severity labels are kept in the `original_label` column of the metadata.

## 3. Project structure

```
neuro_mri/
├── data/
│   ├── raw/          # downloaded images (git-ignored)
│   ├── processed/    # derived data (git-ignored)
│   └── metadata/     # master_metadata.csv and audit tables (tracked)
├── notebooks/
│   ├── 01_download_datasets.ipynb
│   ├── 02_explore_datasets.ipynb
│   ├── 03_create_unified_dataset.ipynb
│   ├── 04_train_models.ipynb            (to be created after dataset check)
│   ├── 05_evaluate_models.ipynb         (to be created)
│   ├── 06_robustness_masking.ipynb      (to be created)
│   ├── 07_gradcam_explanations.ipynb    (to be created)
│   └── 08_vlm_comparison.ipynb          (to be created)
├── src/
│   ├── config.py        # all paths and settings
│   ├── data_utils.py    # download, inventory, label mapping, grouping, split, checks
│   ├── datasets.py      (to be created)
│   ├── models.py        (to be created)
│   ├── train.py         (to be created)
│   ├── evaluate.py      (to be created)
│   ├── masking.py       (to be created)
│   ├── gradcam_utils.py (to be created)
│   └── vlm_utils.py     (to be created)
├── models/      # trained weights (git-ignored)
├── results/     # metrics, predictions, CSV results
├── figures/     # plots
├── requirements.txt
├── README.md
└── .gitignore
```

## 4. Setup

```bash
git clone <your-repo-url> neuro_mri
cd neuro_mri

python -m venv venv
# Windows (PowerShell):  .\venv\Scripts\Activate.ps1
# macOS / Linux:         source venv/bin/activate

pip install -r requirements.txt
```

Open the `neuro_mri` folder in VS Code, open a notebook and select the `venv` interpreter as the kernel. Each notebook locates the project root automatically and uses it as the working directory. All paths are **relative**, so the project runs on any computer.

For PyTorch with a specific CUDA version, install `torch`/`torchvision` first using the command from <https://pytorch.org/get-started/locally/>, then run `pip install -r requirements.txt`.

If Kaggle requests credentials, create an API token (Kaggle -> Settings -> API) and put `kaggle.json` in `~/.kaggle/` (or set `KAGGLE_USERNAME` / `KAGGLE_KEY`). Never commit credentials.

## 5. Run order

| Step | Notebook | Output |
|---|---|---|
| 1 | `01_download_datasets.ipynb` | `data/raw/*`, `data/metadata/dataset_download_info.json` |
| 2 | `02_explore_datasets.ipynb` | `data/metadata/file_inventory.csv`, `duplicate_files.csv`, `results/exploration_report.txt`, `figures/exploration/` |
| 3 | `03_create_unified_dataset.ipynb` | `data/metadata/master_metadata.csv`, `label_mapping.csv`, `augmentation_links.csv`, `split_groups.csv`, `results/dataset_split_summary.csv`, `figures/dataset/` |
| 4-8 | training, evaluation, robustness, Grad-CAM, VLM | created after the real dataset structure has been checked |

## 6. Data-handling rules (leakage prevention)

* Discovery, not assumption: folder names, class names, counts, sizes and extensions are read from the downloaded files.
* **Augmented Alzheimer's images stay with their original.** Lineage is recovered from file names (if they encode it) and otherwise by perceptual hashing within the same class folder. Augmented images whose original cannot be identified are marked `split = excluded` and never used.
* **Subject-level grouping** (e.g. axial + sagittal MS images of one subject) is used whenever subject IDs can be extracted (`PATIENT_ID_REGEX` in `src/config.py`). If IDs are unavailable, the split is image-level and this limitation must be reported.
* Byte-identical files (same MD5), also across datasets, always share a split.
* The split is stratified by (source dataset, unified class), uses one fixed seed, and is shared by all models.
* No augmentation before splitting; augmentation is applied to the training set only.
* The test set is never used for hyperparameter tuning.
* Corrupt images, unsupported files, empty folders and duplicates are reported, never silently dropped.

### Master metadata columns (`data/metadata/master_metadata.csv`)

`image_id, image_path, source_dataset, original_label, unified_label, patient_id, view, is_augmented, original_image_path, image_width, image_height, split`

All paths are relative to the project root. `split` is one of `train`, `val`, `test`, `excluded`.

## 7. Known limitations (to be completed after experiments)

* Subject IDs may be unavailable for some datasets, in which case images of one subject can fall in different splits (possible optimistic bias).
* Each disease class comes from a different source dataset, so disease and acquisition source are confounded; a dataset-source prediction experiment quantifies this.
* Public retrospective data only; no external clinical validation.

## 8. Reproducibility

* Fixed seed (`SEED = 42`) defines the data split; `EXPERIMENT_SEEDS = [42, 43, 44]` are used for repeated training runs.
* All settings live in `src/config.py`.
* The split is stored in `data/metadata/master_metadata.csv`, so it can be reused without re-running the notebooks.

## 9. Citation

If you use this code, please cite the paper (add reference here when available) and the three Kaggle datasets listed above.