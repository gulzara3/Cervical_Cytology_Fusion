# Reproducibility Guide

This document details every measure taken to make the reported experiments
independently reproducible, addressing the reviewers' Data Availability and
Reproducibility request.

## 1. Seeding
A single global seed (`SEED = 42`, `src/config.py::set_seed`) is applied to
Python `random`, NumPy, PyTorch (CPU and CUDA), and `cudnn.deterministic = True`.

## 2. Data split
- Stratified split into train (70%) / validation (15%) / test (15%) using
  `sklearn.train_test_split(random_state=42)`.
- The exact held-out test indices are saved to `results/test_idx.npy`, so the
  same 1,028-sample test set can be reconstructed exactly.
- Splitting is performed at the individual-cell level **before** augmentation.

## 3. Leakage control
- Augmentation (`src/data.py::train_transform`) is applied **only** to the
  training set. `val_transform` performs resize + ImageNet normalisation only.
- No augmented variant of a training image can appear in validation or test.
- SIPaKMeD and Herlev are distinct public single-cell releases, so there is no
  patient-level cell overlap across the split.
- Synthetic genomic features are capped at |Pearson corr| < 0.3 with the label,
  verified at generation time (`src/genomic_simulation.py`).

## 4. Clinical feature assignment
The UCI Cervical Cancer (Risk Factors) cohort is unpaired. Each image is assigned
a clinical vector by seeded sampling-with-replacement from the UCI records,
independent of the image label. Consequently clinical-only AUC is at chance
(~0.51), by design.

## 5. Genomic feature simulation
140 features in three blocks:
- 80 gene-expression: `LogNormal(mu=4, sigma=1.5)` + batch effects + Gaussian noise
- 20 mutations: `Bernoulli` with per-gene probabilities (base rate 0.05; 0.12 vs
  0.04 for 3 weakly cancer-associated genes)
- 40 methylation: `Beta(2, 5)`
A weak, class-dependent shift `Uniform(0.05, 0.15)` is injected into a small
subset of features, followed by large Gaussian noise, then standardisation.

## 6. Training configuration
See `configs/default.yaml`. Key settings: AdamW (wd 1e-4), OneCycleLR (max lr
3e-4), 30 epochs, FP16, gradient-clip norm 1.0, focal loss (alpha 0.25,
gamma 2.0), dropout 0.4, MC-Dropout T=20, early stopping (patience 10, on
validation AUC).

## 7. Environment
Reference runs used Google Colab with an NVIDIA L4/T4 GPU, PyTorch 2.x,
timm 0.9.12, albumentations 1.3.1. Exact versions in `requirements.txt`.

## 8. Model checkpoint
The trained checkpoint (~150 MB) exceeds GitHub's file limit. Track it with
[Git LFS](https://git-lfs.com) (`git lfs track "*.pth"`) or attach it to a
GitHub Release. Place it at `models/best_model.pth`.
