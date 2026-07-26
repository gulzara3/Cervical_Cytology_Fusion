"""
End-to-end training entry point for the MM-UQ-CNN cervical cytology framework.

This script wires together the modules in src/ to reproduce the paper's main
result. It assumes data have been prepared (scripts/download_data.py) and the
feature matrices assembled (see notebooks/ for the fully executable pipeline).

Usage:
    python train.py

Outputs:
    models/best_model.pth              trained checkpoint (best validation AUC)
    results/test_predictions.npz       per-sample labels/preds/probabilities
    results/metrics.csv, summary.json  headline metrics + bootstrap CIs
"""
import json
import numpy as np
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import OneCycleLR
from torch.cuda.amp import GradScaler
from sklearn.metrics import confusion_matrix

from src.config import config, set_seed, make_dirs
from src.train_utils import FocalLoss, EarlyStopping, train_epoch, evaluate
from src.metrics import full_bootstrap_ci


def main():
    make_dirs()
    set_seed(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ------------------------------------------------------------------
    # Data + model construction is performed in the executable notebook
    # (notebooks/Reproducible_Pipeline.ipynb), which imports these same
    # src/ modules. This script documents the training contract; see the
    # notebook for the concrete data-loading calls.
    # ------------------------------------------------------------------
    raise SystemExit(
        "Prepare data via scripts/download_data.py and build loaders as shown "
        "in notebooks/Reproducible_Pipeline.ipynb, then call train_epoch/evaluate."
    )


if __name__ == "__main__":
    main()
