"""Assemble image paths/labels and build clinical + genomic feature matrices.

This mirrors the notebook pipeline: combine SIPaKMeD + Herlev images (tracking
source dataset), load and impute the unpaired UCI clinical features, and generate
the leakage-limited synthetic genomic features. Saves arrays to results/ for
reproducible training.
"""
import numpy as np
from src.config import config, set_seed
from src.genomic_simulation import create_genomic_features_realistic

set_seed(config.SEED)
# NOTE: image assembly (all_paths, all_labels, all_source) and clinical loading
# follow scripts/download_data.py outputs. See notebooks/ for the exact,
# executable end-to-end version. This module exposes create_genomic_features_realistic.
