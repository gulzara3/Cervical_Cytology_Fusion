# Uncertainty-Aware Adaptive Fusion for Trustworthy Cervical Cytology

Reference implementation for the paper **"Uncertainty-Aware Adaptive Fusion with
Graceful Degradation for Trustworthy Cervical Cytology."** The framework couples
an ensemble image encoder (ResNet50 + DenseNet121 + EfficientNet-B0) with
clinical and genomic encoders through an **uncertainty-aware adaptive fusion
operator**, and produces **calibrated** predictions with **Monte Carlo Dropout**
uncertainty for selective, human-in-the-loop screening.

> **Scope note.** This is a methodological proof-of-concept. The clinical
> features come from an *unpaired* public cohort and the genomic features are
> *synthetically simulated*; the code does not claim validated multimodal
> clinical decision support. See the paper's Limitations and the
> [genomic simulation](src/genomic_simulation.py) module.

---

## Key results (held-out test set, n = 1,028)

| Metric | Value | 95% CI |
|---|---|---|
| Accuracy | 97.47% | 96.50 – 98.44% |
| Sensitivity | 97.49% | 96.12 – 98.71% |
| Specificity | 97.45% | 95.96 – 98.77% |
| F1-score | 97.49% | 96.52 – 98.43% |
| AUC-ROC | 0.993 | 0.988 – 0.997 |
| Brier score | 0.023 | 0.016 – 0.032 |
| ECE (15 bins) | 0.018 | 0.013 – 0.029 |

Ablation confirms **graceful degradation**: image-only AUC (0.993) equals the
full multimodal model, while clinical-only (0.51) and genomic-only (0.62) are
near or modestly above chance. The fusion operator down-weights uninformative
modalities automatically.

---

## Repository layout

```
cervical-cytology-fusion/
├── README.md
├── requirements.txt
├── LICENSE                      # MIT
├── configs/default.yaml         # all hyperparameters
├── train.py                     # training entry point (contract)
├── src/
│   ├── config.py                # Config + set_seed() + make_dirs()
│   ├── genomic_simulation.py    # leakage-limited synthetic genomics
│   ├── data.py                  # dataset, transforms, stratified split
│   ├── model.py                 # encoders, MC-Dropout, adaptive fusion
│   ├── train_utils.py           # focal loss, early stopping, train/eval
│   └── metrics.py               # ECE, Brier, bootstrap CIs
├── scripts/
│   ├── download_data.py         # fetch SIPaKMeD / Herlev / UCI
│   ├── build_features.py        # assemble clinical + genomic features
│   ├── run_revision_analyses.py # CIs, per-dataset, T-sweep, McNemar
│   └── make_figures.py          # 300-DPI publication figures
├── notebooks/
│   └── Reproducible_Pipeline.ipynb   # full executable end-to-end run
├── results/                     # metrics, ablation, split indices, summary
├── figures/                     # ROC, confusion, training, ablation, reliability
└── docs/REPRODUCIBILITY.md
```

## Installation

```bash
git clone https://github.com/<username>/cervical-cytology-fusion.git
cd cervical-cytology-fusion
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
```

Python ≥ 3.9 and a CUDA GPU are recommended (an NVIDIA L4 / T4 is sufficient).

## Reproducing the results

```bash
# 1. Download the public datasets
python scripts/download_data.py

# 2. Train (or open notebooks/Reproducible_Pipeline.ipynb for the full run)
python train.py

# 3. Reproduce all revision analyses from saved predictions
python scripts/run_revision_analyses.py

# 4. Regenerate publication figures at 300 DPI
python scripts/make_figures.py
```

The quickest path to an end-to-end run is the notebook, which imports the same
`src/` modules and works out-of-the-box on Google Colab (L4/T4).

## Reproducibility guarantees

- **Single global seed (42)** across Python, NumPy, PyTorch, and CUDA.
- **Stratified 70/15/15 split**; exact test indices saved to
  `results/test_idx.npy`.
- **Augmentation only on the training set**; validation/test are resize +
  normalise, so no augmented image leaks into evaluation.
- **Genomic leakage cap**: every synthetic feature has |Pearson corr| < 0.3 with
  the label (verified at generation).

See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for full detail.

## Datasets

| Dataset | Source | Use |
|---|---|---|
| SIPaKMeD | https://www.cs.uoi.gr/~marina/sipakmed.html | cytology images |
| Herlev | http://mde-lab.aegean.gr/ | cytology images |
| UCI Cervical Cancer (Risk Factors) | https://archive.ics.uci.edu/dataset/383 | clinical features (unpaired) |
| Genomic | synthetic (this repo) | see `src/genomic_simulation.py` |

## Citation

```bibtex
@article{benchaabane2026cervical,
  title   = {Uncertainty-Aware Adaptive Fusion with Graceful Degradation
             for Trustworthy Cervical Cytology},
  author  = {Ben Chaabane, Slim and Bushnag, Anas and Oyouni, Atif and
             Massoudi, Wassim and Abuzneid, Shakour and Aluneizi, Shatha},
  journal = {Scientific Reports},
  year    = {2026}
}
```

## License

MIT — see [LICENSE](LICENSE). The public datasets retain their own licenses.
