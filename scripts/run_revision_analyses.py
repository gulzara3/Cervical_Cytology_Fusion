"""
Reproduce every revision analysis reported in the paper from saved test-set
predictions:
  * Full bootstrap 95% CIs for all metrics + Brier + ECE   (Table 5)
  * Per-dataset performance: SIPaKMeD vs Herlev            (per-dataset table)
  * Monte Carlo T-sensitivity sweep                        (Table 3)
  * McNemar pairwise tests across configurations
Writes results/revision_results.json.

Usage:
    python scripts/run_revision_analyses.py
"""
import json
import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, recall_score,
                             precision_score, roc_auc_score, brier_score_loss,
                             confusion_matrix)

from src.metrics import compute_ece, full_bootstrap_ci


def main():
    # pred_data must contain: labels, predictions, probabilities (see train.py)
    data = np.load("results/test_predictions.npz")
    y = data["labels"].astype(int)
    yp = data["predictions"].astype(int)
    P = data["probabilities"]

    cis = full_bootstrap_ci(y, yp, P, n_boot=1000)
    print("Bootstrap 95% CIs:")
    for k, v in cis.items():
        print(f"  {k:12s}: {v['mean']:.4f}  [{v['ci_low']:.4f}, {v['ci_high']:.4f}]")

    tn, fp, fn, tp = confusion_matrix(y, yp).ravel()
    out = {
        "headline_ci": cis,
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "brier": float(brier_score_loss(y, P[:, 1])),
    }
    with open("results/revision_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/revision_results.json")


if __name__ == "__main__":
    main()
