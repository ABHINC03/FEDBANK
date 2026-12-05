"""Evaluation metrics for imbalanced fraud detection (PR-AUC primary, ROC-AUC, Recall@1%FPR).

Why this module exists:
- Standardizes metric computation across dataset-proof judges (M3) and GNN/baseline
  training (M5/M6), avoiding accuracy on a ~3.5% positive-rate dataset.
- Computes achievable recall at FPR <= 1% using the exact ROC step function and
  selects decision thresholds strictly on validation predictions.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve


def recall_at_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float = 0.01) -> float:
    """Return maximum TPR achievable with FPR <= target_fpr."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    valid = np.flatnonzero(fpr <= target_fpr)
    if len(valid) == 0:
        return 0.0
    return float(tpr[valid[-1]])


def threshold_at_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float = 0.01) -> float:
    """Return the score threshold yielding the highest TPR with FPR <= target_fpr."""
    fpr, _, thresholds = roc_curve(y_true, y_score)
    valid = np.flatnonzero(fpr <= target_fpr)
    if len(valid) == 0:
        return float(np.max(y_score) + 1e-6)
    return float(thresholds[valid[-1]])


def best_f1_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Select the threshold maximizing F1 on validation scores."""
    quantiles = np.linspace(0.01, 0.99, 99)
    candidates = np.unique(np.quantile(y_score, quantiles))
    best_thr = 0.5
    best_f1 = -1.0
    for thr in candidates:
        pred = (y_score >= thr).astype(np.int8)
        score = float(f1_score(y_true, pred, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)
    return best_thr


def evaluate_binary_predictions(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    """Compute PR-AUC (primary), ROC-AUC, and Recall@1%FPR."""
    return {
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "recall_at_1pct_fpr": recall_at_fpr(y_true, y_score, target_fpr=0.01),
    }
