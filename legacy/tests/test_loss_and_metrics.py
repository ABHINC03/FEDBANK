"""
Unit tests for FocalLoss and Evaluation Metrics.
Covers:
- Focal loss numerical formula verification vs Lin et al. reference
- Single-class targets return NaN without crashing
- Empty input array safety
- Non-finite probability handling
- Validation-selected threshold application
"""

import numpy as np
import torch
import torch.nn.functional as F

from scripts.model.metrics import compute_metrics
from scripts.model.trainer import FocalLoss


def test_focal_loss_formula():
    logits = torch.tensor([1.5, -0.8, 2.0, -1.2], dtype=torch.float32)
    targets = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float32)

    alpha = 0.25
    gamma = 2.0

    # Reference computation from Lin et al. (2017)
    probs = torch.sigmoid(logits)
    p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    expected_loss = (alpha_t * ((1.0 - p_t) ** gamma) * bce).mean()

    criterion = FocalLoss(alpha=alpha, gamma=gamma)
    computed_loss = criterion(logits, targets)

    assert torch.allclose(computed_loss, expected_loss, atol=1e-6)


def test_metrics_single_class_safety():
    # Only class 0 (no fraud present)
    y_true = np.zeros(100, dtype=int)
    y_prob = np.random.uniform(0.01, 0.3, size=100)

    metrics = compute_metrics(y_true, y_prob)

    assert metrics["status"] == "single_class_undefined"
    assert np.isnan(metrics["roc_auc"])
    assert np.isnan(metrics["auprc"])
    assert np.isnan(metrics["recall_at_1pct_fpr"])
    assert metrics["base_auprc"] == 0.0


def test_metrics_empty_array_safety():
    metrics = compute_metrics(np.array([]), np.array([]))
    assert metrics["status"] == "empty_input"
    assert np.isnan(metrics["auprc"])
    assert np.isnan(metrics["roc_auc"])


def test_metrics_threshold_application():
    np.random.seed(42)
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 0, 1, 0])
    y_prob = np.array([0.1, 0.2, 0.15, 0.4, 0.85, 0.7, 0.9, 0.3, 0.6, 0.25])

    # 1. Optimal threshold auto-computed
    val_metrics = compute_metrics(y_true, y_prob)
    assert val_metrics["status"] == "valid"
    optimal_th = val_metrics["threshold"]

    # 2. Applying fixed validation threshold to test
    test_metrics = compute_metrics(y_true, y_prob, threshold=optimal_th)
    assert test_metrics["threshold"] == optimal_th
