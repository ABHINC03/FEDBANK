"""Phase 2 P5 unit tests for FLTrust trust scoring, normalization, and median aggregation.

Why this test module exists:
- Verifies an honest-only run yields strictly positive, finite FLTrust scores.
- Verifies a sign-flipped update receives trust score 0.0.
- Verifies positive scaling of a client update leaves its normalized
  contribution and aggregated model weights unchanged.
- Verifies coordinate-wise median rejects a huge poisoned outlier.
"""

from __future__ import annotations

import math

import torch

from src.fltrust import coord_median_aggregate, fltrust_aggregate


def _make_states() -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    g = {"w": torch.zeros(6, dtype=torch.float32), "b": torch.tensor([1.0], dtype=torch.float32)}
    r = {"w": torch.tensor([1.0, 2.0, -1.0, 0.5, 1.5, -0.5]), "b": torch.tensor([1.5])}
    return g, r


def test_fltrust_honest_scores_positive_and_finite() -> None:
    """Honest updates aligned with root update g0 must have strictly positive, finite trust scores."""
    g, r = _make_states()
    g0_w = r["w"] - g["w"]
    c1 = {"w": g["w"] + 0.9 * g0_w + 0.05 * torch.tensor([0.1, -0.1, 0.2, 0.0, 0.1, -0.2]), "b": torch.tensor([1.4])}
    c2 = {"w": g["w"] + 1.1 * g0_w, "b": torch.tensor([1.6])}
    c3 = {"w": g["w"] + 0.7 * g0_w, "b": torch.tensor([1.3])}

    agg, info = fltrust_aggregate(g, [c1, c2, c3], r)
    assert info["g0_norm"] > 0.0 and math.isfinite(info["g0_norm"])
    for t in info["trust_scores"]:
        assert t > 0.0 and math.isfinite(t)
    assert torch.isfinite(agg["w"]).all() and torch.isfinite(agg["b"]).all()


def test_fltrust_sign_flipped_update_gets_zero_trust() -> None:
    """A sign-flipped update (-k * g0) must receive exact trust score 0.0."""
    g, r = _make_states()
    honest = {"w": r["w"].clone(), "b": r["b"].clone()}
    poison = {
        "w": g["w"] - 5.0 * (r["w"] - g["w"]),
        "b": g["b"] - 5.0 * (r["b"] - g["b"]),
    }

    agg, info = fltrust_aggregate(g, [honest, poison], r)
    assert info["trust_scores"][0] > 0.99
    assert info["trust_scores"][1] == 0.0
    assert torch.allclose(agg["w"], honest["w"], atol=1e-6)
    assert torch.allclose(agg["b"], honest["b"], atol=1e-6)


def test_fltrust_positive_scaling_does_not_change_contribution() -> None:
    """Scaling a client update by c > 0 must not alter its trust score or normalized contribution."""
    g, r = _make_states()
    g0_w = r["w"] - g["w"]
    g0_b = r["b"] - g["b"]

    c_base_delta_w = g0_w + torch.tensor([0.3, -0.2, 0.1, 0.4, -0.1, 0.2])
    c_base_delta_b = g0_b + torch.tensor([0.1])
    c_other = {"w": r["w"].clone(), "b": r["b"].clone()}

    c_1x = {"w": g["w"] + c_base_delta_w, "b": g["b"] + c_base_delta_b}
    c_100x = {"w": g["w"] + 100.0 * c_base_delta_w, "b": g["b"] + 100.0 * c_base_delta_b}

    agg_1x, info_1x = fltrust_aggregate(g, [c_1x, c_other], r)
    agg_100x, info_100x = fltrust_aggregate(g, [c_100x, c_other], r)

    assert abs(info_1x["trust_scores"][0] - info_100x["trust_scores"][0]) < 1e-6
    assert torch.allclose(agg_1x["w"], agg_100x["w"], atol=1e-6)
    assert torch.allclose(agg_1x["b"], agg_100x["b"], atol=1e-6)


def test_coord_median_ignores_large_outlier() -> None:
    g = {"w": torch.zeros(3, dtype=torch.float32)}
    clients = [
        {"w": torch.tensor([1.0, 1.0, 1.0])},
        {"w": torch.tensor([1.1, 0.9, 1.0])},
        {"w": torch.tensor([0.9, 1.1, 1.0])},
        {"w": torch.tensor([1000.0, -1000.0, 500.0])},
        {"w": torch.tensor([1.05, 0.95, 1.02])},
    ]
    agg = coord_median_aggregate(g, clients)
    assert torch.allclose(agg["w"], torch.tensor([1.05, 0.95, 1.0]), atol=1e-6)
