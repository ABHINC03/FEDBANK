"""Unit tests for Improve P3 scaled FLTrust and adaptive orthogonal attack."""

from __future__ import annotations

import math

import torch

from src.p3_gnn_robust import apply_adaptive_orth_attack, fltrust_aggregate_scaled
from src.p3_trustcap import fltrust_aggregate_guarded


def test_guarded_fltrust_rejects_anomalously_high_adaptive_cosine() -> None:
    g = {"w": torch.zeros(4)}
    r = {"w": torch.tensor([1.0, 0.0, 0.0, 0.0])}
    # 3 honest clients with small cosine (~0.04), 2 adaptive clients with high cosine (~0.25).
    honest = {"w": torch.tensor([0.04, 1.0, 0.0, 0.0])}
    adv = {"w": torch.tensor([0.25, 0.0, 1.0, 0.0])}
    _, info = fltrust_aggregate_guarded(g, [adv, adv, honest, honest, honest], r, step_scale=3.0, reject_mult=3.0)
    assert info["trust_scores"][0] == 0.0 and info["trust_scores"][1] == 0.0
    assert info["trust_scores"][2] > 0.0 and info["trust_scores"][3] > 0.0 and info["trust_scores"][4] > 0.0


def test_fltrust_step_scale_scales_update_norm() -> None:
    g = {"w": torch.zeros(4)}
    r = {"w": torch.tensor([1.0, 0.0, 0.0, 0.0])}
    c1 = {"w": torch.tensor([2.0, 0.0, 0.0, 0.0])}
    out1, info1 = fltrust_aggregate_scaled(g, [c1], r, step_scale=1.0)
    out3, _ = fltrust_aggregate_scaled(g, [c1], r, step_scale=3.0)
    assert math.isclose(info1["trust_scores"][0], 1.0, abs_tol=1e-6)
    assert torch.allclose(out3["w"], out1["w"] * 3.0, atol=1e-5)


def test_adaptive_orth_attack_preserves_target_cosine_and_norm() -> None:
    g = {"w": torch.zeros(200)}
    h = {"w": torch.randn(200)}
    r = {"w": torch.randn(200)}
    adv = apply_adaptive_orth_attack(g, h, r, align_cos=0.25, rng_seed=7)
    cos = float(torch.dot(adv["w"].double(), r["w"].double()) / (adv["w"].double().norm() * r["w"].double().norm()))
    assert abs(cos - 0.25) < 1e-4
    assert abs(float(adv["w"].double().norm() - h["w"].double().norm())) < 1e-4
