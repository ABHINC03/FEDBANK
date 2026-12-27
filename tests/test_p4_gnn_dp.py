"""Unit tests for Improve P4 low-dimensional client-level DP helpers."""

from __future__ import annotations

import math

import torch

from src.p4_gnn_dp import clip_and_noise_subset, get_trainable_keys


def test_get_trainable_keys_head_subset_and_frozen() -> None:
    st = {
        "encoder.proj.weight": torch.zeros(4),
        "layers.2.norm2.weight": torch.zeros(4),
        "layers.2.ffn.0.weight": torch.zeros(4),
        "head.weight": torch.zeros(4),
        "head.bias": torch.zeros(1),
    }
    assert get_trainable_keys(st, "head") == ["head.weight", "head.bias"]
    assert get_trainable_keys(st, "norm2_head") == ["layers.2.norm2.weight", "head.weight", "head.bias"]
    assert len(get_trainable_keys(st, "last_ffn_head")) == 4
    assert len(get_trainable_keys(st, "full")) == 5


def test_clip_and_noise_subset_leaves_frozen_keys_exact() -> None:
    g = {"encoder.w": torch.ones(4), "head.w": torch.zeros(4)}
    loc = {"encoder.w": torch.full((4,), 9.0), "head.w": torch.full((4,), 10.0)}
    out, raw_n = clip_and_noise_subset(g, loc, ["head.w"], clip_norm=2.0, sigma=0.0, seed=42)
    assert math.isclose(raw_n, 20.0, abs_tol=1e-5)
    assert torch.equal(out["encoder.w"], g["encoder.w"])
    assert math.isclose(float(out["head.w"].norm().item()), 2.0, abs_tol=1e-5)
