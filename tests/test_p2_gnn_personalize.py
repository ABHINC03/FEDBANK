"""Unit tests for Improve P2 personalized CausalGAT helpers."""

from __future__ import annotations

import math

import torch

from src.p2_gnn_personalize import (
    compute_train_prior_logit_shift,
    is_local_head_key,
    merge_shared_and_local_head,
)


def test_merge_shared_and_local_head_keeps_head_private() -> None:
    shared = {"encoder.proj.weight": torch.ones(2), "head.weight": torch.zeros(2), "head.bias": torch.zeros(1)}
    local_h = {"head.weight": torch.full((2,), 7.0), "head.bias": torch.tensor([3.0])}
    assert is_local_head_key("head.weight")
    assert not is_local_head_key("encoder.proj.weight")

    merged = merge_shared_and_local_head(shared, local_h)
    assert torch.equal(merged["encoder.proj.weight"], torch.ones(2))
    assert torch.equal(merged["head.weight"], torch.full((2,), 7.0))
    assert torch.equal(merged["head.bias"], torch.tensor([3.0]))


def test_train_prior_logit_shift_zero_when_rates_match() -> None:
    assert abs(compute_train_prior_logit_shift(10, 100, 100, 1000)) < 1e-12
    assert compute_train_prior_logit_shift(20, 100, 5, 100) > 0.0
    assert math.isfinite(compute_train_prior_logit_shift(0, 100, 5, 100))
