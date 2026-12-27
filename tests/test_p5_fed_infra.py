"""Unit tests for Improve P5 federated feature ranking, hash split, and SecAgg."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.p5_fed_infra import assign_hash_banks, federated_cohen_d_scores, secagg_masked_average


def test_federated_cohen_d_matches_pooled_exact() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(200, 6))
    y = rng.integers(0, 2, size=200)
    X[y == 1, 0] += 2.0

    # Split arbitrarily across 3 banks.
    bX = [X[:60], X[60:130], X[130:]]
    by = [y[:60], y[60:130], y[130:]]
    s_fed = federated_cohen_d_scores(bX, by)
    s_pool = federated_cohen_d_scores([X], [y])
    assert np.allclose(s_fed, s_pool, atol=1e-12)
    assert int(np.argmax(s_fed)) == 0


def test_secagg_masked_average_matches_plaintext_and_hides_updates() -> None:
    states = [{"w": torch.randn(10, 10) * 0.1, "b": torch.randn(10)} for _ in range(5)]
    weights = [1.0, 2.0, 1.5, 0.5, 3.0]
    _, max_err, ratio = secagg_masked_average(states, weights, seed=123, mask_std=10.0)
    assert max_err < 1e-5
    assert ratio > 10.0


def test_assign_hash_banks_deterministic() -> None:
    s = pd.Series([100.0, 200.0, np.nan, 100.0])
    b1 = assign_hash_banks(s, n_banks=5)
    b2 = assign_hash_banks(s, n_banks=5)
    assert np.array_equal(b1, b2)
    assert b1[0] == b1[3]
    assert np.all((b1 >= 0) & (b1 < 5))
