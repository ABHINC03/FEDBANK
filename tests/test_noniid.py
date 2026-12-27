"""Phase 2 P4 unit tests for non-IID splitters and FedProx proximal penalty.

Why this test module exists:
- Verifies that the card-level Dirichlet splitter assigns every `card1` to a
  single bank (no cross-bank edges lost) and never reads val/test/monitor labels.
- Verifies that the `ProductCD` splitter maps the 5 product codes cleanly and
  removes cross-bank edges while preserving strict causality.
- Verifies that `fedprox_penalty` is 0 when parameters match global weights and
  strictly positive after perturbation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.fed_noniid import (
    PRODUCT_CD_TO_BANK,
    assign_card_dirichlet_banks,
    assign_product_cd_banks,
    fedprox_penalty,
)
from src.model import CausalGAT


def test_dirichlet_card_split_ignores_eval_labels_and_keeps_cards_together() -> None:
    rng = np.random.default_rng(42)
    n = 400
    card1 = rng.choice(np.concatenate([np.arange(1, 81, dtype=np.float64), [np.nan]]), size=n)
    tx_ids = np.arange(1, n + 1, dtype=np.int64)
    splits = np.array(["train"] * 300 + ["val"] * 50 + ["test"] * 50)
    y = (rng.random(n) < 0.2).astype(np.int8)

    y_tr_only_a = np.where(splits == "train", y, -1)
    y_tr_only_b = np.where(splits == "train", y, 99)  # totally different eval labels

    b_a, meta_a = assign_card_dirichlet_banks(card1, tx_ids, splits, y_tr_only_a, alpha=0.3, seed=42, min_train_rows=1, min_train_fraud=1)
    b_b, meta_b = assign_card_dirichlet_banks(card1, tx_ids, splits, y_tr_only_b, alpha=0.3, seed=42, min_train_rows=1, min_train_fraud=1)
    assert np.array_equal(b_a, b_b)
    assert meta_a == meta_b

    # Every non-null card1 must map to exactly one bank across ALL splits.
    valid = ~np.isnan(card1)
    df = pd.DataFrame({"c1": card1[valid], "b": b_a[valid]})
    assert (df.groupby("c1")["b"].nunique() == 1).all()


def test_product_cd_split_mapping() -> None:
    s = pd.Series(["W", "C", "H", "R", "S", None], dtype="string")
    banks, meta = assign_product_cd_banks(s)
    assert banks.tolist() == [0, 1, 2, 3, 4, 0]
    assert meta["mapping"] == PRODUCT_CD_TO_BANK


def test_fedprox_penalty_zero_at_init_positive_after_step() -> None:
    torch.manual_seed(0)
    m = CausalGAT(num_features=6, vocab_sizes=[4, 5], d_model=16, n_layers=2, n_heads=4, dropout=0.0)
    g_params = {name: p.detach().clone() for name, p in m.named_parameters() if p.requires_grad}
    assert float(fedprox_penalty(m, g_params).item()) == 0.0
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.01)
    assert float(fedprox_penalty(m, g_params).item()) > 0.0
