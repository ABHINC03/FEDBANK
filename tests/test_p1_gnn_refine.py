"""Unit tests for Improve P1 edge-type filtering and recency loss weights."""

from __future__ import annotations

import numpy as np
import torch

from src.p1_gnn_iter3 import fedavgm_step
from src.p1_gnn_refine import compute_recency_weights, filter_edge_types
from src.p1_res_gat import ResCausalGAT
from src.sampler import CausalNeighborSampler


def test_filter_edge_types_preserves_self_loop_and_order() -> None:
    nbr = np.array([[0, 1, 2, 3], [1, 0, 2, 0]], dtype=np.int64)
    etype = np.array([[4, 0, 1, 0], [4, 3, 0, 0]], dtype=np.int64)
    mask = np.array([[True, True, True, True], [True, True, True, False]], dtype=bool)
    log_dt = np.array([[0.0, 1.0, 2.0, 3.0], [0.0, 4.0, 5.0, 0.0]], dtype=np.float32)

    fn, fe, fm, fd = filter_edge_types(nbr, etype, mask, log_dt, keep_types=(0,))
    assert fn[0, 0] == 0 and fe[0, 0] == 4 and fm[0, 0]
    assert np.array_equal(fn[0, :3], [0, 1, 3])
    assert np.array_equal(fm[0], [True, True, True, False])
    assert np.array_equal(fd[0, :3], [0.0, 1.0, 3.0])
    assert np.array_equal(fn[1, :2], [1, 2])
    assert np.array_equal(fm[1], [True, True, False, False])


def test_recency_weights_monotone_and_normalized() -> None:
    dts = np.array([100, 200, 400, 700], dtype=np.int64)
    w0 = compute_recency_weights(dts, 0.0)
    assert np.allclose(w0, 1.0)
    w1 = compute_recency_weights(dts, 1.0)
    assert np.isclose(w1.mean(), 1.0, atol=1e-6)
    assert np.all(np.diff(w1) > 0.0)


def test_fedavgm_step_zero_beta_equals_fedavg() -> None:
    g = {"w": torch.tensor([1.0, 2.0])}
    a = {"w": torch.tensor([3.0, 5.0])}
    out, vel = fedavgm_step(g, a, None, beta=0.0)
    assert torch.allclose(out["w"], a["w"])
    assert torch.allclose(vel["w"], torch.tensor([2.0, 3.0]))
    out2, _ = fedavgm_step(out, {"w": torch.tensor([4.0, 7.0])}, vel, beta=0.5)
    # delta = [1, 2], v = 0.5*[2, 3] + [1, 2] = [2, 3.5], out2 = [3, 5] + [2, 3.5] = [5, 8.5]
    assert torch.allclose(out2["w"], torch.tensor([5.0, 8.5]))


def test_res_causal_gat_forward_shape_and_finite() -> None:
    n = 6
    x_num = torch.randn(n, 4)
    x_cat = torch.zeros(n, 2, dtype=torch.long)
    nbr = torch.arange(n).unsqueeze(1).repeat(1, 3)
    etype = torch.full((n, 3), 4, dtype=torch.long)
    mask = torch.zeros((n, 3), dtype=torch.bool)
    mask[:, 0] = True
    log_dt = torch.zeros(n, 3)
    sampler = CausalNeighborSampler(nbr, etype, mask, log_dt, fanouts=(2, 2, 2))
    in_nodes, blocks = sampler.sample_blocks(torch.tensor([0, 2, 5]))
    model = ResCausalGAT(num_features=4, vocab_sizes=[3, 3], d_model=16, n_layers=3, n_heads=2, n_etypes=5, dropout=0.0)
    model.eval()
    logits = model(x_num[in_nodes], x_cat[in_nodes], blocks)
    assert logits.shape == (3,)
    assert torch.isfinite(logits).all()
