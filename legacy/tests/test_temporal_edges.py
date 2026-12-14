"""
Unit tests for Temporal Edge Builder (Stage G2b).
Covers:
- Strict per-node degree cap enforcement
- Causality mode (past -> future only, zero backward leakage)
- Time window limits (diff <= window_s)
- Duplicate timestamps and boundary conditions
- Empty and single-node edge cases
"""

import numpy as np
import torch

from scripts.graph.edges_temporal import build_temporal_edges


def test_empty_and_single_node():
    # Empty
    idx, typ = build_temporal_edges(np.array([]), window_s=7200, max_per_node=5)
    assert idx.shape == (2, 0)
    assert typ.shape == (0,)

    # Single node
    idx, typ = build_temporal_edges(np.array([1000]), window_s=7200, max_per_node=5)
    assert idx.shape == (2, 0)
    assert typ.shape == (0,)


def test_window_boundary_and_symmetry():
    # Timestamps at 0, 3600, 7200, 7201, 10800
    dts = np.array([0, 3600, 7200, 7201, 10800])
    # window_s = 7200:
    # 0 to 3600: diff=3600 <= 7200 (Valid)
    # 0 to 7200: diff=7200 <= 7200 (Valid, exact boundary)
    # 0 to 7201: diff=7201 > 7200 (Invalid)
    idx, typ = build_temporal_edges(dts, window_s=7200, max_per_node=5, causal=False)

    src = idx[0].numpy()
    tgt = idx[1].numpy()

    # Verify all edges satisfy diff <= window_s
    for u, v in zip(src, tgt):
        diff = abs(dts[u] - dts[v])
        assert diff <= 7200, f"Edge ({u}, {v}) has dt diff {diff} > 7200"

    # Verify symmetry: for every (u, v), (v, u) exists
    edge_set = set(zip(src, tgt))
    for u, v in zip(src, tgt):
        assert (v, u) in edge_set, f"Missing reverse edge for ({u}, {v})"


def test_causal_mode():
    # Timestamps strictly increasing
    dts = np.array([100, 200, 300, 400, 500])
    idx, typ = build_temporal_edges(dts, window_s=7200, max_per_node=2, causal=True)

    src = idx[0].numpy()
    tgt = idx[1].numpy()

    # In causal mode: messages flow from past (src) to target (tgt)
    # So dts[src] <= dts[tgt] strictly
    for u, v in zip(src, tgt):
        assert dts[u] <= dts[v], f"Causality violated: edge from {u} (t={dts[u]}) to {v} (t={dts[v]})"

    # Target in-degree must be <= max_per_node
    unique_tgts, in_degrees = np.unique(tgt, return_counts=True)
    for t, deg in zip(unique_tgts, in_degrees):
        assert deg <= 2, f"Target node {t} has in-degree {deg} > max_per_node=2"


def test_strict_degree_cap_undirected():
    # 50 transactions occurring closely in time (all within 1000s)
    np.random.seed(42)
    dts = np.sort(np.random.randint(0, 1000, size=50))

    max_per_node = 4
    idx, typ = build_temporal_edges(dts, window_s=7200, max_per_node=max_per_node, causal=False)

    src = idx[0].numpy()
    tgt = idx[1].numpy()

    unique_nodes, degrees = np.unique(src, return_counts=True)
    for node, deg in zip(unique_nodes, degrees):
        assert deg <= max_per_node, f"Node {node} degree {deg} exceeds cap {max_per_node}"


def test_duplicate_timestamps():
    # Multiple transactions at the exact same timestamp
    dts = np.array([1000, 1000, 1000, 2000, 2000])
    idx, typ = build_temporal_edges(dts, window_s=7200, max_per_node=3, causal=False)
    assert idx.shape[0] == 2
    # No self-loops
    assert not np.any(idx[0].numpy() == idx[1].numpy())
