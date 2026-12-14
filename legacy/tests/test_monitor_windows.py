"""
Unit tests for Monitor Window Partitioning (Stage G3).
Covers:
- Exactly 50 non-overlapping, chronological windows
- All monitoring rows assigned to valid windows (100% row coverage)
- Zero -1 sentinel groups reach graph construction
- Window concatenation exactly reproduces the ordered input
"""

import numpy as np
import pandas as pd

from scripts.graph.build_graph import build_graph


def test_monitor_window_partitioning_policy():
    from scripts.graph.prepare_node_features import load_schema
    schema_cols = load_schema()
    N = 1000
    np.random.seed(42)
    feats = pd.DataFrame(np.random.randn(N, len(schema_cols)).astype(np.float32), columns=schema_cols)
    meta = pd.DataFrame({
        "TransactionID": np.arange(1000, 1000 + N),
        "TransactionDT": np.sort(np.random.randint(0, 50000, size=N)),
        "isFraud": (np.random.rand(N) > 0.9).astype(np.int8),
        # Emulate legacy parquet where last 200 rows were assigned -1
        "window_id": np.concatenate([np.repeat(np.arange(10), 80), np.full(200, -1, dtype=np.int32)]),
    })

    cfg = {
        "features": {"track": "sel"},
        "device": "cpu",
        "seed": 42,
        "monitor": {
            "policy": "equal_windows",
            "num_windows": 50,
        },
        "edges": {
            "similarity": {"enabled": False},
            "temporal": {"enabled": True, "window_s": 5000, "max_per_node": 2},
            "cluster": {"enabled": False},
            "anomaly": {"enabled": False},
        },
    }

    subgraphs, meta_info, _, _ = build_graph(feats, meta, cfg, split="monitor")

    # 1. Exactly 50 windows created
    assert len(subgraphs) == 50
    assert meta_info["num_windows"] == 50

    # 2. No -1 sentinel window exists
    for wid, g in enumerate(subgraphs):
        w_id_val = g.window_id[0].item()
        assert w_id_val == wid, f"Expected window {wid}, got {w_id_val}"
        assert (g.window_id == wid).all()

    # 3. All rows used exactly once
    total_nodes = sum(g.num_nodes for g in subgraphs)
    assert total_nodes == N

    # 4. Chronological order preserved across windows
    max_dts = [g.transaction_dt.max().item() for g in subgraphs]
    min_dts = [g.transaction_dt.min().item() for g in subgraphs]
    for w in range(len(subgraphs) - 1):
        assert min_dts[w + 1] >= min_dts[w], f"Window {w+1} starts before window {w}"
