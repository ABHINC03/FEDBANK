"""
Unit tests for Graph Construction & Switch Verification.
Covers:
- Edge switches: disabling each family independently and all together
- Empty edge family producing valid (2, 0) tensor
- Edge overlap semantics: multi-hot edge_family_mask preserving overlap
- Zero edges reported for disabled families in metadata
"""

import numpy as np
import pandas as pd
import torch

from scripts.graph.build_graph import build_graph, merge_and_deduplicate_edges


def test_merge_and_deduplicate_overlap_mask():
    num_nodes = 10
    # Pair (1, 2) in Similarity (type 0)
    sim_idx = torch.tensor([[1, 2], [2, 1]], dtype=torch.long)
    sim_typ = torch.tensor([0, 0], dtype=torch.long)

    # Pair (1, 2) ALSO in Temporal (type 1)
    temp_idx = torch.tensor([[1, 2], [2, 1]], dtype=torch.long)
    temp_typ = torch.tensor([1, 1], dtype=torch.long)

    # Pair (3, 4) in Temporal only (type 1)
    temp2_idx = torch.tensor([[3, 4], [4, 3]], dtype=torch.long)
    temp2_typ = torch.tensor([1, 1], dtype=torch.long)

    merged_idx, merged_typ, counts, family_mask = merge_and_deduplicate_edges(
        [sim_idx, temp_idx, temp2_idx],
        [sim_typ, temp_typ, temp2_typ],
        num_nodes=num_nodes,
    )

    # Undirected pairs: (1, 2) and (3, 4) -> 4 directed edges
    assert merged_idx.shape == (2, 4)
    assert family_mask.shape == (4, 4)

    # Find edge (1, 2)
    e_12_mask = (merged_idx[0] == 1) & (merged_idx[1] == 2)
    assert e_12_mask.sum() == 1
    e_12_idx = torch.where(e_12_mask)[0].item()

    # Edge (1, 2) must belong to BOTH similarity (col 0) AND temporal (col 1)
    assert family_mask[e_12_idx, 0].item() is True
    assert family_mask[e_12_idx, 1].item() is True

    # Find edge (3, 4)
    e_34_mask = (merged_idx[0] == 3) & (merged_idx[1] == 4)
    e_34_idx = torch.where(e_34_mask)[0].item()

    # Edge (3, 4) belongs to temporal (col 1) but NOT similarity (col 0)
    assert family_mask[e_34_idx, 0].item() is False
    assert family_mask[e_34_idx, 1].item() is True


def test_edge_family_enable_disable_switches():
    from scripts.graph.prepare_node_features import load_schema
    schema_cols = load_schema()
    N = 50
    np.random.seed(42)
    feats = pd.DataFrame(np.random.randn(N, len(schema_cols)).astype(np.float32), columns=schema_cols)
    meta = pd.DataFrame({
        "TransactionID": np.arange(1000, 1000 + N),
        "TransactionDT": np.sort(np.random.randint(0, 10000, size=N)),
        "isFraud": (np.random.rand(N) > 0.8).astype(np.int8),
    })

    base_cfg = {
        "features": {"track": "sel"},
        "device": "cpu",
        "seed": 42,
        "edges": {
            "similarity": {"enabled": True, "threshold": 0.5, "max_per_node": 2},
            "temporal": {"enabled": True, "window_s": 5000, "max_per_node": 2},
            "cluster": {"enabled": False},
            "anomaly": {"enabled": False},
        },
    }

    # 1. Similarity & Temporal enabled, cluster & anomaly disabled
    graph, meta_info, _, _ = build_graph(feats, meta, base_cfg, split="train", sample_size=N)
    assert meta_info["edge_counts_by_type"]["cluster"] == 0
    assert meta_info["edge_counts_by_type"]["anomaly"] == 0
    assert graph.edge_index.shape[0] == 2

    # 2. ALL edge families disabled -> produces valid graph with (2, 0) edges
    no_edges_cfg = {
        "features": {"track": "sel"},
        "device": "cpu",
        "seed": 42,
        "edges": {
            "similarity": {"enabled": False},
            "temporal": {"enabled": False},
            "cluster": {"enabled": False},
            "anomaly": {"enabled": False},
        },
    }
    empty_graph, empty_meta, _, _ = build_graph(feats, meta, no_edges_cfg, split="train", sample_size=N)
    assert empty_graph.edge_index.shape == (2, 0)
    assert empty_graph.edge_type.shape == (0,)
    assert empty_graph.edge_family_mask.shape == (0, 4)
    assert empty_meta["num_edges_directed"] == 0
    assert all(c == 0 for c in empty_meta["edge_counts_by_type"].values())
