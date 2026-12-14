"""
Stage C — End-to-End CPU Smoke Test.
Verifies on a small deterministic synthetic dataset:
- Graph construction for train, val, test, monitor
- Model training (TabularMLP, GAT, ResidualGAT) for 2 epochs on CPU
- Validation and test evaluation paths
- Threshold selection on validation applied to test
- Finite losses and metrics
"""

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader

from scripts.graph.build_graph import build_graph
from scripts.model.models import GAT, ResidualGAT, TabularMLP
from scripts.model.trainer import evaluate_gnn, train_local


def create_synthetic_split(N: int, seed: int):
    from scripts.graph.prepare_node_features import load_schema
    schema_cols = load_schema()
    np.random.seed(seed)
    feats = pd.DataFrame(np.random.randn(N, len(schema_cols)).astype(np.float32), columns=schema_cols)
    meta = pd.DataFrame({
        "TransactionID": np.arange(1000, 1000 + N),
        "TransactionDT": np.sort(np.random.randint(0, 50000, size=N)),
        "isFraud": (np.random.rand(N) > 0.85).astype(np.int8),
    })
    # Guarantee both classes are present
    meta.loc[0, "isFraud"] = 1
    meta.loc[1, "isFraud"] = 0
    return feats, meta


def test_cpu_smoke_pipeline():
    cfg = {
        "features": {"track": "sel"},
        "device": "cpu",
        "seed": 42,
        "edges": {
            "similarity": {"enabled": True, "threshold": 0.4, "max_per_node": 2},
            "temporal": {"enabled": True, "window_s": 10000, "max_per_node": 2, "causal": False},
            "cluster": {"enabled": False},
            "anomaly": {"enabled": False},
        },
        "training": {
            "batch_size": 32,
            "train_num_neighbors": [5, 2],
            "eval_num_neighbors": [5, 2],
            "lr": 0.01,
            "weight_decay": 1e-4,
            "max_epochs": 2,
            "patience": 2,
            "loss": "bce_with_logits",
        },
    }

    # 1. Build graphs for train, val, test
    train_feats, train_meta = create_synthetic_split(100, seed=42)
    val_feats, val_meta = create_synthetic_split(40, seed=43)
    test_feats, test_meta = create_synthetic_split(40, seed=44)

    train_graph, _, _, _ = build_graph(train_feats, train_meta, cfg, split="train")
    val_graph, _, _, _ = build_graph(val_feats, val_meta, cfg, split="val")
    test_graph, _, _, _ = build_graph(test_feats, test_meta, cfg, split="test")

    assert train_graph.edge_index.shape[0] == 2
    assert val_graph.edge_index.shape[0] == 2
    assert test_graph.edge_index.shape[0] == 2

    # 2. Test models on CPU
    models = [
        TabularMLP(in_channels=48, hidden_channels=32, num_layers=2),
        GAT(in_channels=48, hidden_channels=32, heads=2, num_layers=2),
        ResidualGAT(in_channels=48, hidden_channels=32, heads=2, num_layers=2),
    ]

    for model in models:
        best_state, history, val_metrics = train_local(
            model=model,
            train_data=train_graph,
            val_data=val_graph,
            cfg=cfg,
            verbose=False,
        )

        assert len(history) >= 1
        assert "learning_rate" in history.columns
        assert "best_epoch" in history.columns
        assert np.isfinite(history["train_loss"].values).all()
        assert np.isfinite(val_metrics["auprc"])

        # Test evaluation path with validation threshold
        model.load_state_dict(best_state)
        test_loader = NeighborLoader(test_graph, num_neighbors=[5, 2], batch_size=32, shuffle=False)
        test_metrics, _, _ = evaluate_gnn(
            model=model,
            loader=test_loader,
            criterion=torch.nn.BCEWithLogitsLoss(),
            device=torch.device("cpu"),
            threshold=val_metrics["threshold"],
        )

        assert np.isfinite(test_metrics["auprc"])
        assert test_metrics["threshold"] == val_metrics["threshold"]
