"""
Stage D — Small Real-Data Smoke Test.
Verifies end-to-end graph building and model training on a small chronological
sample of real IEEE-CIS processed data from data/processed/.
"""

from pathlib import Path
import pandas as pd
import torch

from scripts.graph.build_graph import build_graph
from scripts.graph.prepare_node_features import find_repo_root
from scripts.model.models import ResidualGAT, TabularMLP
from scripts.model.trainer import evaluate_gnn, train_local


def test_real_data_smoke_sample():
    repo_root = find_repo_root()
    train_feat_path = repo_root / "data/processed/features_sel_train.parquet"
    train_meta_path = repo_root / "data/processed/meta_train.parquet"
    val_feat_path = repo_root / "data/processed/features_sel_val.parquet"
    val_meta_path = repo_root / "data/processed/meta_val.parquet"

    if not (train_feat_path.exists() and train_meta_path.exists()):
        print("Real processed data not found locally, skipping.")
        return

    # Load first 1000 chronological train rows and 400 val rows
    train_feats = pd.read_parquet(train_feat_path).iloc[:1000].copy()
    train_meta = pd.read_parquet(train_meta_path).iloc[:1000].copy()
    val_feats = pd.read_parquet(val_feat_path).iloc[:400].copy()
    val_meta = pd.read_parquet(val_meta_path).iloc[:400].copy()

    cfg = {
        "features": {"track": "sel"},
        "device": "cpu",
        "seed": 42,
        "edges": {
            "similarity": {"enabled": True, "threshold": 0.8, "max_per_node": 2},
            "temporal": {"enabled": True, "window_s": 7200, "max_per_node": 2, "causal": False},
            "cluster": {"enabled": False},
            "anomaly": {"enabled": False},
        },
        "training": {
            "batch_size": 128,
            "train_num_neighbors": [5, 2],
            "eval_num_neighbors": [5, 2],
            "lr": 0.005,
            "weight_decay": 1e-4,
            "max_epochs": 1,
            "patience": 1,
            "loss": "bce_with_logits",
        },
    }

    train_graph, _, _, _ = build_graph(train_feats, train_meta, cfg, split="train")
    val_graph, _, _, _ = build_graph(val_feats, val_meta, cfg, split="val")

    assert train_graph.x.shape == (1000, 48)
    assert train_graph.edge_index.shape[0] == 2
    assert hasattr(train_graph, "edge_family_mask")

    # Train ResidualGAT for 1 epoch on CPU
    model = ResidualGAT(in_channels=48, hidden_channels=32, heads=2, num_layers=2)
    best_state, history, val_metrics = train_local(
        model=model,
        train_data=train_graph,
        val_data=val_graph,
        cfg=cfg,
        verbose=False,
    )

    assert len(history) == 1
    assert "auprc" in val_metrics
    assert "threshold" in val_metrics
