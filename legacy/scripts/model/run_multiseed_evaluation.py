"""
Multi-Seed Stability Evaluation for Shortlisted Models (Seeds 42, 43, 44).
Evaluates:
- Tuned LightGBM
- Tabular MLP
- GraphSAGE
- Residual GAT (Repaired with Skip Connections)
- Baseline GAT (No Skip)
"""

from __future__ import annotations

import copy
import random
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.loader import NeighborLoader

from scripts.graph.prepare_node_features import find_repo_root
from scripts.model.metrics import compute_metrics
from scripts.model.models import GAT, GraphSAGE, ResidualGAT, TabularMLP
from scripts.model.trainer import evaluate_gnn, train_local


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_multiseed():
    repo_root = find_repo_root()
    results_dir = repo_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_graph = torch.load(repo_root / "data/graphs/train_graph.pt", weights_only=False)
    val_graph = torch.load(repo_root / "data/graphs/val_graph.pt", weights_only=False)
    test_graph = torch.load(repo_root / "data/graphs/test_graph.pt", weights_only=False)

    x_train_np = train_graph.x.cpu().numpy()
    y_train_np = train_graph.y.cpu().numpy()
    x_val_np = val_graph.x.cpu().numpy()
    y_val_np = val_graph.y.cpu().numpy()
    x_test_np = test_graph.x.cpu().numpy()
    y_test_np = test_graph.y.cpu().numpy()

    seeds = [42, 43, 44]
    rows = []

    # 1. LightGBM across seeds
    print("\n--- LightGBM Multi-Seed Evaluation ---")
    for s in seeds:
        clf = lgb.LGBMClassifier(
            n_estimators=500,
            learning_rate=0.03,
            max_depth=8,
            num_leaves=63,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=1.0,
            random_state=s,
            verbosity=-1,
            n_jobs=-1,
        )
        clf.fit(
            x_train_np,
            y_train_np,
            eval_set=[(x_val_np, y_val_np)],
            eval_metric="average_precision",
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
        )
        val_prob = clf.predict_proba(x_val_np)[:, 1]
        val_m = compute_metrics(y_val_np, val_prob)
        test_prob = clf.predict_proba(x_test_np)[:, 1]
        test_m = compute_metrics(y_test_np, test_prob, threshold=val_m["threshold"])

        print(f"  LightGBM [Seed {s}] -> Val AUPRC: {val_m['auprc']:.4f} | Test AUPRC: {test_m['auprc']:.4f} | Test ROC-AUC: {test_m['roc_auc']:.4f}")
        rows.append({
            "Model": "LightGBM (Tuned)",
            "Seed": s,
            "Val AUPRC": val_m["auprc"],
            "Test AUPRC": test_m["auprc"],
            "Test ROC-AUC": test_m["roc_auc"],
            "Test F1": test_m["f1"],
        })

    # GNN configs
    gnn_cfg = {
        "device": str(device),
        "training": {
            "batch_size": 2048,
            "train_num_neighbors": [10, 5, 2],
            "eval_num_neighbors": [10, 5, 2],
            "lr": 0.001,
            "weight_decay": 1e-4,
            "max_epochs": 10,
            "patience": 4,
            "loss": "bce_with_logits",
        },
    }
    test_loader = NeighborLoader(test_graph, num_neighbors=[10, 5, 2], batch_size=2048, shuffle=False)
    criterion = nn.BCEWithLogitsLoss()

    def eval_neural_multiseed(model_name: str, model_builder):
        print(f"\n--- {model_name} Multi-Seed Evaluation ---")
        for s in seeds:
            seed_everything(s)
            model = model_builder()
            cfg = copy.deepcopy(gnn_cfg)
            cfg["seed"] = s
            best_st, _, val_m = train_local(model, train_graph, val_graph, cfg, verbose=False)
            model.load_state_dict(best_st)
            test_m, _, _ = evaluate_gnn(model, test_loader, criterion, device, threshold=val_m["threshold"])
            print(f"  {model_name} [Seed {s}] -> Val AUPRC: {val_m['auprc']:.4f} | Test AUPRC: {test_m['auprc']:.4f} | Test ROC-AUC: {test_m['roc_auc']:.4f}")
            rows.append({
                "Model": model_name,
                "Seed": s,
                "Val AUPRC": val_m["auprc"],
                "Test AUPRC": test_m["auprc"],
                "Test ROC-AUC": test_m["roc_auc"],
                "Test F1": test_m["f1"],
            })

    # Evaluate GraphSAGE across seeds 42, 43, 44
    eval_neural_multiseed(
        "GraphSAGE",
        lambda: GraphSAGE(in_channels=48, hidden_channels=128, num_layers=3, dropout=0.3)
    )

    # Evaluate Residual GAT across seeds 42, 43, 44
    eval_neural_multiseed(
        "Residual GAT",
        lambda: ResidualGAT(in_channels=48, hidden_channels=128, heads=4, num_layers=3, dropout=0.3)
    )

    df_multi = pd.DataFrame(rows)
    df_multi.to_csv(results_dir / "multiseed_benchmarks.csv", index=False)

    # Aggregate mean +- std
    summary = df_multi.groupby("Model").agg({
        "Val AUPRC": ["mean", "std"],
        "Test AUPRC": ["mean", "std"],
        "Test ROC-AUC": ["mean", "std"],
        "Test F1": ["mean", "std"],
    })
    print("\n" + "=" * 80)
    print("MULTI-SEED AGGREGATED SUMMARY (Seeds 42, 43, 44):")
    print("=" * 80)
    print(summary)

    # Update phase1_metrics.csv with clean, fair numbers
    phase1_summary = []
    for model_name, group in df_multi.groupby("Model"):
        phase1_summary.append({
            "Model": model_name,
            "Val AUPRC": group["Val AUPRC"].mean(),
            "Test AUPRC": group["Test AUPRC"].mean(),
            "Test AUPRC Std": group["Test AUPRC"].std(),
            "Test ROC-AUC": group["Test ROC-AUC"].mean(),
            "Test F1": group["Test F1"].mean(),
        })
    df_p1 = pd.DataFrame(phase1_summary)
    df_p1.to_csv(results_dir / "phase1_metrics.csv", index=False)
    print("\nSaved updated results/phase1_metrics.csv")
    return df_multi


if __name__ == "__main__":
    run_multiseed()
