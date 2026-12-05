"""
Stage F — Fair Baselines & Benchmark Protocol.

Executes canonical comparisons under strictly identical chronological splits and seeds:
1. Tuned LightGBM (unweighted, early stopping on validation AUPRC)
2. Tabular MLP (3-layer, hidden 128, LayerNorm)
3. GCN (3-layer, hidden 128, LayerNorm)
4. GraphSAGE (3-layer, hidden 128, LayerNorm)
5. GAT (3-layer, 4-head, hidden 128, LayerNorm, no skip)
6. ResidualGAT (3-layer, 4-head, hidden 128, LayerNorm, WITH skip connections)
7. ResidualGAT No-Edges Baseline (edge_index shape (2, 0))
8. ResidualGAT Temporal-Only Ablation
9. ResidualGAT Similarity-Only Ablation

All thresholds selected on validation data maximizing F1, applied frozen to test data.
Exports results/canonical_benchmarks.csv and results/training_histories.csv.
"""

from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.loader import NeighborLoader

from scripts.graph.prepare_node_features import find_repo_root
from scripts.model.metrics import compute_metrics
from scripts.model.models import GAT, GCN, GraphSAGE, ResidualGAT, TabularMLP
from scripts.model.trainer import evaluate_gnn, train_local


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_benchmarks():
    repo_root = find_repo_root()
    results_dir = repo_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = results_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 80)
    print(f"STAGE F: Running Fair Benchmarks on Device: {device}")
    print("=" * 80)

    # Load graphs
    train_graph = torch.load(repo_root / "data/graphs/train_graph.pt", weights_only=False)
    val_graph = torch.load(repo_root / "data/graphs/val_graph.pt", weights_only=False)
    test_graph = torch.load(repo_root / "data/graphs/test_graph.pt", weights_only=False)

    x_train_np = train_graph.x.cpu().numpy()
    y_train_np = train_graph.y.cpu().numpy()
    x_val_np = val_graph.x.cpu().numpy()
    y_val_np = val_graph.y.cpu().numpy()
    x_test_np = test_graph.x.cpu().numpy()
    y_test_np = test_graph.y.cpu().numpy()

    benchmark_rows = []
    all_histories = []

    # ------------------------------------------------------------------
    # 1. Tuned LightGBM Baseline
    # ------------------------------------------------------------------
    print("\n[1/9] Evaluating Tuned LightGBM Baseline...")
    t0 = time.time()
    lgb_clf = lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.03,
        max_depth=8,
        num_leaves=63,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=1.0,
        random_state=42,
        verbosity=-1,
        n_jobs=-1,
    )
    lgb_clf.fit(
        x_train_np,
        y_train_np,
        eval_set=[(x_val_np, y_val_np)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
    )
    lgb_fit_time = time.time() - t0

    lgb_val_prob = lgb_clf.predict_proba(x_val_np)[:, 1]
    lgb_val_m = compute_metrics(y_val_np, lgb_val_prob)

    lgb_test_prob = lgb_clf.predict_proba(x_test_np)[:, 1]
    lgb_test_m = compute_metrics(y_test_np, lgb_test_prob, threshold=lgb_val_m["threshold"])

    print(f"  LightGBM -> Val AUPRC: {lgb_val_m['auprc']:.4f} | Test AUPRC: {lgb_test_m['auprc']:.4f} | Test ROC-AUC: {lgb_test_m['roc_auc']:.4f} | Trees: {lgb_clf.best_iteration_}")

    benchmark_rows.append({
        "Model": "LightGBM (Tuned)",
        "Type": "GBDT (Tabular)",
        "Seed": 42,
        "Val AUPRC": lgb_val_m["auprc"],
        "Val ROC-AUC": lgb_val_m["roc_auc"],
        "Val F1": lgb_val_m["best_f1"],
        "Threshold": lgb_val_m["threshold"],
        "Test AUPRC": lgb_test_m["auprc"],
        "Test ROC-AUC": lgb_test_m["roc_auc"],
        "Test F1": lgb_test_m["f1"],
        "Test Recall@1%FPR": lgb_test_m["recall_at_1pct_fpr"],
        "Train Time (s)": lgb_fit_time,
    })

    # Standard GNN training config
    gnn_cfg = {
        "device": str(device),
        "seed": 42,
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
    bce_criterion = nn.BCEWithLogitsLoss()

    def train_and_eval_model(model_name: str, model: nn.Module, tr_graph: Data, vl_graph: Data, ts_loader: NeighborLoader, seed: int = 42):
        seed_everything(seed)
        t_start = time.time()
        best_state, hist_df, val_m = train_local(
            model=model,
            train_data=tr_graph,
            val_data=vl_graph,
            cfg=gnn_cfg,
            verbose=False,
        )
        tr_time = time.time() - t_start

        # Record history
        hist_df["model"] = model_name
        hist_df["seed"] = seed
        all_histories.append(hist_df)

        # Evaluate on test with frozen val threshold
        model.load_state_dict(best_state)
        test_m, _, _ = evaluate_gnn(
            model=model,
            loader=ts_loader,
            criterion=bce_criterion,
            device=device,
            threshold=val_m["threshold"],
        )

        print(f"  {model_name:<28} -> Val AUPRC: {val_m['auprc']:.4f} | Test AUPRC: {test_m['auprc']:.4f} | Test ROC-AUC: {test_m['roc_auc']:.4f} | Time: {tr_time:.1f}s")

        benchmark_rows.append({
            "Model": model_name,
            "Type": "GNN / Neural",
            "Seed": seed,
            "Val AUPRC": val_m["auprc"],
            "Val ROC-AUC": val_m["roc_auc"],
            "Val F1": val_m["best_f1"],
            "Threshold": val_m["threshold"],
            "Test AUPRC": test_m["auprc"],
            "Test ROC-AUC": test_m["roc_auc"],
            "Test F1": test_m["f1"],
            "Test Recall@1%FPR": test_m["recall_at_1pct_fpr"],
            "Train Time (s)": tr_time,
        })
        return best_state, val_m, test_m

    # ------------------------------------------------------------------
    # 2. Tabular MLP Baseline
    # ------------------------------------------------------------------
    print("\n[2/9] Evaluating Tabular MLP Baseline...")
    mlp_model = TabularMLP(in_channels=48, hidden_channels=128, num_layers=3, dropout=0.3)
    train_and_eval_model("Tabular MLP", mlp_model, train_graph, val_graph, test_loader)

    # ------------------------------------------------------------------
    # 3. GCN Baseline
    # ------------------------------------------------------------------
    print("\n[3/9] Evaluating GCN Baseline...")
    gcn_model = GCN(in_channels=48, hidden_channels=128, num_layers=3, dropout=0.3)
    train_and_eval_model("GCN (3L)", gcn_model, train_graph, val_graph, test_loader)

    # ------------------------------------------------------------------
    # 4. GraphSAGE Baseline
    # ------------------------------------------------------------------
    print("\n[4/9] Evaluating GraphSAGE Baseline...")
    sage_model = GraphSAGE(in_channels=48, hidden_channels=128, num_layers=3, dropout=0.3)
    train_and_eval_model("GraphSAGE (3L)", sage_model, train_graph, val_graph, test_loader)

    # ------------------------------------------------------------------
    # 5. Baseline GAT (No Skip)
    # ------------------------------------------------------------------
    print("\n[5/9] Evaluating Baseline GAT (No Skip)...")
    gat_model = GAT(in_channels=48, hidden_channels=128, heads=4, num_layers=3, dropout=0.3)
    train_and_eval_model("GAT (3L, No Skip)", gat_model, train_graph, val_graph, test_loader)

    # ------------------------------------------------------------------
    # 6. Residual GAT (WITH Skip Connections)
    # ------------------------------------------------------------------
    print("\n[6/9] Evaluating Repaired Residual GAT (WITH Skip Connections)...")
    res_gat_model = ResidualGAT(in_channels=48, hidden_channels=128, heads=4, num_layers=3, dropout=0.3)
    best_res_gat_state, _, _ = train_and_eval_model("Residual GAT (3L, With Skip)", res_gat_model, train_graph, val_graph, test_loader)
    torch.save(best_res_gat_state, checkpoints_dir / "residual_gat_best.pt")

    # ------------------------------------------------------------------
    # 7. No-Edge Baseline (Isolated Nodes with Residual GAT)
    # ------------------------------------------------------------------
    print("\n[7/9] Evaluating Residual GAT on Isolated Nodes (No Edges)...")
    empty_edges = torch.empty((2, 0), dtype=torch.long)
    train_no_edge = Data(x=train_graph.x, edge_index=empty_edges, y=train_graph.y)
    val_no_edge = Data(x=val_graph.x, edge_index=empty_edges, y=val_graph.y)
    test_no_edge = Data(x=test_graph.x, edge_index=empty_edges, y=test_graph.y)
    no_edge_loader = NeighborLoader(test_no_edge, num_neighbors=[0, 0], batch_size=2048, shuffle=False)

    no_edge_model = ResidualGAT(in_channels=48, hidden_channels=128, heads=4, num_layers=3, dropout=0.3)
    train_and_eval_model("Residual GAT [No Edges]", no_edge_model, train_no_edge, val_no_edge, no_edge_loader)

    # ------------------------------------------------------------------
    # 8. Similarity-Only Ablation
    # ------------------------------------------------------------------
    print("\n[8/9] Evaluating Similarity-Only Ablation...")
    sim_mask_train = (train_graph.edge_type == 0)
    sim_mask_val = (val_graph.edge_type == 0)
    sim_mask_test = (test_graph.edge_type == 0)

    train_sim_only = Data(x=train_graph.x, edge_index=train_graph.edge_index[:, sim_mask_train], y=train_graph.y)
    val_sim_only = Data(x=val_graph.x, edge_index=val_graph.edge_index[:, sim_mask_val], y=val_graph.y)
    test_sim_only = Data(x=test_graph.x, edge_index=test_graph.edge_index[:, sim_mask_test], y=test_graph.y)
    sim_loader = NeighborLoader(test_sim_only, num_neighbors=[10, 5, 2], batch_size=2048, shuffle=False)

    sim_model = ResidualGAT(in_channels=48, hidden_channels=128, heads=4, num_layers=3, dropout=0.3)
    train_and_eval_model("Residual GAT [Similarity-Only]", sim_model, train_sim_only, val_sim_only, sim_loader)

    # ------------------------------------------------------------------
    # 9. Temporal-Only Ablation
    # ------------------------------------------------------------------
    print("\n[9/9] Evaluating Temporal-Only Ablation...")
    temp_mask_train = (train_graph.edge_type == 1)
    temp_mask_val = (val_graph.edge_type == 1)
    temp_mask_test = (test_graph.edge_type == 1)

    train_temp_only = Data(x=train_graph.x, edge_index=train_graph.edge_index[:, temp_mask_train], y=train_graph.y)
    val_temp_only = Data(x=val_graph.x, edge_index=val_graph.edge_index[:, temp_mask_val], y=val_graph.y)
    test_temp_only = Data(x=test_graph.x, edge_index=test_graph.edge_index[:, temp_mask_test], y=test_graph.y)
    temp_loader = NeighborLoader(test_temp_only, num_neighbors=[10, 5, 2], batch_size=2048, shuffle=False)

    temp_model = ResidualGAT(in_channels=48, hidden_channels=128, heads=4, num_layers=3, dropout=0.3)
    train_and_eval_model("Residual GAT [Temporal-Only]", temp_model, train_temp_only, val_temp_only, temp_loader)

    # Save benchmark table
    df_bench = pd.DataFrame(benchmark_rows)
    df_bench.to_csv(results_dir / "canonical_benchmarks.csv", index=False)

    # Save histories
    df_hist = pd.concat(all_histories, ignore_index=True)
    df_hist.to_csv(results_dir / "training_histories.csv", index=False)

    # Generate Learning Curves Plot (Train vs Val Loss and AUPRC for overfitting assessment)
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    models = df_hist["model"].unique()
    # 1. Loss curves
    ax = axes[0]
    for m in models:
        sub = df_hist[df_hist["model"] == m]
        ax.plot(sub["epoch"], sub["train_loss"], linestyle="--", label=f"{m} (Train)", alpha=0.7)
        ax.plot(sub["epoch"], sub["val_loss"], linestyle="-", label=f"{m} (Val)")
    ax.set_title("Training vs Validation Loss", fontsize=12)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("BCE Loss")
    ax.grid(True, alpha=0.3)

    # 2. AUPRC curves (Train vs Val Overfitting Check)
    ax = axes[1]
    for m in models:
        sub = df_hist[df_hist["model"] == m]
        if "train_auprc" in sub.columns and sub["train_auprc"].notna().any():
            ax.plot(sub["epoch"], sub["train_auprc"], linestyle="--", label=f"{m} (Train)", alpha=0.7)
        ax.plot(sub["epoch"], sub["val_auprc"], linestyle="-", label=f"{m} (Val)")
    ax.set_title("AUPRC: Train vs Validation (Overfitting Assessment)", fontsize=12)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("AUPRC")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, loc="lower right")

    # 3. ROC-AUC curves
    ax = axes[2]
    for m in models:
        sub = df_hist[df_hist["model"] == m]
        ax.plot(sub["epoch"], sub["val_roc_auc"], linestyle="-", label=f"{m}")
    ax.set_title("Validation ROC-AUC Across Epochs", fontsize=12)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("ROC-AUC")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    curve_plot_path = results_dir / "learning_curves.png"
    plt.savefig(curve_plot_path, dpi=150)
    plt.close()
    print(f"Saved learning curves to {curve_plot_path}")

    print("\n" + "=" * 80)
    print("CANONICAL BENCHMARK RESULTS SUMMARY:")
    print("=" * 80)
    print(df_bench.to_string(index=False))

    return df_bench


if __name__ == "__main__":
    run_benchmarks()
