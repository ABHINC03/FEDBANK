"""Improve P1 Iteration 3: Close the federated recency gap (FedAvgM / gentle recency / pw check).

Why this module exists:
- Iteration 2 lifted centralized CausalGAT to `0.5466 ± 0.0035` (`full_rec1.5`,
  `+0.0118` over baseline `0.5348`, `+0.0160` Rec@1%FPR), but naive `FedAvg E=1`
  with `λ=1.5` stayed at `0.5301 ± 0.0115` because recency weighting increases
  per-bank gradient variance when client optimizers reset every round.
- Tests three tiny, concentric fixes strictly on `v1-fed` train->val (3 seeds):
  1. Gentle `λ=0.5` on `uid_only` edges inside `FedAvg E=1`.
  2. Server momentum (`FedAvgM`, β=0.7, 5 lines) on `full_rec1.5` inside `FedAvg`.
  3. Mild `pos_weight=3.0` + `recency λ=1.5` on centralized CausalGAT to check
     if `0.550` is cleanly crossed without modifying `src/model.py`.
"""

from __future__ import annotations

import json
import math
import time
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.fed_baselines import (
    D_MODEL,
    DROPOUT,
    FANOUTS,
    N_ETYPES,
    N_HEADS,
    N_LAYERS,
    SEEDS,
    WEIGHT_DECAY,
    _predict_gat,
    _set_seed,
)
from src.fed_client import compute_global_pos_weight, load_bank_client_data
from src.fed_server import MAX_ROUNDS, PATIENCE, evaluate_pooled_and_per_bank, fedavg_aggregate
from src.io import load_config, resolve_path
from src.model import CausalGAT
from src.p1_gnn_iter2 import _client_train_weighted, _train_cent_weighted
from src.p1_gnn_refine import N_VAL_SLICES, _slice_drift_metrics, compute_recency_weights, filter_edge_types
from src.sampler import CausalNeighborSampler


def fedavgm_step(
    global_state: dict[str, torch.Tensor],
    agg_state: dict[str, torch.Tensor],
    velocity: dict[str, torch.Tensor] | None,
    beta: float = 0.7,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Server-side momentum (FedAvgM): v = beta*v + (agg - global), global_new = global + v."""
    new_v: dict[str, torch.Tensor] = {}
    new_g: dict[str, torch.Tensor] = {}
    for k, gv in global_state.items():
        if gv.is_floating_point():
            delta = agg_state[k].detach().cpu().to(torch.float32) - gv.detach().cpu().to(torch.float32)
            prev = torch.zeros_like(delta) if velocity is None else velocity[k]
            vk = prev * float(beta) + delta
            new_v[k] = vk
            new_g[k] = (gv.detach().cpu().to(torch.float32) + vk).to(gv.dtype)
        else:
            new_g[k] = agg_state[k].detach().cpu().clone()
    return new_g, new_v


def _make_client_rec_weights(
    fed_proc_dir: Any,
    dts_tv: np.ndarray,
    splits_tv: np.ndarray,
    n_tv: int,
    t_min: float,
    t_max: float,
    lam: float,
    device: torch.device,
) -> list[torch.Tensor]:
    out = []
    for bid in range(5):
        bg = np.load(fed_proc_dir / f"graph_bank_{bid}.npz")
        gids_tv = bg["global_node_ids"][bg["global_node_ids"] < n_tv]
        b_tr_g = gids_tv[splits_tv[gids_tv] == "train"]
        age = (t_max - dts_tv[b_tr_g].astype(np.float64)) / max(t_max - t_min, 1.0)
        wb = np.exp(-float(lam) * age)
        wb = (wb / max(float(wb.mean()), 1e-12)).astype(np.float32)
        out.append(torch.from_numpy(wb).to(device))
    return out


def run_p1_iter3() -> None:
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    fed_proc_dir = proc_dir / "v1_fed"
    fed_art_dir = resolve_path(cfg["paths"]["artifacts_dir"]) / "v1_fed"
    out_dir = resolve_path(cfg["paths"]["reports_dir"]) / "improve_p1"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    meta = pd.read_parquet(proc_dir / "meta.parquet")
    splits = meta["split"].to_numpy(dtype=str)
    tr_idx = np.flatnonzero(splits == "train")
    va_idx = np.flatnonzero(splits == "val")
    n_tv = int(va_idx.max()) + 1
    assert np.all(splits[:n_tv] != "test") and np.all(splits[:n_tv] != "monitor")
    splits_tv = splits[:n_tv]

    feat_info = json.loads((fed_art_dir / "features.json").read_text(encoding="utf-8"))
    vocab_info = json.loads((fed_art_dir / "vocab.json").read_text(encoding="utf-8"))
    vocab_sizes = [vocab_info["vocab_sizes"][c] for c in feat_info["cat_features"]]

    X_num_tv = np.load(fed_proc_dir / "X_num.npy")[:n_tv]
    X_cat_tv = np.load(fed_proc_dir / "X_cat.npy")[:n_tv]
    y_tv = np.load(fed_proc_dir / "y.npy")[:n_tv]
    dts_tv = meta["TransactionDT"].to_numpy(dtype=np.int64)[:n_tv]
    dts_tr = dts_tv[tr_idx]
    t_min, t_max = float(dts_tr.min()), float(dts_tr.max())
    va_banks = meta["bank_id"].to_numpy(dtype=np.int8)[va_idx]
    y_tr_np = y_tv[tr_idx]
    y_va_np = y_tv[va_idx]

    x_num_t = torch.from_numpy(np.ascontiguousarray(X_num_tv, dtype=np.float32)).to(device)
    x_cat_t = torch.from_numpy(np.ascontiguousarray(X_cat_tv, dtype=np.int64)).to(device)
    y_tr_t = torch.from_numpy(np.ascontiguousarray(y_tr_np, dtype=np.float32)).to(device)
    tr_idx_t = torch.from_numpy(tr_idx).to(device)
    va_idx_t = torch.from_numpy(va_idx).to(device)

    g_v1 = np.load(proc_dir / "graph_v1.npz")
    full_sampler = CausalNeighborSampler(
        torch.from_numpy(np.ascontiguousarray(g_v1["nbr"][:n_tv], dtype=np.int64)).to(device),
        torch.from_numpy(np.ascontiguousarray(g_v1["etype"][:n_tv], dtype=np.int64)).to(device),
        torch.from_numpy(np.ascontiguousarray(g_v1["mask"][:n_tv], dtype=bool)).to(device),
        torch.from_numpy(np.ascontiguousarray(g_v1["log_dt"][:n_tv], dtype=np.float32)).to(device),
        fanouts=FANOUTS,
    )
    rows: list[dict[str, Any]] = []

    # 1. Centralized pos_weight + recency λ=1.5 check (pushing toward 0.550!).
    print("=== Improve P1 Iter 3a: Centralized CausalGAT full_rec1.5 pos_weight check ===", flush=True)
    w_15 = torch.from_numpy(compute_recency_weights(dts_tr, 1.5)).to(device)
    for pw_val in (2.0, 3.0):
        lbl = f"cent_full_rec1.5_pw{pw_val}"
        for seed in SEEDS:
            m, probs, ep = _train_cent_weighted(
                x_num_t, x_cat_t, y_tr_t, w_15, tr_idx_t, va_idx_t, y_va_np,
                full_sampler, vocab_sizes, pw_val, WEIGHT_DECAY, seed, lbl,
            )
            sr = _slice_drift_metrics(y_va_np, probs, N_VAL_SLICES)
            rows.append({
                "mode": "centralized", "config": lbl, "seed": seed, "best_ep": ep,
                "val_pr_auc": m["pr_auc"], "val_roc_auc": m["roc_auc"], "val_rec1fpr": m["recall_at_1pct_fpr"],
                "slice0_pr": sr[0]["pr_auc"], "slice4_pr": sr[-1]["pr_auc"], "slice_drop": sr[-1]["pr_auc"] - sr[0]["pr_auc"],
            })

    # 2. Federated FedAvgM (beta=0.7) on mild bank_id with λ=0.0, 0.5, 1.5!
    print("\n=== Improve P1 Iter 3b: Federated FedAvgM (beta=0.7) + recency on mild bank_id ===", flush=True)
    clients = [
        load_bank_client_data(bid, X_num_tv, X_cat_tv, y_tv, splits_tv, fed_proc_dir / f"graph_bank_{bid}.npz", n_tv, device, FANOUTS)
        for bid in range(5)
    ]
    global_pw, _, _ = compute_global_pos_weight(clients)
    fed_specs = [
        ("FedAvgM_b0.7_full_rec0.0", 0.0, 0.7, global_pw),
        ("FedAvgM_b0.7_full_rec1.5", 1.5, 0.7, global_pw),
        ("FedAvgM_b0.5_full_rec0.5", 0.5, 0.5, global_pw),
        ("FedAvgM_b0.7_full_rec1.5_pw2.0", 1.5, 0.7, 2.0),
    ]
    for lbl, lam, beta, pw_use in fed_specs:
        c_ws = _make_client_rec_weights(fed_proc_dir, dts_tv, splits_tv, n_tv, t_min, t_max, lam, device)
        print(f"\n--- {lbl} (lam={lam}, beta={beta}, pw={pw_use:.3f}) ---", flush=True)
        for seed in SEEDS:
            _set_seed(seed)
            gm = CausalGAT(int(X_num_tv.shape[1]), vocab_sizes, D_MODEL, N_LAYERS, N_HEADS, N_ETYPES, DROPOUT).to(device)
            g_state = {k: v.detach().cpu().clone() for k, v in gm.state_dict().items()}
            vel = None
            best_pr, best_r, best_m, best_p, no_imp = -1.0, 0, {}, None, 0
            t0 = time.perf_counter()
            for rnd in range(1, MAX_ROUNDS + 1):
                c_states = []
                c_ns = []
                for c, cw in zip(clients, c_ws):
                    st = _client_train_weighted(
                        g_state, c, cw, int(X_num_tv.shape[1]), vocab_sizes, pw_use, WEIGHT_DECAY,
                        round_seed=seed * 10000 + rnd * 100 + c.bank_id, device=device,
                    )
                    c_states.append(st)
                    c_ns.append(float(c.n_train))
                agg = fedavg_aggregate(c_states, c_ns)
                g_state, vel = fedavgm_step(g_state, agg, vel, beta=beta)
                gm.load_state_dict({k: v.to(device) for k, v in g_state.items()})
                pm, _ = evaluate_pooled_and_per_bank(gm, full_sampler, x_num_t, x_cat_t, va_idx_t, y_va_np, va_banks, batch_size=2048, use_amp=use_amp)
                if pm["pr_auc"] > best_pr + 1e-5:
                    best_pr, best_r, best_m, no_imp = float(pm["pr_auc"]), rnd, pm, 0
                    best_p = _predict_gat(gm, full_sampler, x_num_t, x_cat_t, va_idx_t, batch_size=2048, use_amp=use_amp)
                else:
                    no_imp += 1
                    if no_imp >= PATIENCE:
                        break
            assert best_p is not None
            sr = _slice_drift_metrics(y_va_np, best_p, N_VAL_SLICES)
            print(f"  [{lbl} s={seed}] r={best_r:02d} PR={best_m['pr_auc']:.4f} ROC={best_m['roc_auc']:.4f} Rec@1%={best_m['recall_at_1pct_fpr']:.4f} slice4={sr[-1]['pr_auc']:.4f} time={time.perf_counter()-t0:.1f}s", flush=True)
            rows.append({
                "mode": "fedavgm", "config": lbl, "seed": seed, "best_ep": best_r,
                "val_pr_auc": best_m["pr_auc"], "val_roc_auc": best_m["roc_auc"], "val_rec1fpr": best_m["recall_at_1pct_fpr"],
                "slice0_pr": sr[0]["pr_auc"], "slice4_pr": sr[-1]["pr_auc"], "slice_drop": sr[-1]["pr_auc"] - sr[0]["pr_auc"],
            })

    df = pd.DataFrame(rows)
    sm = (
        df.groupby(["mode", "config"], sort=False)
        .agg(val_pr_mean=("val_pr_auc", "mean"), val_pr_std=("val_pr_auc", "std"), val_roc_mean=("val_roc_auc", "mean"), val_rec1_mean=("val_rec1fpr", "mean"), slice0_pr=("slice0_pr", "mean"), slice4_pr=("slice4_pr", "mean"), slice_drop=("slice_drop", "mean"))
        .reset_index()
    )
    df.to_csv(out_dir / "p1_iter3_runs.csv", index=False)
    sm.to_csv(out_dir / "p1_iter3_summary.csv", index=False)
    print("\n=== Improve P1 Iteration 3 Summary ===")
    print(sm.to_string(index=False))


if __name__ == "__main__":
    run_p1_iter3()
