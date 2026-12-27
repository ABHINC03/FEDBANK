"""Improve P1 Iteration 2: Push CausalGAT recency weighting & test federated FedAvg E=1 (val only).

Why this module exists:
- P1 Iteration 1 showed that exponential recency weighting jumped CausalGAT
  from `0.5348` (`λ=0.0`) to `0.5446` (`full_rec1.0`) and `0.5436` (`uid_only_rec0.5`),
  beating `BaselineMLP` (`0.5372`) with `src/model.py` untouched.
- Iteration 2 tests stronger recency (`λ in {1.5, 2.0, 3.0}`), slight weight-decay
  tuning (`5e-4`), and verifies whether the winning recency setting also lifts
  **federated `FedAvg E=1`** (`mild bank_id`, 5 banks, `val` only).
"""

from __future__ import annotations

import json
import math
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.fed_baselines import (
    BATCH_SIZE,
    D_MODEL,
    DROPOUT,
    FANOUTS,
    GRAD_CLIP,
    LR,
    MAX_EPOCHS,
    N_ETYPES,
    N_HEADS,
    N_LAYERS,
    PATIENCE,
    SEEDS,
    WEIGHT_DECAY,
    _predict_gat,
    _set_seed,
)
from src.fed_client import BankClientData, compute_global_pos_weight, load_bank_client_data
from src.fed_server import MAX_ROUNDS, evaluate_pooled_and_per_bank, fedavg_aggregate
from src.io import load_config, resolve_path
from src.metrics import evaluate_binary_predictions
from src.model import CausalGAT
from src.p1_gnn_refine import N_VAL_SLICES, _slice_drift_metrics, compute_recency_weights, filter_edge_types
from src.sampler import CausalNeighborSampler


def _train_cent_weighted(
    x_num_t: torch.Tensor,
    x_cat_t: torch.Tensor,
    y_tr_t: torch.Tensor,
    w_tr_t: torch.Tensor,
    tr_idx_t: torch.Tensor,
    va_idx_t: torch.Tensor,
    y_va_np: np.ndarray,
    sampler: CausalNeighborSampler,
    vocab_sizes: list[int],
    pos_weight: float,
    weight_decay: float,
    seed: int,
    label: str,
) -> tuple[dict[str, float], np.ndarray, int]:
    _set_seed(seed)
    device = x_num_t.device
    use_amp = device.type == "cuda"
    model = CausalGAT(int(x_num_t.shape[1]), vocab_sizes, D_MODEL, N_LAYERS, N_HEADS, N_ETYPES, DROPOUT).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device), reduction="none")
    gen = torch.Generator(device=device).manual_seed(seed)

    best_pr, best_ep, best_m, best_p, no_imp = -1.0, 0, {}, None, 0
    t0 = time.perf_counter()
    for ep in range(1, MAX_EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(tr_idx_t), generator=gen, device=device)
        for start in range(0, len(tr_idx_t), BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            in_nodes, blocks = sampler.sample_blocks(tr_idx_t[idx])
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=use_amp):
                logits = model(x_num_t[in_nodes], x_cat_t[in_nodes], blocks)
                loss = (crit(logits, y_tr_t[idx]) * w_tr_t[idx]).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(opt)
            scaler.update()

        probs = _predict_gat(model, sampler, x_num_t, x_cat_t, va_idx_t, batch_size=2048, use_amp=use_amp)
        m = evaluate_binary_predictions(y_va_np, probs)
        if m["pr_auc"] > best_pr + 1e-5:
            best_pr, best_ep, best_m, best_p, no_imp = float(m["pr_auc"]), ep, m, probs, 0
        else:
            no_imp += 1
            if no_imp >= PATIENCE:
                break
    assert best_p is not None
    print(f"  [{label} s={seed}] ep={best_ep:02d} PR={best_m['pr_auc']:.4f} ROC={best_m['roc_auc']:.4f} Rec@1%={best_m['recall_at_1pct_fpr']:.4f} time={time.perf_counter()-t0:.1f}s", flush=True)
    return best_m, best_p, best_ep


def _client_train_weighted(
    global_state: dict[str, torch.Tensor],
    client: BankClientData,
    w_client_t: torch.Tensor,
    num_features: int,
    vocab_sizes: list[int],
    global_pos_weight: float,
    weight_decay: float,
    round_seed: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    use_amp = device.type == "cuda"
    model = CausalGAT(num_features, vocab_sizes, D_MODEL, N_LAYERS, N_HEADS, N_ETYPES, DROPOUT).to(device)
    model.load_state_dict({k: v.to(device) for k, v in global_state.items()})
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([global_pos_weight], dtype=torch.float32, device=device), reduction="none")
    gen = torch.Generator(device=device).manual_seed(int(round_seed))
    perm = torch.randperm(len(client.tr_idx_t), generator=gen, device=device)
    for start in range(0, len(client.tr_idx_t), BATCH_SIZE):
        idx = perm[start : start + BATCH_SIZE]
        in_nodes, blocks = client.sampler.sample_blocks(client.tr_idx_t[idx])
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, enabled=use_amp):
            logits = model(client.x_num[in_nodes], client.x_cat[in_nodes], blocks)
            loss = (crit(logits, client.y_tr_t[idx]) * w_client_t[idx]).mean()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        scaler.step(opt)
        scaler.update()
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def run_p1_iter2() -> None:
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
    va_banks = meta["bank_id"].to_numpy(dtype=np.int8)[va_idx]

    y_tr_np = y_tv[tr_idx]
    y_va_np = y_tv[va_idx]
    pw = float(math.sqrt((len(y_tr_np) - int(y_tr_np.sum())) / max(int(y_tr_np.sum()), 1)))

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
    fn, fe, fm, fd = filter_edge_types(g_v1["nbr"][:n_tv], g_v1["etype"][:n_tv], g_v1["mask"][:n_tv], g_v1["log_dt"][:n_tv], (0,))
    uid_sampler = CausalNeighborSampler(
        torch.from_numpy(np.ascontiguousarray(fn, dtype=np.int64)).to(device),
        torch.from_numpy(np.ascontiguousarray(fe, dtype=np.int64)).to(device),
        torch.from_numpy(np.ascontiguousarray(fm, dtype=bool)).to(device),
        torch.from_numpy(np.ascontiguousarray(fd, dtype=np.float32)).to(device),
        fanouts=FANOUTS,
    )

    configs = [
        ("full_rec1.5", full_sampler, 1.5, WEIGHT_DECAY),
        ("full_rec2.0", full_sampler, 2.0, WEIGHT_DECAY),
        ("full_rec3.0", full_sampler, 3.0, WEIGHT_DECAY),
        ("full_rec2.0_wd5e4", full_sampler, 2.0, 5e-4),
        ("uid_only_rec2.0", uid_sampler, 2.0, WEIGHT_DECAY),
    ]

    rows: list[dict[str, Any]] = []
    print("=== Improve P1 Iteration 2: Stronger recency + wd on CausalGAT (val only) ===", flush=True)
    for label, samp, lam, wd in configs:
        w_t = torch.from_numpy(compute_recency_weights(dts_tr, lam)).to(device)
        for seed in SEEDS:
            m, probs, best_ep = _train_cent_weighted(
                x_num_t, x_cat_t, y_tr_t, w_t, tr_idx_t, va_idx_t, y_va_np,
                samp, vocab_sizes, pw, wd, seed, label,
            )
            sr = _slice_drift_metrics(y_va_np, probs, N_VAL_SLICES)
            rows.append({
                "mode": "centralized", "config": label, "recency_lam": lam, "wd": wd,
                "seed": seed, "best_ep": best_ep,
                "val_pr_auc": m["pr_auc"], "val_roc_auc": m["roc_auc"], "val_rec1fpr": m["recall_at_1pct_fpr"],
                "slice0_pr": sr[0]["pr_auc"], "slice4_pr": sr[-1]["pr_auc"],
                "slice_drop": sr[-1]["pr_auc"] - sr[0]["pr_auc"],
            })

    df_c = pd.DataFrame(rows)
    sum_c = (
        df_c.groupby("config", sort=False)
        .agg(val_pr_mean=("val_pr_auc", "mean"), val_pr_std=("val_pr_auc", "std"), val_roc_mean=("val_roc_auc", "mean"), val_rec1_mean=("val_rec1fpr", "mean"), slice0_pr=("slice0_pr", "mean"), slice4_pr=("slice4_pr", "mean"), slice_drop=("slice_drop", "mean"))
        .reset_index()
    )
    print("\n=== Iteration 2 Centralized Summary ===")
    print(sum_c.to_string(index=False))

    # Pick winning lambda from centralized iter 1+2 and verify federated FedAvg E=1!
    best_row = sum_c.sort_values("val_pr_mean", ascending=False).iloc[0]
    best_cfg_name = str(best_row["config"])
    best_lam = float(df_c.loc[df_c["config"] == best_cfg_name, "recency_lam"].iloc[0])
    best_wd = float(df_c.loc[df_c["config"] == best_cfg_name, "wd"].iloc[0])
    print(f"\n=== Verifying FEDERATED FedAvg E=1 with winning lam={best_lam}, wd={best_wd} (vs P3 baseline 0.5313) ===", flush=True)

    clients = [
        load_bank_client_data(bid, X_num_tv, X_cat_tv, y_tv, splits_tv, fed_proc_dir / f"graph_bank_{bid}.npz", n_tv, device, FANOUTS)
        for bid in range(5)
    ]
    global_pw, _, _ = compute_global_pos_weight(clients)
    client_weights_t = []
    for bid in range(5):
        bg = np.load(fed_proc_dir / f"graph_bank_{bid}.npz")
        gids_tv = bg["global_node_ids"][bg["global_node_ids"] < n_tv]
        b_tr_global = gids_tv[splits_tv[gids_tv] == "train"]
        # Use shared time-span normalization (server shares global train [dt_min, dt_max]).
        t_min, t_max = float(dts_tr.min()), float(dts_tr.max())
        age = (t_max - dts_tv[b_tr_global].astype(np.float64)) / max(t_max - t_min, 1.0)
        wb = np.exp(-best_lam * age)
        wb = (wb / max(float(wb.mean()), 1e-12)).astype(np.float32)
        client_weights_t.append(torch.from_numpy(wb).to(device))

    fed_rows = []
    for seed in SEEDS:
        _set_seed(seed)
        gm = CausalGAT(int(X_num_tv.shape[1]), vocab_sizes, D_MODEL, N_LAYERS, N_HEADS, N_ETYPES, DROPOUT).to(device)
        g_state = {k: v.detach().cpu().clone() for k, v in gm.state_dict().items()}
        best_pr, best_r, best_m, best_p, no_imp = -1.0, 0, {}, None, 0
        t0 = time.perf_counter()
        for rnd in range(1, MAX_ROUNDS + 1):
            c_states = []
            c_ns = []
            for c, cw in zip(clients, client_weights_t):
                st = _client_train_weighted(
                    g_state, c, cw, int(X_num_tv.shape[1]), vocab_sizes, global_pw, best_wd,
                    round_seed=seed * 10000 + rnd * 100 + c.bank_id, device=device,
                )
                c_states.append(st)
                c_ns.append(float(c.n_train))
            g_state = fedavg_aggregate(c_states, c_ns)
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
        print(f"  [FedAvg_rec{best_lam} s={seed}] r={best_r:02d} PR={best_m['pr_auc']:.4f} ROC={best_m['roc_auc']:.4f} Rec@1%={best_m['recall_at_1pct_fpr']:.4f} slice4={sr[-1]['pr_auc']:.4f} time={time.perf_counter()-t0:.1f}s", flush=True)
        fed_rows.append({
            "mode": "fedavg_E1", "config": f"FedAvg_E1_rec{best_lam}_wd{best_wd}",
            "recency_lam": best_lam, "wd": best_wd, "seed": seed, "best_ep": best_r,
            "val_pr_auc": best_m["pr_auc"], "val_roc_auc": best_m["roc_auc"], "val_rec1fpr": best_m["recall_at_1pct_fpr"],
            "slice0_pr": sr[0]["pr_auc"], "slice4_pr": sr[-1]["pr_auc"], "slice_drop": sr[-1]["pr_auc"] - sr[0]["pr_auc"],
        })

    all_df = pd.concat([df_c, pd.DataFrame(fed_rows)], ignore_index=True)
    all_sum = (
        all_df.groupby(["mode", "config", "recency_lam", "wd"], sort=False)
        .agg(val_pr_mean=("val_pr_auc", "mean"), val_pr_std=("val_pr_auc", "std"), val_roc_mean=("val_roc_auc", "mean"), val_rec1_mean=("val_rec1fpr", "mean"), slice0_pr=("slice0_pr", "mean"), slice4_pr=("slice4_pr", "mean"), slice_drop=("slice_drop", "mean"))
        .reset_index()
    )
    all_df.to_csv(out_dir / "p1_iter2_runs.csv", index=False)
    all_sum.to_csv(out_dir / "p1_iter2_summary.csv", index=False)
    print("\n=== Improve P1 Iteration 2 Full Summary (Centralized + FedAvg E=1) ===")
    print(all_sum.to_string(index=False))


if __name__ == "__main__":
    run_p1_iter2()
