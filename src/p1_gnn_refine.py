"""Improve P1 (branch improve-p1-drift-tabular): CausalGAT edge pruning & drift check on val only.

Why this module exists:
- Keeps CausalGAT (`src/model.py`) and frozen `v1`/`graph_v1` completely untouched.
- Tests two minimal, high-leverage hypotheses strictly on `v1-fed` train->val
  (never reading `test` or `monitor`, 3 seeds):
  1. Edge-type pruning: `full [0,1,3]` vs `self_only` vs `uid_only [0]` vs `[0,1]`.
  2. Exponential recency loss weighting (`lambda in {0.0, 0.5, 1.0}`) to counter
     temporal concept drift, plus chronological 5-slice `val` drift & unlabeled
     rolling-quantile threshold recalibration diagnostics.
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
from src.io import load_config, resolve_path
from src.metrics import evaluate_binary_predictions, threshold_at_fpr
from src.model import CausalGAT
from src.sampler import CausalNeighborSampler


N_VAL_SLICES = 5


def filter_edge_types(
    nbr: np.ndarray,
    etype: np.ndarray,
    mask: np.ndarray,
    log_dt: np.ndarray,
    keep_types: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Keep slot-0 self-loop plus only neighbor edges whose etype is in `keep_types`."""
    keep_set = np.zeros_like(mask, dtype=bool)
    keep_set[:, 0] = mask[:, 0]  # Permanent slot-0 self-loop.
    if keep_types:
        type_ok = np.isin(etype[:, 1:], np.asarray(keep_types, dtype=etype.dtype))
        keep_set[:, 1:] = mask[:, 1:] & type_ok

    order = np.argsort(~keep_set, axis=1, kind="stable")
    rows = np.arange(nbr.shape[0])[:, None]
    out_nbr = nbr[rows, order].copy()
    out_et = etype[rows, order].copy()
    out_mk = keep_set[rows, order].copy()
    out_dt = log_dt[rows, order].copy()
    out_nbr[~out_mk] = 0
    out_et[~out_mk] = 0
    out_dt[~out_mk] = 0.0
    return out_nbr, out_et, out_mk, out_dt


def compute_recency_weights(dts_train: np.ndarray, lam: float) -> np.ndarray:
    """Exponential recency weights normalized to mean 1.0 (latest train row = highest)."""
    if lam <= 0.0:
        return np.ones(len(dts_train), dtype=np.float32)
    t = dts_train.astype(np.float64)
    span = max(float(t.max() - t.min()), 1.0)
    age = (float(t.max()) - t) / span  # 0 (newest) .. 1 (oldest)
    w = np.exp(-float(lam) * age)
    w = w / max(float(w.mean()), 1e-12)
    return w.astype(np.float32)


def _train_eval_gat_config(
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
    seed: int,
    label: str,
) -> tuple[dict[str, float], np.ndarray, int, float]:
    """Train one CausalGAT run with optional sample weights; early-stop on pooled val PR-AUC."""
    _set_seed(seed)
    device = x_num_t.device
    use_amp = device.type == "cuda"

    model = CausalGAT(
        num_features=int(x_num_t.shape[1]),
        vocab_sizes=vocab_sizes,
        d_model=D_MODEL,
        n_layers=N_LAYERS,
        n_heads=N_HEADS,
        n_etypes=N_ETYPES,
        dropout=DROPOUT,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device),
        reduction="none",
    )
    gen = torch.Generator(device=device).manual_seed(seed)

    best_pr = -1.0
    best_ep = 0
    best_m: dict[str, float] = {}
    best_probs: np.ndarray | None = None
    no_imp = 0
    t0 = time.perf_counter()

    for ep in range(1, MAX_EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(tr_idx_t), generator=gen, device=device)
        for start in range(0, len(tr_idx_t), BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            b_nodes = tr_idx_t[idx]
            in_nodes, blocks = sampler.sample_blocks(b_nodes)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=use_amp):
                logits = model(x_num_t[in_nodes], x_cat_t[in_nodes], blocks)
                per_row = criterion(logits, y_tr_t[idx])
                loss = (per_row * w_tr_t[idx]).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()

        probs = _predict_gat(model, sampler, x_num_t, x_cat_t, va_idx_t, batch_size=2048, use_amp=use_amp)
        m = evaluate_binary_predictions(y_va_np, probs)
        if m["pr_auc"] > best_pr + 1e-5:
            best_pr = float(m["pr_auc"])
            best_ep = ep
            best_m = m
            best_probs = probs
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= PATIENCE:
                break

    elapsed = time.perf_counter() - t0
    assert best_probs is not None
    print(
        f"  [{label} s={seed}] ep={best_ep:02d} PR={best_m['pr_auc']:.4f} "
        f"ROC={best_m['roc_auc']:.4f} Rec@1%={best_m['recall_at_1pct_fpr']:.4f} time={elapsed:.1f}s",
        flush=True,
    )
    return best_m, best_probs, best_ep, elapsed


def _slice_drift_metrics(y_va: np.ndarray, probs: np.ndarray, n_slices: int = N_VAL_SLICES) -> list[dict[str, float]]:
    """Measure chronological val-slice PR-AUC and frozen vs rolling-quantile 1% FPR stability."""
    n = len(y_va)
    edges = np.linspace(0, n, n_slices + 1, dtype=int)
    rows: list[dict[str, float]] = []

    p0, y0 = probs[edges[0] : edges[1]], y_va[edges[0] : edges[1]]
    thr_frozen = threshold_at_fpr(y0, p0, 0.01)
    prev_probs = p0

    for s in range(n_slices):
        ys = y_va[edges[s] : edges[s + 1]]
        ps = probs[edges[s] : edges[s + 1]]
        m = evaluate_binary_predictions(ys, ps)
        neg = ys == 0
        pos = ys == 1
        fpr_frozen = float((ps[neg] >= thr_frozen).mean())
        tpr_frozen = float((ps[pos] >= thr_frozen).mean())
        # Unlabeled rolling threshold: 99th percentile of previous chronological slice's scores.
        thr_roll = float(np.quantile(prev_probs, 0.99)) if s > 0 else thr_frozen
        fpr_roll = float((ps[neg] >= thr_roll).mean())
        tpr_roll = float((ps[pos] >= thr_roll).mean())
        rows.append(
            {
                "slice_id": s,
                "n_rows": int(len(ys)),
                "fraud_rate": float(ys.mean()),
                "pr_auc": float(m["pr_auc"]),
                "roc_auc": float(m["roc_auc"]),
                "rec1fpr": float(m["recall_at_1pct_fpr"]),
                "fpr_frozen_thr": fpr_frozen,
                "tpr_frozen_thr": tpr_frozen,
                "fpr_rolling_q99": fpr_roll,
                "tpr_rolling_q99": tpr_roll,
            }
        )
        prev_probs = ps
    return rows


def run_p1_gnn_refine(save_outputs: bool = True) -> dict[str, Any]:
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    fed_proc_dir = proc_dir / "v1_fed"
    fed_art_dir = resolve_path(cfg["paths"]["artifacts_dir"]) / "v1_fed"
    out_dir = resolve_path(cfg["paths"]["reports_dir"]) / "improve_p1"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    meta = pd.read_parquet(proc_dir / "meta.parquet")
    splits = meta["split"].to_numpy(dtype=str)
    tr_idx = np.flatnonzero(splits == "train")
    va_idx = np.flatnonzero(splits == "val")
    n_tv = int(va_idx.max()) + 1
    assert np.all(splits[:n_tv] != "test") and np.all(splits[:n_tv] != "monitor")

    feat_info = json.loads((fed_art_dir / "features.json").read_text(encoding="utf-8"))
    vocab_info = json.loads((fed_art_dir / "vocab.json").read_text(encoding="utf-8"))
    vocab_sizes = [vocab_info["vocab_sizes"][c] for c in feat_info["cat_features"]]

    X_num_tv = np.load(fed_proc_dir / "X_num.npy")[:n_tv]
    X_cat_tv = np.load(fed_proc_dir / "X_cat.npy")[:n_tv]
    y_tv = np.load(fed_proc_dir / "y.npy")[:n_tv]
    dts_tr = meta["TransactionDT"].to_numpy(dtype=np.int64)[tr_idx]

    y_tr_np = y_tv[tr_idx]
    y_va_np = y_tv[va_idx]
    n_pos = int(y_tr_np.sum())
    n_neg = int(len(y_tr_np) - n_pos)
    pos_weight = float(math.sqrt(n_neg / max(n_pos, 1)))

    x_num_t = torch.from_numpy(np.ascontiguousarray(X_num_tv, dtype=np.float32)).to(device)
    x_cat_t = torch.from_numpy(np.ascontiguousarray(X_cat_tv, dtype=np.int64)).to(device)
    y_tr_t = torch.from_numpy(np.ascontiguousarray(y_tr_np, dtype=np.float32)).to(device)
    tr_idx_t = torch.from_numpy(tr_idx).to(device)
    va_idx_t = torch.from_numpy(va_idx).to(device)

    g_v1 = np.load(proc_dir / "graph_v1.npz")
    raw_nbr, raw_et, raw_mk, raw_dt = (
        g_v1["nbr"][:n_tv],
        g_v1["etype"][:n_tv],
        g_v1["mask"][:n_tv],
        g_v1["log_dt"][:n_tv],
    )

    configs = [
        ("full_0_1_3", (0, 1, 3), 0.0),
        ("self_only", (), 0.0),
        ("uid_only", (0,), 0.0),
        ("uid_card1addr1", (0, 1), 0.0),
        ("uid_only_rec0.5", (0,), 0.5),
        ("uid_only_rec1.0", (0,), 1.0),
        ("full_rec1.0", (0, 1, 3), 1.0),
    ]

    sampler_cache: dict[tuple[int, ...], CausalNeighborSampler] = {}
    run_rows: list[dict[str, Any]] = []
    slice_rows: list[dict[str, Any]] = []

    print(f"=== Improve P1: CausalGAT edge & recency screen (v1-fed, val only, pw={pos_weight:.4f}) ===", flush=True)
    for label, keep_types, lam in configs:
        if keep_types not in sampler_cache:
            fn, fe, fm, fd = filter_edge_types(raw_nbr, raw_et, raw_mk, raw_dt, keep_types)
            active_edges = int(fm[:, 1:].sum())
            iso_pct = 100.0 * float((~fm[:, 1:].any(axis=1)).mean())
            print(f"\n--- Graph {label}: active_edges={active_edges:,}, isolated={iso_pct:.2f}% ---", flush=True)
            sampler_cache[keep_types] = CausalNeighborSampler(
                torch.from_numpy(np.ascontiguousarray(fn, dtype=np.int64)).to(device),
                torch.from_numpy(np.ascontiguousarray(fe, dtype=np.int64)).to(device),
                torch.from_numpy(np.ascontiguousarray(fm, dtype=bool)).to(device),
                torch.from_numpy(np.ascontiguousarray(fd, dtype=np.float32)).to(device),
                fanouts=FANOUTS,
            )
        sampler = sampler_cache[keep_types]
        w_np = compute_recency_weights(dts_tr, lam)
        w_tr_t = torch.from_numpy(w_np).to(device)

        print(f"Config: {label} (edges={list(keep_types)}, recency_lam={lam})", flush=True)
        for seed in SEEDS:
            m, probs, best_ep, elapsed = _train_eval_gat_config(
                x_num_t, x_cat_t, y_tr_t, w_tr_t, tr_idx_t, va_idx_t, y_va_np,
                sampler, vocab_sizes, pos_weight, seed, label,
            )
            sr = _slice_drift_metrics(y_va_np, probs, N_VAL_SLICES)
            for row in sr:
                slice_rows.append({"config": label, "seed": seed, **row})
            run_rows.append(
                {
                    "config": label,
                    "edge_types": str(list(keep_types)),
                    "recency_lam": lam,
                    "seed": seed,
                    "best_epoch": best_ep,
                    "val_pr_auc": m["pr_auc"],
                    "val_roc_auc": m["roc_auc"],
                    "val_rec1fpr": m["recall_at_1pct_fpr"],
                    "slice0_pr": sr[0]["pr_auc"],
                    "slice4_pr": sr[-1]["pr_auc"],
                    "slice_drop": sr[-1]["pr_auc"] - sr[0]["pr_auc"],
                    "late_fpr_frozen": sr[-1]["fpr_frozen_thr"],
                    "late_fpr_rolling_q99": sr[-1]["fpr_rolling_q99"],
                    "elapsed_sec": elapsed,
                }
            )

    runs_df = pd.DataFrame(run_rows)
    slices_df = pd.DataFrame(slice_rows)
    sum_df = (
        runs_df.groupby(["config", "edge_types", "recency_lam"], sort=False)
        .agg(
            val_pr_mean=("val_pr_auc", "mean"),
            val_pr_std=("val_pr_auc", "std"),
            val_roc_mean=("val_roc_auc", "mean"),
            val_rec1_mean=("val_rec1fpr", "mean"),
            slice0_pr_mean=("slice0_pr", "mean"),
            slice4_pr_mean=("slice4_pr", "mean"),
            slice_drop_mean=("slice_drop", "mean"),
            late_fpr_frozen=("late_fpr_frozen", "mean"),
            late_fpr_rolling_q99=("late_fpr_rolling_q99", "mean"),
        )
        .reset_index()
    )

    if save_outputs:
        out_dir.mkdir(parents=True, exist_ok=True)
        runs_df.to_csv(out_dir / "p1_runs.csv", index=False)
        sum_df.to_csv(out_dir / "p1_summary.csv", index=False)
        slices_df.to_csv(out_dir / "p1_drift_slices.csv", index=False)

    print("\n=== Improve P1 Summary (CausalGAT only, v1-fed val, 3 seeds) ===")
    print(sum_df.to_string(index=False))
    return {"summary": sum_df.to_dict(orient="records")}


if __name__ == "__main__":
    run_p1_gnn_refine(save_outputs=True)
