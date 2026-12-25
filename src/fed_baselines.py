"""Phase 2 P2 non-federated baselines (centralized & local-only GAT and MLP on v1-fed).

Why this module exists:
- Establishes the exact validation-only upper bound (centralized pooled train)
  and lower bound (local-only per-bank train) on `v1-fed` using the identical
  Phase 1 model definitions (`src/model.py`) and hyperparameters (3 layers,
  4 heads, d_model=128, dropout=0.3, AdamW lr=1e-3 wd=1e-4, batch_size=1024,
  patience=8 on val PR-AUC, pos_weight=sqrt(neg/pos), AMP on CUDA).
- Never reads test or monitor rows; restricts all tensors and graphs strictly
  to `[:max_val_idx + 1]`.
- Reports both per-bank PR-AUC alongside each bank's base fraud rate and pooled
  val metrics, plus wall-clock seconds/epoch and peak GPU VRAM / host RAM.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn as nn

from src.io import load_config, resolve_path
from src.metrics import evaluate_binary_predictions
from src.model import BaselineMLP, CausalGAT
from src.sampler import CausalNeighborSampler


SEEDS = (42, 43, 44)
D_MODEL = 128
N_LAYERS = 3
N_HEADS = 4
N_ETYPES = 5
DROPOUT = 0.3
LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 1024
MAX_EPOCHS = 50
PATIENCE = 8
GRAD_CLIP = 1.0
FANOUTS = (10, 5, 3)


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _get_peak_rss_mb() -> float:
    proc = psutil.Process()
    mi = proc.memory_info()
    # On Windows, peak_wset captures true process peak working set if present.
    peak_bytes = getattr(mi, "peak_wset", mi.rss)
    return float(max(peak_bytes, mi.rss) / (1024**2))


@torch.no_grad()
def _predict_gat(
    model: CausalGAT,
    sampler: CausalNeighborSampler,
    x_num: torch.Tensor,
    x_cat: torch.Tensor,
    node_indices: torch.Tensor,
    batch_size: int = 2048,
    use_amp: bool = True,
) -> np.ndarray:
    model.eval()
    probs = []
    device_type = x_num.device.type
    for start in range(0, len(node_indices), batch_size):
        b_nodes = node_indices[start : start + batch_size]
        in_nodes, blocks = sampler.sample_blocks(b_nodes)
        with torch.amp.autocast(device_type, enabled=use_amp and device_type == "cuda"):
            logits = model(x_num[in_nodes], x_cat[in_nodes], blocks)
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(probs)


@torch.no_grad()
def _predict_mlp(
    model: BaselineMLP,
    x_num: torch.Tensor,
    x_cat: torch.Tensor,
    node_indices: torch.Tensor,
    batch_size: int = 4096,
    use_amp: bool = True,
) -> np.ndarray:
    model.eval()
    probs = []
    device_type = x_num.device.type
    for start in range(0, len(node_indices), batch_size):
        b_nodes = node_indices[start : start + batch_size]
        with torch.amp.autocast(device_type, enabled=use_amp and device_type == "cuda"):
            logits = model(x_num[b_nodes], x_cat[b_nodes])
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(probs)


def _train_single_gat(
    x_num: torch.Tensor,
    x_cat: torch.Tensor,
    y_all_np: np.ndarray,
    nbr: torch.Tensor,
    etype: torch.Tensor,
    mask: torch.Tensor,
    log_dt: torch.Tensor,
    tr_idx_t: torch.Tensor,
    es_va_idx_t: torch.Tensor,
    es_y_va_np: np.ndarray,
    vocab_sizes: list[int],
    seed: int,
    eval_pooled_data: dict[str, Any] | None = None,
    save_ckpt_path: Path | None = None,
    tag: str = "",
) -> dict[str, Any]:
    """Train one CausalGAT run with Phase 1 hyperparameters and early-stop on es_va_idx_t."""
    _set_seed(seed)
    device = x_num.device
    use_amp = device.type == "cuda"

    tr_idx_np = tr_idx_t.cpu().numpy()
    y_tr_np = y_all_np[tr_idx_np]
    n_pos = max(int(y_tr_np.sum()), 1)
    n_neg = max(int(len(y_tr_np) - n_pos), 1)
    pos_weight = float(math.sqrt(n_neg / n_pos))
    y_tr_t = torch.from_numpy(np.ascontiguousarray(y_tr_np, dtype=np.float32)).to(device)

    sampler = CausalNeighborSampler(nbr, etype, mask, log_dt, fanouts=FANOUTS)
    model = CausalGAT(
        num_features=int(x_num.shape[1]),
        vocab_sizes=vocab_sizes,
        d_model=D_MODEL,
        n_layers=N_LAYERS,
        n_heads=N_HEADS,
        n_etypes=N_ETYPES,
        dropout=DROPOUT,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device))
    gen = torch.Generator(device=device).manual_seed(seed)

    if use_amp:
        torch.cuda.reset_peak_memory_stats(device)

    best_pr = -1.0
    best_epoch = 0
    best_own_metrics: dict[str, float] = {}
    best_own_probs: np.ndarray | None = None
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    epoch_times: list[float] = []

    for epoch in range(1, MAX_EPOCHS + 1):
        t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(len(tr_idx_t), generator=gen, device=device)
        for start in range(0, len(tr_idx_t), BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            b_nodes = tr_idx_t[idx]
            in_nodes, blocks = sampler.sample_blocks(b_nodes)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x_num[in_nodes], x_cat[in_nodes], blocks)
                loss = criterion(logits, y_tr_t[idx])

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()

        va_probs = _predict_gat(model, sampler, x_num, x_cat, es_va_idx_t, batch_size=2048, use_amp=use_amp)
        m = evaluate_binary_predictions(es_y_va_np, va_probs)
        if use_amp:
            torch.cuda.synchronize(device)
        epoch_times.append(time.perf_counter() - t0)

        if m["pr_auc"] > best_pr + 1e-5:
            best_pr = m["pr_auc"]
            best_epoch = epoch
            best_own_metrics = m
            best_own_probs = va_probs
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                break

    peak_gpu_mb = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if use_amp else 0.0
    peak_ram_mb = _get_peak_rss_mb()

    assert best_state is not None and best_own_probs is not None
    if save_ckpt_path is not None:
        save_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, save_ckpt_path)

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    pooled_metrics = best_own_metrics
    pooled_probs = best_own_probs
    if eval_pooled_data is not None:
        pooled_sampler = eval_pooled_data["sampler"]
        pooled_probs = _predict_gat(
            model,
            pooled_sampler,
            eval_pooled_data["x_num"],
            eval_pooled_data["x_cat"],
            eval_pooled_data["va_idx_t"],
            batch_size=2048,
            use_amp=use_amp,
        )
        pooled_metrics = evaluate_binary_predictions(eval_pooled_data["y_va_np"], pooled_probs)

    sec_per_ep = float(np.mean(epoch_times))
    print(
        f"  [{tag} s={seed}] ep={best_epoch}/{len(epoch_times)} pw={pos_weight:.3f} "
        f"own_PR={best_own_metrics['pr_auc']:.4f} pooled_PR={pooled_metrics['pr_auc']:.4f} "
        f"pooled_ROC={pooled_metrics['roc_auc']:.4f} sec/ep={sec_per_ep:.2f} "
        f"gpu={peak_gpu_mb:.0f}MB ram={peak_ram_mb:.0f}MB",
        flush=True,
    )
    return {
        "best_epoch": int(best_epoch),
        "epochs_run": int(len(epoch_times)),
        "pos_weight": pos_weight,
        "own_metrics": best_own_metrics,
        "own_probs": best_own_probs,
        "pooled_metrics": pooled_metrics,
        "pooled_probs": pooled_probs,
        "sec_per_epoch": sec_per_ep,
        "peak_gpu_mb": peak_gpu_mb,
        "peak_ram_mb": peak_ram_mb,
    }


def _train_single_mlp(
    x_num: torch.Tensor,
    x_cat: torch.Tensor,
    y_all_np: np.ndarray,
    tr_idx_t: torch.Tensor,
    es_va_idx_t: torch.Tensor,
    es_y_va_np: np.ndarray,
    vocab_sizes: list[int],
    seed: int,
    eval_pooled_data: dict[str, Any] | None = None,
    save_ckpt_path: Path | None = None,
    tag: str = "",
) -> dict[str, Any]:
    """Train one BaselineMLP run with Phase 1 hyperparameters and early-stop on es_va_idx_t."""
    _set_seed(seed)
    device = x_num.device
    use_amp = device.type == "cuda"

    tr_idx_np = tr_idx_t.cpu().numpy()
    y_tr_np = y_all_np[tr_idx_np]
    n_pos = max(int(y_tr_np.sum()), 1)
    n_neg = max(int(len(y_tr_np) - n_pos), 1)
    pos_weight = float(math.sqrt(n_neg / n_pos))
    y_tr_t = torch.from_numpy(np.ascontiguousarray(y_tr_np, dtype=np.float32)).to(device)

    model = BaselineMLP(
        num_features=int(x_num.shape[1]),
        vocab_sizes=vocab_sizes,
        d_model=D_MODEL,
        n_blocks=N_LAYERS,
        dropout=DROPOUT,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device))
    gen = torch.Generator(device=device).manual_seed(seed)

    if use_amp:
        torch.cuda.reset_peak_memory_stats(device)

    best_pr = -1.0
    best_epoch = 0
    best_own_metrics: dict[str, float] = {}
    best_own_probs: np.ndarray | None = None
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    epoch_times: list[float] = []

    for epoch in range(1, MAX_EPOCHS + 1):
        t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(len(tr_idx_t), generator=gen, device=device)
        for start in range(0, len(tr_idx_t), BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            b_nodes = tr_idx_t[idx]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x_num[b_nodes], x_cat[b_nodes])
                loss = criterion(logits, y_tr_t[idx])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()

        va_probs = _predict_mlp(model, x_num, x_cat, es_va_idx_t, batch_size=4096, use_amp=use_amp)
        m = evaluate_binary_predictions(es_y_va_np, va_probs)
        if use_amp:
            torch.cuda.synchronize(device)
        epoch_times.append(time.perf_counter() - t0)

        if m["pr_auc"] > best_pr + 1e-5:
            best_pr = m["pr_auc"]
            best_epoch = epoch
            best_own_metrics = m
            best_own_probs = va_probs
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                break

    peak_gpu_mb = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if use_amp else 0.0
    peak_ram_mb = _get_peak_rss_mb()

    assert best_state is not None and best_own_probs is not None
    if save_ckpt_path is not None:
        save_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, save_ckpt_path)

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    pooled_metrics = best_own_metrics
    pooled_probs = best_own_probs
    if eval_pooled_data is not None:
        pooled_probs = _predict_mlp(
            model,
            eval_pooled_data["x_num"],
            eval_pooled_data["x_cat"],
            eval_pooled_data["va_idx_t"],
            batch_size=4096,
            use_amp=use_amp,
        )
        pooled_metrics = evaluate_binary_predictions(eval_pooled_data["y_va_np"], pooled_probs)

    sec_per_ep = float(np.mean(epoch_times))
    print(
        f"  [{tag} s={seed}] ep={best_epoch}/{len(epoch_times)} pw={pos_weight:.3f} "
        f"own_PR={best_own_metrics['pr_auc']:.4f} pooled_PR={pooled_metrics['pr_auc']:.4f} "
        f"pooled_ROC={pooled_metrics['roc_auc']:.4f} sec/ep={sec_per_ep:.2f} "
        f"gpu={peak_gpu_mb:.0f}MB ram={peak_ram_mb:.0f}MB",
        flush=True,
    )
    return {
        "best_epoch": int(best_epoch),
        "epochs_run": int(len(epoch_times)),
        "pos_weight": pos_weight,
        "own_metrics": best_own_metrics,
        "own_probs": best_own_probs,
        "pooled_metrics": pooled_metrics,
        "pooled_probs": pooled_probs,
        "sec_per_epoch": sec_per_ep,
        "peak_gpu_mb": peak_gpu_mb,
        "peak_ram_mb": peak_ram_mb,
    }


def _agg_mean_std(vals: pd.Series) -> tuple[float, float]:
    return float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0


def run_p2_baselines(save_outputs: bool = True) -> dict[str, Any]:
    """Run centralized & local-only CausalGAT and BaselineMLP baselines on v1-fed (val only)."""
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    fed_proc_dir = proc_dir / "v1_fed"
    fed_art_dir = resolve_path(cfg["paths"]["artifacts_dir"]) / "v1_fed"
    fed_rep_dir = resolve_path(cfg["paths"]["reports_dir"]) / "fed"
    ckpt_dir = resolve_path(cfg["paths"]["artifacts_dir"]) / "checkpoints" / "p2"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"P2 running on device={device} (CUDA={torch.cuda.is_available()})", flush=True)

    meta = pd.read_parquet(proc_dir / "meta.parquet")
    feat_info = json.loads((fed_art_dir / "features.json").read_text(encoding="utf-8"))
    vocab_info = json.loads((fed_art_dir / "vocab.json").read_text(encoding="utf-8"))
    vocab_sizes = [vocab_info["vocab_sizes"][c] for c in feat_info["cat_features"]]

    # Strictly restrict to train + val ONLY (never load test or monitor slices).
    splits = meta["split"].to_numpy(dtype=str)
    tr_idx_all = np.flatnonzero(splits == "train")
    va_idx_all = np.flatnonzero(splits == "val")
    n_tv = int(va_idx_all.max()) + 1
    assert np.all(splits[:n_tv] != "test") and np.all(splits[:n_tv] != "monitor"), (
        "Unexpected test/monitor rows inside [:max_val_idx+1]"
    )

    X_num_tv = np.load(fed_proc_dir / "X_num.npy")[:n_tv]
    X_cat_tv = np.load(fed_proc_dir / "X_cat.npy")[:n_tv]
    y_tv = np.load(fed_proc_dir / "y.npy")[:n_tv]
    bank_ids_tv = meta["bank_id"].to_numpy(dtype=np.int8)[:n_tv]
    splits_tv = splits[:n_tv]

    g_v1 = np.load(proc_dir / "graph_v1.npz")
    x_num_t = torch.from_numpy(np.ascontiguousarray(X_num_tv, dtype=np.float32)).to(device)
    x_cat_t = torch.from_numpy(np.ascontiguousarray(X_cat_tv, dtype=np.int64)).to(device)
    nbr_t = torch.from_numpy(np.ascontiguousarray(g_v1["nbr"][:n_tv], dtype=np.int64)).to(device)
    et_t = torch.from_numpy(np.ascontiguousarray(g_v1["etype"][:n_tv], dtype=np.int64)).to(device)
    mk_t = torch.from_numpy(np.ascontiguousarray(g_v1["mask"][:n_tv], dtype=bool)).to(device)
    dt_t = torch.from_numpy(np.ascontiguousarray(g_v1["log_dt"][:n_tv], dtype=np.float32)).to(device)

    tr_idx_t = torch.from_numpy(tr_idx_all).to(device)
    va_idx_t = torch.from_numpy(va_idx_all).to(device)
    y_va_pooled = y_tv[va_idx_all]
    pooled_val_base_rate = float(y_va_pooled.mean())
    va_bank_ids = bank_ids_tv[va_idx_all]

    pooled_sampler = CausalNeighborSampler(nbr_t, et_t, mk_t, dt_t, fanouts=FANOUTS)
    pooled_eval_bundle = {
        "x_num": x_num_t,
        "x_cat": x_cat_t,
        "va_idx_t": va_idx_t,
        "y_va_np": y_va_pooled,
        "sampler": pooled_sampler,
    }

    run_rows: list[dict[str, Any]] = []
    cent_per_bank_rows: list[dict[str, Any]] = []

    # --- 1. Centralized CausalGAT & BaselineMLP (upper reference) ---
    print("\n=== P2 Step 1/2: Centralized Baselines on v1-fed (3 seeds) ===", flush=True)
    for model_name in ["CausalGAT", "BaselineMLP"]:
        for seed in SEEDS:
            if model_name == "CausalGAT":
                res = _train_single_gat(
                    x_num_t, x_cat_t, y_tv, nbr_t, et_t, mk_t, dt_t,
                    tr_idx_t, va_idx_t, y_va_pooled, vocab_sizes, seed,
                    eval_pooled_data=None,
                    save_ckpt_path=ckpt_dir / f"centralized_gat_s{seed}.pt",
                    tag="CENT-GAT",
                )
            else:
                res = _train_single_mlp(
                    x_num_t, x_cat_t, y_tv,
                    tr_idx_t, va_idx_t, y_va_pooled, vocab_sizes, seed,
                    eval_pooled_data=None,
                    save_ckpt_path=ckpt_dir / f"centralized_mlp_s{seed}.pt",
                    tag="CENT-MLP",
                )
            run_rows.append(
                {
                    "setting": "centralized",
                    "model": model_name,
                    "bank_id": -1,
                    "seed": seed,
                    "train_rows": int(len(tr_idx_all)),
                    "best_epoch": res["best_epoch"],
                    "epochs_run": res["epochs_run"],
                    "pos_weight": res["pos_weight"],
                    "own_val_rows": int(len(y_va_pooled)),
                    "own_val_base_rate": pooled_val_base_rate,
                    "own_val_pr_auc": res["own_metrics"]["pr_auc"],
                    "own_val_roc_auc": res["own_metrics"]["roc_auc"],
                    "own_val_rec1fpr": res["own_metrics"]["recall_at_1pct_fpr"],
                    "pooled_val_base_rate": pooled_val_base_rate,
                    "pooled_val_pr_auc": res["pooled_metrics"]["pr_auc"],
                    "pooled_val_roc_auc": res["pooled_metrics"]["roc_auc"],
                    "pooled_val_rec1fpr": res["pooled_metrics"]["recall_at_1pct_fpr"],
                    "sec_per_epoch": res["sec_per_epoch"],
                    "peak_gpu_mb": res["peak_gpu_mb"],
                    "peak_ram_mb": res["peak_ram_mb"],
                }
            )
            # Also score centralized model on each bank's val slice.
            for bid in range(5):
                sel = va_bank_ids == bid
                bm = evaluate_binary_predictions(y_va_pooled[sel], res["pooled_probs"][sel])
                cent_per_bank_rows.append(
                    {
                        "setting": "centralized",
                        "model": model_name,
                        "bank_id": bid,
                        "seed": seed,
                        "val_rows": int(sel.sum()),
                        "val_base_rate": float(y_va_pooled[sel].mean()),
                        "pr_auc": bm["pr_auc"],
                        "roc_auc": bm["roc_auc"],
                        "recall_at_1pct_fpr": bm["recall_at_1pct_fpr"],
                    }
                )

    # --- 2. Local-only CausalGAT & BaselineMLP per bank ---
    print("\n=== P2 Step 2/2: Local-Only Baselines per Bank on v1-fed (5 banks x 3 seeds) ===", flush=True)
    for bid in range(5):
        bg = np.load(fed_proc_dir / f"graph_bank_{bid}.npz")
        gids = bg["global_node_ids"]
        tv_mask_b = gids < n_tv
        gids_tv = gids[tv_mask_b]
        n_b_tv = len(gids_tv)

        b_splits = splits_tv[gids_tv]
        b_tr_local = np.flatnonzero(b_splits == "train")
        b_va_local = np.flatnonzero(b_splits == "val")
        assert np.all(b_splits != "test") and np.all(b_splits != "monitor")

        bx_num = torch.from_numpy(np.ascontiguousarray(X_num_tv[gids_tv], dtype=np.float32)).to(device)
        bx_cat = torch.from_numpy(np.ascontiguousarray(X_cat_tv[gids_tv], dtype=np.int64)).to(device)
        by_tv = y_tv[gids_tv]
        by_va = by_tv[b_va_local]
        b_va_base_rate = float(by_va.mean())

        bnbr = torch.from_numpy(np.ascontiguousarray(bg["nbr"][:n_b_tv], dtype=np.int64)).to(device)
        bet = torch.from_numpy(np.ascontiguousarray(bg["etype"][:n_b_tv], dtype=np.int64)).to(device)
        bmk = torch.from_numpy(np.ascontiguousarray(bg["mask"][:n_b_tv], dtype=bool)).to(device)
        bdt = torch.from_numpy(np.ascontiguousarray(bg["log_dt"][:n_b_tv], dtype=np.float32)).to(device)
        # Verify strictly no reference past n_b_tv inside bank train+val graph.
        assert int(bnbr[bmk].max().item()) < n_b_tv

        b_tr_t = torch.from_numpy(b_tr_local).to(device)
        b_va_t = torch.from_numpy(b_va_local).to(device)

        for model_name in ["CausalGAT", "BaselineMLP"]:
            for seed in SEEDS:
                if model_name == "CausalGAT":
                    res = _train_single_gat(
                        bx_num, bx_cat, by_tv, bnbr, bet, bmk, bdt,
                        b_tr_t, b_va_t, by_va, vocab_sizes, seed,
                        eval_pooled_data=pooled_eval_bundle,
                        save_ckpt_path=ckpt_dir / f"local_bank{bid}_gat_s{seed}.pt",
                        tag=f"LOC-B{bid}-GAT",
                    )
                else:
                    res = _train_single_mlp(
                        bx_num, bx_cat, by_tv,
                        b_tr_t, b_va_t, by_va, vocab_sizes, seed,
                        eval_pooled_data=pooled_eval_bundle,
                        save_ckpt_path=ckpt_dir / f"local_bank{bid}_mlp_s{seed}.pt",
                        tag=f"LOC-B{bid}-MLP",
                    )
                run_rows.append(
                    {
                        "setting": "local_only",
                        "model": model_name,
                        "bank_id": bid,
                        "seed": seed,
                        "train_rows": int(len(b_tr_local)),
                        "best_epoch": res["best_epoch"],
                        "epochs_run": res["epochs_run"],
                        "pos_weight": res["pos_weight"],
                        "own_val_rows": int(len(by_va)),
                        "own_val_base_rate": b_va_base_rate,
                        "own_val_pr_auc": res["own_metrics"]["pr_auc"],
                        "own_val_roc_auc": res["own_metrics"]["roc_auc"],
                        "own_val_rec1fpr": res["own_metrics"]["recall_at_1pct_fpr"],
                        "pooled_val_base_rate": pooled_val_base_rate,
                        "pooled_val_pr_auc": res["pooled_metrics"]["pr_auc"],
                        "pooled_val_roc_auc": res["pooled_metrics"]["roc_auc"],
                        "pooled_val_rec1fpr": res["pooled_metrics"]["recall_at_1pct_fpr"],
                        "sec_per_epoch": res["sec_per_epoch"],
                        "peak_gpu_mb": res["peak_gpu_mb"],
                        "peak_ram_mb": res["peak_ram_mb"],
                    }
                )

    runs_df = pd.DataFrame(run_rows)
    cent_bank_df = pd.DataFrame(cent_per_bank_rows)

    # Aggregate summaries.
    summary_rows: list[dict[str, Any]] = []
    for model_name in ["CausalGAT", "BaselineMLP"]:
        c_sub = runs_df[(runs_df["setting"] == "centralized") & (runs_df["model"] == model_name)]
        pr_m, pr_s = _agg_mean_std(c_sub["pooled_val_pr_auc"])
        roc_m, roc_s = _agg_mean_std(c_sub["pooled_val_roc_auc"])
        rec_m, rec_s = _agg_mean_std(c_sub["pooled_val_rec1fpr"])
        summary_rows.append(
            {
                "setting": "centralized",
                "model": model_name,
                "bank_id": "all",
                "val_base_rate": pooled_val_base_rate,
                "own_pr_auc_mean": pr_m,
                "own_pr_auc_std": pr_s,
                "pooled_pr_auc_mean": pr_m,
                "pooled_pr_auc_std": pr_s,
                "pooled_roc_auc_mean": roc_m,
                "pooled_roc_auc_std": roc_s,
                "pooled_rec1fpr_mean": rec_m,
                "pooled_rec1fpr_std": rec_s,
                "sec_per_epoch_mean": float(c_sub["sec_per_epoch"].mean()),
                "peak_gpu_mb_max": float(c_sub["peak_gpu_mb"].max()),
                "peak_ram_mb_max": float(c_sub["peak_ram_mb"].max()),
            }
        )

        # Per-bank centralized metrics (evaluated on each bank's val slice).
        cb_sub = cent_bank_df[cent_bank_df["model"] == model_name]
        for bid in range(5):
            sub_b = cb_sub[cb_sub["bank_id"] == bid]
            b_pr_m, b_pr_s = _agg_mean_std(sub_b["pr_auc"])
            b_roc_m, b_roc_s = _agg_mean_std(sub_b["roc_auc"])
            b_rec_m, b_rec_s = _agg_mean_std(sub_b["recall_at_1pct_fpr"])
            summary_rows.append(
                {
                    "setting": "centralized_eval_per_bank",
                    "model": model_name,
                    "bank_id": str(bid),
                    "val_base_rate": float(sub_b["val_base_rate"].iloc[0]),
                    "own_pr_auc_mean": b_pr_m,
                    "own_pr_auc_std": b_pr_s,
                    "pooled_pr_auc_mean": math.nan,
                    "pooled_pr_auc_std": math.nan,
                    "pooled_roc_auc_mean": b_roc_m,
                    "pooled_roc_auc_std": b_roc_s,
                    "pooled_rec1fpr_mean": b_rec_m,
                    "pooled_rec1fpr_std": b_rec_s,
                    "sec_per_epoch_mean": math.nan,
                    "peak_gpu_mb_max": math.nan,
                    "peak_ram_mb_max": math.nan,
                }
            )

        # Local-only per bank + mean over 5 banks.
        l_sub = runs_df[(runs_df["setting"] == "local_only") & (runs_df["model"] == model_name)]
        for bid in range(5):
            sub_b = l_sub[l_sub["bank_id"] == bid]
            o_pr_m, o_pr_s = _agg_mean_std(sub_b["own_val_pr_auc"])
            p_pr_m, p_pr_s = _agg_mean_std(sub_b["pooled_val_pr_auc"])
            p_roc_m, p_roc_s = _agg_mean_std(sub_b["pooled_val_roc_auc"])
            p_rec_m, p_rec_s = _agg_mean_std(sub_b["pooled_val_rec1fpr"])
            summary_rows.append(
                {
                    "setting": "local_only",
                    "model": model_name,
                    "bank_id": str(bid),
                    "val_base_rate": float(sub_b["own_val_base_rate"].iloc[0]),
                    "own_pr_auc_mean": o_pr_m,
                    "own_pr_auc_std": o_pr_s,
                    "pooled_pr_auc_mean": p_pr_m,
                    "pooled_pr_auc_std": p_pr_s,
                    "pooled_roc_auc_mean": p_roc_m,
                    "pooled_roc_auc_std": p_roc_s,
                    "pooled_rec1fpr_mean": p_rec_m,
                    "pooled_rec1fpr_std": p_rec_s,
                    "sec_per_epoch_mean": float(sub_b["sec_per_epoch"].mean()),
                    "peak_gpu_mb_max": float(sub_b["peak_gpu_mb"].max()),
                    "peak_ram_mb_max": float(sub_b["peak_ram_mb"].max()),
                }
            )

        # Mean over banks (per seed averaged over 5 banks, then mean +/- std across 3 seeds).
        by_seed = l_sub.groupby("seed")[["own_val_pr_auc", "pooled_val_pr_auc", "pooled_val_roc_auc", "pooled_val_rec1fpr"]].mean()
        o_pr_m, o_pr_s = _agg_mean_std(by_seed["own_val_pr_auc"])
        p_pr_m, p_pr_s = _agg_mean_std(by_seed["pooled_val_pr_auc"])
        p_roc_m, p_roc_s = _agg_mean_std(by_seed["pooled_val_roc_auc"])
        p_rec_m, p_rec_s = _agg_mean_std(by_seed["pooled_val_rec1fpr"])
        summary_rows.append(
            {
                "setting": "local_only_mean_over_banks",
                "model": model_name,
                "bank_id": "mean_0..4",
                "val_base_rate": pooled_val_base_rate,
                "own_pr_auc_mean": o_pr_m,
                "own_pr_auc_std": o_pr_s,
                "pooled_pr_auc_mean": p_pr_m,
                "pooled_pr_auc_std": p_pr_s,
                "pooled_roc_auc_mean": p_roc_m,
                "pooled_roc_auc_std": p_roc_s,
                "pooled_rec1fpr_mean": p_rec_m,
                "pooled_rec1fpr_std": p_rec_s,
                "sec_per_epoch_mean": float(l_sub["sec_per_epoch"].mean()),
                "peak_gpu_mb_max": float(l_sub["peak_gpu_mb"].max()),
                "peak_ram_mb_max": float(l_sub["peak_ram_mb"].max()),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    p2_summary = {
        "device": str(device),
        "hyperparams": {
            "d_model": D_MODEL,
            "n_layers": N_LAYERS,
            "n_heads": N_HEADS,
            "n_etypes": N_ETYPES,
            "dropout": DROPOUT,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "grad_clip": GRAD_CLIP,
            "fanouts": list(FANOUTS),
            "seeds": list(SEEDS),
            "pos_weight_rule": "sqrt(neg/pos) on each run's own train labels",
            "local_early_stop": "each bank's own val PR-AUC",
        },
        "pooled_val_base_rate": pooled_val_base_rate,
        "summary": summary_rows,
    }

    if save_outputs:
        fed_rep_dir.mkdir(parents=True, exist_ok=True)
        runs_df.to_csv(fed_rep_dir / "p2_per_seed_runs.csv", index=False)
        cent_bank_df.to_csv(fed_rep_dir / "p2_per_bank_centralized.csv", index=False)
        summary_df.to_csv(fed_rep_dir / "p2_summary.csv", index=False)
        (fed_rep_dir / "p2_summary.json").write_text(json.dumps(p2_summary, indent=2), encoding="utf-8")

    print("\n=== P2 Summary Table ===")
    print(summary_df.to_string(index=False))
    return p2_summary


if __name__ == "__main__":
    run_p2_baselines(save_outputs=True)
