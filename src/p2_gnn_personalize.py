"""Improve P2 (branch improve-p2-gnn-noniid): Personalized CausalGAT on ProductCD (val only).

Why this module exists:
- On `feature_ProductCD` (cut graph), `FedProx mu=0.3` lifts pooled val PR-AUC
  to `0.4935 ± 0.0098`, yet bank-weighted val PR-AUC stays at `0.2775` and
  minority/high-fraud banks (`C`, `S`) still score higher with local-only
  models (`C: 0.7906`, `S: 0.6194`).
- Evaluates three simple, concentric personalization methods strictly on
  `train -> val` (zero `test`/`monitor` access, `src/model.py` unmodified,
  3 seeds, reusing saved `artifacts/checkpoints/p7/p4_*` checkpoints):
  1. `FedProx + Local FT` (full-model and head-only, bank-local `pos_weight`,
     plus optional train-prior odds shift correction for pooled calibration).
  2. `Model/Logit Mix` (bank-local interpolation of global `FedProx` + local
     `CausalGAT` logits, zero extra training).
  3. `FedPer` (federated shared CausalGAT trunk with `FedProx mu=0.3` +
     strictly bank-local `head` classification layer).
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
    N_ETYPES,
    N_HEADS,
    N_LAYERS,
    SEEDS,
    WEIGHT_DECAY,
    _set_seed,
)
from src.fed_client import BankClientData, compute_global_pos_weight, load_bank_client_data
from src.fed_noniid import assign_product_cd_banks, client_train_local_fedprox
from src.fed_p4_followup import _build_global_cut_val_graph
from src.fed_server import MAX_ROUNDS, PATIENCE, fedavg_aggregate
from src.fed_stats import apply_federated_transforms_per_bank, fit_federated_preprocessing
from src.features import apply_clean_spec, compute_engineered_features
from src.io import load_config, resolve_path
from src.metrics import evaluate_binary_predictions
from src.model import CausalGAT
from src.sampler import CausalNeighborSampler


NUM_BANKS = 5
PRODUCT_CD_NAMES = {0: "W", 1: "C", 2: "H", 3: "R", 4: "S"}
LOCAL_HEAD_PREFIXES = ("head.",)


def is_local_head_key(key: str) -> bool:
    """Return True if parameter belongs to a bank-personalized classification head."""
    return any(key.startswith(p) for p in LOCAL_HEAD_PREFIXES)


def merge_shared_and_local_head(
    shared_state: dict[str, torch.Tensor],
    local_head_state: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Build a bank's full state dict by combining shared trunk weights with its local head."""
    out = {k: v.detach().cpu().clone() for k, v in shared_state.items()}
    for k, v in local_head_state.items():
        if is_local_head_key(k):
            out[k] = v.detach().cpu().clone()
    return out


def compute_train_prior_logit_shift(
    n_pos_bank: int,
    n_tot_bank: int,
    n_pos_global: int,
    n_tot_global: int,
) -> float:
    """Bayes odds shift mapping bank-local log-odds back to the global train prior."""
    p_b = min(max(float(n_pos_bank) / max(float(n_tot_bank), 1.0), 1e-6), 1.0 - 1e-6)
    p_g = min(max(float(n_pos_global) / max(float(n_tot_global), 1.0), 1e-6), 1.0 - 1e-6)
    return float(math.log((p_b / (1.0 - p_b)) / (p_g / (1.0 - p_g))))


def _eval_pooled_and_weighted(
    y_va: np.ndarray,
    logits: np.ndarray,
    va_banks: np.ndarray,
) -> tuple[dict[str, float], dict[str, float], dict[int, float]]:
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits.astype(np.float64), -30.0, 30.0)))
    pooled_m = evaluate_binary_predictions(y_va, probs)
    total_n = float(len(y_va))
    w_pr, w_roc, w_rec = 0.0, 0.0, 0.0
    per_bank_pr: dict[int, float] = {}
    for bid in range(NUM_BANKS):
        sel = va_banks == bid
        bm = evaluate_binary_predictions(y_va[sel], probs[sel])
        per_bank_pr[bid] = float(bm["pr_auc"])
        wt = float(sel.sum()) / total_n
        w_pr += wt * float(bm["pr_auc"])
        w_roc += wt * float(bm["roc_auc"])
        w_rec += wt * float(bm["recall_at_1pct_fpr"])
    return pooled_m, {"pr_auc": w_pr, "roc_auc": w_roc, "recall_at_1pct_fpr": w_rec}, per_bank_pr


@torch.no_grad()
def _predict_logits_cut(
    model: CausalGAT,
    sampler: CausalNeighborSampler,
    x_num_t: torch.Tensor,
    x_cat_t: torch.Tensor,
    node_idx_t: torch.Tensor,
    use_amp: bool,
) -> np.ndarray:
    model.eval()
    parts = []
    for start in range(0, len(node_idx_t), 2048):
        in_nodes, blocks = sampler.sample_blocks(node_idx_t[start : start + 2048])
        with torch.amp.autocast(x_num_t.device.type, enabled=use_amp):
            logits = model(x_num_t[in_nodes], x_cat_t[in_nodes], blocks)
        parts.append(logits.float().cpu().numpy())
    return np.concatenate(parts)


def _finetune_bank(
    base_state: dict[str, torch.Tensor],
    client: BankClientData,
    num_features: int,
    vocab_sizes: list[int],
    ft_epochs: int,
    lr_ft: float,
    head_only: bool,
    seed: int,
    use_amp: bool,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Fine-tune a global checkpoint on one bank using bank-local pos_weight."""
    model = CausalGAT(num_features, vocab_sizes, D_MODEL, N_LAYERS, N_HEADS, N_ETYPES, DROPOUT).to(device)
    model.load_state_dict({k: v.to(device) for k, v in base_state.items()})
    if head_only:
        for name, p in model.named_parameters():
            p.requires_grad = is_local_head_key(name)
    model.train()

    local_pw = float(math.sqrt(max(client.n_neg, 1) / max(client.n_pos, 1)))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr_ft, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([local_pw], dtype=torch.float32, device=device))
    gen = torch.Generator(device=device).manual_seed(int(seed))

    for _ in range(ft_epochs):
        perm = torch.randperm(len(client.tr_idx_t), generator=gen, device=device)
        for start in range(0, len(client.tr_idx_t), BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            in_nodes, blocks = client.sampler.sample_blocks(client.tr_idx_t[idx])
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, enabled=use_amp):
                logits = model(client.x_num[in_nodes], client.x_cat[in_nodes], blocks)
                loss = crit(logits, client.y_tr_t[idx])
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
            scaler.step(opt)
            scaler.update()

    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _make_record(
    method: str,
    seed: int,
    y_va: np.ndarray,
    logits: np.ndarray,
    va_banks: np.ndarray,
) -> dict[str, Any]:
    pm, wm, pb = _eval_pooled_and_weighted(y_va, logits, va_banks)
    row: dict[str, Any] = {
        "method": method,
        "seed": seed,
        "pooled_pr_auc": pm["pr_auc"],
        "pooled_roc_auc": pm["roc_auc"],
        "pooled_rec1fpr": pm["recall_at_1pct_fpr"],
        "weighted_pr_auc": wm["pr_auc"],
        "weighted_roc_auc": wm["roc_auc"],
        "weighted_rec1fpr": wm["recall_at_1pct_fpr"],
    }
    for bid in range(NUM_BANKS):
        row[f"bank_{bid}_{PRODUCT_CD_NAMES[bid]}_pr"] = pb[bid]
    return row


def run_p2_personalize() -> None:
    cfg = load_config()
    interim_dir = resolve_path(cfg["paths"]["interim_dir"])
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    art_dir = resolve_path(cfg["paths"]["artifacts_dir"])
    p4_dir = proc_dir / "v1_fed" / "p4_feature_ProductCD"
    p7_ckpt = art_dir / "checkpoints" / "p7"
    out_dir = resolve_path(cfg["paths"]["reports_dir"]) / "improve_p2"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    pooled_feat = json.loads((art_dir / "features.json").read_text(encoding="utf-8"))
    pooled_trans = json.loads((art_dir / "transforms.json").read_text(encoding="utf-8"))
    num_order = list(pooled_feat["num_features"])
    cat_order = list(pooled_feat["cat_features"])

    meta = pd.read_parquet(proc_dir / "meta.parquet")
    y_all = np.load(proc_dir / "y.npy")
    splits = meta["split"].to_numpy(dtype=str)
    tr_mask = splits == "train"
    va_idx = np.flatnonzero(splits == "val")
    n_tv = int(va_idx.max()) + 1
    assert np.all(splits[:n_tv] != "test") and np.all(splits[:n_tv] != "monitor")
    splits_tv = splits[:n_tv]

    df_raw = pd.read_parquet(interim_dir / "merged_split.parquet")
    df_eng, _ = compute_engineered_features(df_raw)
    df_clean = apply_clean_spec(df_eng, pooled_trans["clean_spec"])
    if pooled_trans["v_pruning"]["dropped_v_cols"]:
        df_clean = df_clean.drop(columns=pooled_trans["v_pruning"]["dropped_v_cols"])

    bank_ids, _ = assign_product_cd_banks(df_raw["ProductCD"])
    bank_train_dfs = [df_clean.loc[tr_mask & (bank_ids == b)] for b in range(NUM_BANKS)]
    fed_enc, fed_num, _ = fit_federated_preprocessing(
        bank_train_dfs,
        skew_threshold=float(cfg["features"]["skew_threshold"]),
        z_clip=float(cfg["features"]["z_clip"]),
    )
    X_num_tv, X_cat_tv = apply_federated_transforms_per_bank(
        df_clean.iloc[:n_tv], bank_ids[:n_tv], fed_enc, fed_num, num_order, cat_order
    )
    y_tv = y_all[:n_tv]
    b_tv = bank_ids[:n_tv]
    vocab_sizes = [fed_enc.vocab_sizes[c] for c in cat_order]
    num_features = len(num_order)

    g_v1 = np.load(proc_dir / "graph_v1.npz")
    cut_nbr, cut_et, cut_mk, cut_dt = _build_global_cut_val_graph(
        g_v1["nbr"], g_v1["etype"], g_v1["mask"], g_v1["log_dt"], bank_ids, n_tv
    )
    x_num_t = torch.from_numpy(np.ascontiguousarray(X_num_tv, dtype=np.float32)).to(device)
    x_cat_t = torch.from_numpy(np.ascontiguousarray(X_cat_tv, dtype=np.int64)).to(device)
    cut_sampler = CausalNeighborSampler(
        torch.from_numpy(np.ascontiguousarray(cut_nbr, dtype=np.int64)).to(device),
        torch.from_numpy(np.ascontiguousarray(cut_et, dtype=np.int64)).to(device),
        torch.from_numpy(np.ascontiguousarray(cut_mk, dtype=bool)).to(device),
        torch.from_numpy(np.ascontiguousarray(cut_dt, dtype=np.float32)).to(device),
        fanouts=FANOUTS,
    )
    va_banks = b_tv[va_idx]
    y_va = y_tv[va_idx]
    va_bank_pos = [np.flatnonzero(va_banks == b) for b in range(NUM_BANKS)]
    va_bank_idx_t = [torch.from_numpy(va_idx[va_bank_pos[b]]).to(device) for b in range(NUM_BANKS)]

    clients = [
        load_bank_client_data(
            bid, X_num_tv, X_cat_tv, y_tv, splits_tv,
            p4_dir / f"graph_bank_{bid}.npz", n_tv, device, FANOUTS,
        )
        for bid in range(NUM_BANKS)
    ]
    global_pw, tot_pos, tot_neg = compute_global_pos_weight(clients)
    tot_n = tot_pos + tot_neg
    prior_shifts = [compute_train_prior_logit_shift(c.n_pos, c.n_train, tot_pos, tot_n) for c in clients]
    print(f"ProductCD train-prior odds shifts per bank: {[round(x, 3) for x in prior_shifts]}", flush=True)

    rows: list[dict[str, Any]] = []

    # 1. Baseline FedProx mu=0.3 + Local FT (full & head-only) + logit mix with LocalOnly
    print("\n=== P2 Step 1/3: FedProx baseline, Local FT, and Logit Mix (reusing P7 ckpts) ===", flush=True)
    ft_specs = [
        ("FT_head_e3_lr5e4", 3, 5e-4, True),
        ("FT_full_e1_lr2e4", 1, 2e-4, False),
        ("FT_full_e2_lr2e4", 2, 2e-4, False),
        ("FT_full_e3_lr3e4", 3, 3e-4, False),
    ]
    for seed in SEEDS:
        base_state = torch.load(p7_ckpt / f"p4_FedProx_mu0.3_cut_s{seed}.pt", map_location="cpu", weights_only=True)
        gm = CausalGAT(num_features, vocab_sizes, D_MODEL, N_LAYERS, N_HEADS, N_ETYPES, DROPOUT).to(device)
        gm.load_state_dict({k: v.to(device) for k, v in base_state.items()})

        g_logits = np.zeros(len(va_idx), dtype=np.float32)
        l_logits = np.zeros(len(va_idx), dtype=np.float32)
        for b in range(NUM_BANKS):
            g_logits[va_bank_pos[b]] = _predict_logits_cut(gm, cut_sampler, x_num_t, x_cat_t, va_bank_idx_t[b], use_amp)
            ls = torch.load(p7_ckpt / f"p4_local_b{b}_s{seed}.pt", map_location="cpu", weights_only=True)
            gm_l = CausalGAT(num_features, vocab_sizes, D_MODEL, N_LAYERS, N_HEADS, N_ETYPES, DROPOUT).to(device)
            gm_l.load_state_dict({k: v.to(device) for k, v in ls.items()})
            l_logits[va_bank_pos[b]] = _predict_logits_cut(gm_l, cut_sampler, x_num_t, x_cat_t, va_bank_idx_t[b], use_amp)

        rows.append(_make_record("FedProx_mu0.3_ref", seed, y_va, g_logits, va_banks))
        for alpha in (0.25, 0.4, 0.5, 0.6):
            mix_raw = (1.0 - alpha) * g_logits + alpha * l_logits
            mix_cal = mix_raw.copy()
            for b in range(NUM_BANKS):
                mix_cal[va_bank_pos[b]] = (1.0 - alpha) * g_logits[va_bank_pos[b]] + alpha * (l_logits[va_bank_pos[b]] + prior_shifts[b])
            rows.append(_make_record(f"LogitMix_a{alpha}", seed, y_va, mix_raw, va_banks))
            if alpha == 0.4:
                rows.append(_make_record("LogitMix_a0.4_priorcal", seed, y_va, mix_cal, va_banks))

        for name, fte, lr_ft, h_only in ft_specs:
            ft_logits = np.zeros(len(va_idx), dtype=np.float32)
            ft_cal = np.zeros(len(va_idx), dtype=np.float32)
            for b in range(NUM_BANKS):
                st_b = _finetune_bank(
                    base_state, clients[b], num_features, vocab_sizes,
                    ft_epochs=fte, lr_ft=lr_ft, head_only=h_only,
                    seed=seed * 100 + b, use_amp=use_amp, device=device,
                )
                mb = CausalGAT(num_features, vocab_sizes, D_MODEL, N_LAYERS, N_HEADS, N_ETYPES, DROPOUT).to(device)
                mb.load_state_dict({k: v.to(device) for k, v in st_b.items()})
                lb = _predict_logits_cut(mb, cut_sampler, x_num_t, x_cat_t, va_bank_idx_t[b], use_amp)
                ft_logits[va_bank_pos[b]] = lb
                ft_cal[va_bank_pos[b]] = lb + prior_shifts[b]
            rows.append(_make_record(f"FedProx+{name}", seed, y_va, ft_logits, va_banks))
            rows.append(_make_record(f"FedProx+{name}_priorcal", seed, y_va, ft_cal, va_banks))

    # 2. FedPer: shared CausalGAT trunk (FedProx mu=0.3) + strictly bank-local head
    print("\n=== P2 Step 2/3: FedPer (shared trunk + bank-local head, FedProx mu=0.3) ===", flush=True)
    for seed in SEEDS:
        _set_seed(seed)
        gm = CausalGAT(num_features, vocab_sizes, D_MODEL, N_LAYERS, N_HEADS, N_ETYPES, DROPOUT).to(device)
        shared_state = {k: v.detach().cpu().clone() for k, v in gm.state_dict().items()}
        local_heads = [
            {k: v.clone() for k, v in shared_state.items() if is_local_head_key(k)}
            for _ in range(NUM_BANKS)
        ]

        best_score = -1.0
        best_r = 0
        best_logits = None
        best_logits_cal = None
        no_imp = 0
        t0 = time.perf_counter()

        for rnd in range(1, MAX_ROUNDS + 1):
            trunk_updates = []
            weights = []
            for b, c in enumerate(clients):
                full_b = merge_shared_and_local_head(shared_state, local_heads[b])
                upd = client_train_local_fedprox(
                    global_state=full_b,
                    client=c,
                    model_factory=lambda: CausalGAT(num_features, vocab_sizes, D_MODEL, N_LAYERS, N_HEADS, N_ETYPES, DROPOUT),
                    local_epochs=1,
                    global_pos_weight=global_pw,
                    mu=0.3,
                    lr=LR,
                    weight_decay=WEIGHT_DECAY,
                    batch_size=BATCH_SIZE,
                    grad_clip=GRAD_CLIP,
                    round_seed=seed * 10000 + rnd * 100 + b,
                    use_amp=use_amp,
                    device=device,
                )
                # Keep bank's head strictly local; share only trunk parameters!
                local_heads[b] = {k: v.clone() for k, v in upd.state_dict.items() if is_local_head_key(k)}
                trunk_updates.append({k: v for k, v in upd.state_dict.items() if not is_local_head_key(k)})
                weights.append(float(c.n_train))

            new_trunk = fedavg_aggregate(trunk_updates, weights)
            for k, v in new_trunk.items():
                shared_state[k] = v

            # Evaluate personalized banks on their own cut val rows.
            p_logits = np.zeros(len(va_idx), dtype=np.float32)
            p_logits_cal = np.zeros(len(va_idx), dtype=np.float32)
            for b in range(NUM_BANKS):
                full_b = merge_shared_and_local_head(shared_state, local_heads[b])
                gm.load_state_dict({k: v.to(device) for k, v in full_b.items()})
                lb = _predict_logits_cut(gm, cut_sampler, x_num_t, x_cat_t, va_bank_idx_t[b], use_amp)
                p_logits[va_bank_pos[b]] = lb
                p_logits_cal[va_bank_pos[b]] = lb + prior_shifts[b]

            pm, wm, _ = _eval_pooled_and_weighted(y_va, p_logits, va_banks)
            # Early stop on pooled val PR-AUC (same protocol as P4).
            if pm["pr_auc"] > best_score + 1e-5:
                best_score = float(pm["pr_auc"])
                best_r = rnd
                best_logits = p_logits
                best_logits_cal = p_logits_cal
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= PATIENCE:
                    break

        assert best_logits is not None and best_logits_cal is not None
        rec = _make_record("FedPer_mu0.3", seed, y_va, best_logits, va_banks)
        rec_c = _make_record("FedPer_mu0.3_priorcal", seed, y_va, best_logits_cal, va_banks)
        rows.append(rec)
        rows.append(rec_c)
        print(
            f"  [FedPer_mu0.3 s={seed}] r={best_r:02d} pooled_PR={rec['pooled_pr_auc']:.4f} "
            f"weighted_PR={rec['weighted_pr_auc']:.4f} C={rec['bank_1_C_pr']:.4f} S={rec['bank_4_S_pr']:.4f} "
            f"time={time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    df = pd.DataFrame(rows)
    sm = (
        df.groupby("method", sort=False)
        .agg(
            pooled_pr_mean=("pooled_pr_auc", "mean"),
            pooled_pr_std=("pooled_pr_auc", "std"),
            weighted_pr_mean=("weighted_pr_auc", "mean"),
            weighted_pr_std=("weighted_pr_auc", "std"),
            pooled_roc_mean=("pooled_roc_auc", "mean"),
            pooled_rec1_mean=("pooled_rec1fpr", "mean"),
            W_pr=("bank_0_W_pr", "mean"),
            C_pr=("bank_1_C_pr", "mean"),
            H_pr=("bank_2_H_pr", "mean"),
            R_pr=("bank_3_R_pr", "mean"),
            S_pr=("bank_4_S_pr", "mean"),
        )
        .reset_index()
    )
    df.to_csv(out_dir / "p2_runs.csv", index=False)
    sm.to_csv(out_dir / "p2_summary.csv", index=False)
    print("\n=== Improve P2 Summary (ProductCD cut graph, val only, 3 seeds) ===")
    print(sm.to_string(index=False))


if __name__ == "__main__":
    run_p2_personalize()
