"""Phase 2 P7 pre-registered final evaluation (single-pass test + 50-window monitor).

Why this module exists:
- Implements the exact pre-registered P7 protocol in two strict phases:
  * `--phase train`: Trains missing checkpoints strictly on `[:max_val_idx + 1]`
    (`train` + `val` only; never reads `test` or `monitor`), saving every
    checkpoint under `artifacts/checkpoints/p7/` (gitignored) with resume-skip
    so a crash only reruns the unfinished configuration. Checks that retrained
    `ProductCD` validation PR-AUC reproduces P4 within noise before proceeding.
  * `--phase eval`: Loads saved P2, P3, and P7 checkpoints, computes F1-optimal
    and 1% FPR thresholds strictly on `val` per checkpoint and seed, runs
    `test` ONCE per model, and runs the 50 chronological `monitor` drift
    windows ONCE for `Centralized CausalGAT` and `FedAvg E=1` ensembles.
- Never modifies `v1`, `graph_v1`, `src/model.py`, or any Phase 1 outputs.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from src.fed_baselines import _train_single_gat
from src.fed_client import (
    client_train_local,
    compute_global_pos_weight,
    load_bank_client_data,
)
from src.fed_dp import (
    DELTA as DP_DELTA,
    FIXED_ROUNDS as DP_FIXED_ROUNDS,
    NUM_BANKS,
    clip_and_noise_state,
    rdp_epsilon_gaussian,
)
from src.fed_noniid import assign_product_cd_banks, client_train_local_fedprox
from src.fed_p4_followup import _build_global_cut_val_graph
from src.fed_server import (
    BATCH_SIZE,
    D_MODEL,
    DROPOUT,
    FANOUTS,
    GRAD_CLIP,
    LR,
    MAX_ROUNDS,
    N_ETYPES,
    N_HEADS,
    N_LAYERS,
    PATIENCE,
    SEEDS,
    WEIGHT_DECAY,
    evaluate_pooled_and_per_bank,
    fedavg_aggregate,
)
from src.fed_stats import apply_federated_transforms_per_bank, fit_federated_preprocessing
from src.features import apply_clean_spec, compute_engineered_features
from src.fltrust import (
    ROOT_SIZE,
    _client_train_step_with_optional_flip,
    _load_bank_client_excluding_root,
    apply_byzantine_attack,
    compute_root_update,
    coord_median_aggregate,
    fltrust_aggregate,
)
from src.io import load_config, resolve_path
from src.metrics import (
    best_f1_threshold,
    evaluate_binary_predictions,
    threshold_at_fpr,
)
from src.model import BaselineMLP, CausalGAT
from src.sampler import CausalNeighborSampler


DP_CLIP_C = 4.5
P7_DP_SIGMAS = (0.0, 0.01, 1.0)
P7_BYZ_SPECS = [
    ("honest", [], "FLTrust"),
    ("sign_flip_scaled", [0, 1], "FedAvg"),
    ("sign_flip_scaled", [0, 1], "FLTrust"),
    ("sign_flip_scaled", [0, 1], "CoordMedian"),
    ("label_flip", [0, 1], "FedAvg"),
    ("label_flip", [0, 1], "FLTrust"),
    ("label_flip", [0, 1], "CoordMedian"),
]
PRODUCT_CD_NAMES = {0: "W", 1: "C", 2: "H", 3: "R", 4: "S"}
P4_VAL_REFS = {
    "FedAvg_E1_cut": 0.447944,
    "FedProx_mu0.3_cut": 0.493498,
    "local_own_mean": [0.242144, 0.790572, 0.707524, 0.804903, 0.619420],
}
P5_VAL_REFS = {
    ("honest", 0, "FLTrust"): 0.5015,
    ("sign_flip_scaled", 2, "FedAvg"): 0.0611,
    ("sign_flip_scaled", 2, "FLTrust"): 0.4987,
    ("sign_flip_scaled", 2, "CoordMedian"): 0.4337,
    ("label_flip", 2, "FedAvg"): 0.3603,
    ("label_flip", 2, "FLTrust"): 0.5012,
    ("label_flip", 2, "CoordMedian"): 0.3395,
}
P6_VAL_REFS = {
    0.0: 0.520663,
    0.01: 0.508170,
    1.0: 0.051083,
}


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_gat(num_features: int, vocab_sizes: list[int]) -> CausalGAT:
    return CausalGAT(
        num_features=num_features,
        vocab_sizes=vocab_sizes,
        d_model=D_MODEL,
        n_layers=N_LAYERS,
        n_heads=N_HEADS,
        n_etypes=N_ETYPES,
        dropout=DROPOUT,
    )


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
    device_type = x_num.device.type
    parts = []
    for start in range(0, len(node_indices), batch_size):
        b_nodes = node_indices[start : start + batch_size]
        in_nodes, blocks = sampler.sample_blocks(b_nodes)
        with torch.amp.autocast(device_type, enabled=use_amp and device_type == "cuda"):
            logits = model(x_num[in_nodes], x_cat[in_nodes], blocks)
        parts.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(parts)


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
    device_type = x_num.device.type
    parts = []
    for start in range(0, len(node_indices), batch_size):
        b_nodes = node_indices[start : start + batch_size]
        with torch.amp.autocast(device_type, enabled=use_amp and device_type == "cuda"):
            logits = model(x_num[b_nodes], x_cat[b_nodes])
        parts.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(parts)


def _eval_with_val_thrs(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thr_f1: float,
    thr_1fpr: float,
) -> dict[str, float]:
    base = evaluate_binary_predictions(y_true, y_prob)
    pred_f1 = (y_prob >= thr_f1).astype(np.int8)
    pred_1fpr = (y_prob >= thr_1fpr).astype(np.int8)
    neg_mask = y_true == 0
    pos_mask = y_true == 1
    return {
        **base,
        "f1_at_val_thr": float(f1_score(y_true, pred_f1, zero_division=0)),
        "bal_acc_at_val_thr": float(balanced_accuracy_score(y_true, pred_f1)),
        "acc_at_val_thr": float(accuracy_score(y_true, pred_f1)),
        "fpr_at_val_1fpr_thr": float(pred_1fpr[neg_mask].mean()) if neg_mask.any() else 0.0,
        "tpr_at_val_1fpr_thr": float(pred_1fpr[pos_mask].mean()) if pos_mask.any() else 0.0,
    }


def _bank_weighted_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    bank_ids: np.ndarray,
) -> tuple[dict[str, float], dict[int, float]]:
    total_n = float(len(y_true))
    w_pr, w_roc, w_rec = 0.0, 0.0, 0.0
    per_bank_pr: dict[int, float] = {}
    for bid in sorted(np.unique(bank_ids).tolist()):
        sel = bank_ids == bid
        bm = evaluate_binary_predictions(y_true[sel], y_prob[sel])
        per_bank_pr[int(bid)] = float(bm["pr_auc"])
        wt = float(sel.sum()) / total_n
        w_pr += wt * float(bm["pr_auc"])
        w_roc += wt * float(bm["roc_auc"])
        w_rec += wt * float(bm["recall_at_1pct_fpr"])
    return (
        {"pr_auc": float(w_pr), "roc_auc": float(w_roc), "recall_at_1pct_fpr": float(w_rec)},
        per_bank_pr,
    )


def _prepare_product_cd_features(cfg: dict[str, Any], max_rows: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Compute federated ProductCD features fitted strictly on train rows."""
    interim_dir = resolve_path(cfg["paths"]["interim_dir"])
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    art_dir = resolve_path(cfg["paths"]["artifacts_dir"])

    pooled_feat = json.loads((art_dir / "features.json").read_text(encoding="utf-8"))
    pooled_trans = json.loads((art_dir / "transforms.json").read_text(encoding="utf-8"))
    num_order = list(pooled_feat["num_features"])
    cat_order = list(pooled_feat["cat_features"])

    meta = pd.read_parquet(proc_dir / "meta.parquet")
    splits = meta["split"].to_numpy(dtype=str)
    tr_mask = splits == "train"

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
    df_slice = df_clean if max_rows is None else df_clean.iloc[:max_rows]
    b_slice = bank_ids if max_rows is None else bank_ids[:max_rows]
    X_num, X_cat = apply_federated_transforms_per_bank(
        df_slice, b_slice, fed_enc, fed_num, num_order, cat_order
    )
    vocab_sizes = [fed_enc.vocab_sizes[c] for c in cat_order]
    return X_num, X_cat, b_slice, vocab_sizes


def run_train_phase() -> None:
    """Train missing P4/P5/P6 checkpoints strictly on train+val (no test/monitor access)."""
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    fed_proc_dir = proc_dir / "v1_fed"
    fed_art_dir = resolve_path(cfg["paths"]["artifacts_dir"]) / "v1_fed"
    ckpt_dir = resolve_path(cfg["paths"]["artifacts_dir"]) / "checkpoints" / "p7"
    fed_rep_dir = resolve_path(cfg["paths"]["reports_dir"]) / "fed"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    fed_rep_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    meta = pd.read_parquet(proc_dir / "meta.parquet")
    splits = meta["split"].to_numpy(dtype=str)
    tr_idx_all = np.flatnonzero(splits == "train")
    va_idx_all = np.flatnonzero(splits == "val")
    n_tv = int(va_idx_all.max()) + 1
    assert np.all(splits[:n_tv] != "test") and np.all(splits[:n_tv] != "monitor")
    splits_tv = splits[:n_tv]

    y_all = np.load(proc_dir / "y.npy")
    y_tv = y_all[:n_tv]
    g_v1 = np.load(proc_dir / "graph_v1.npz")

    repro_log: dict[str, Any] = {"product_cd": {}, "byzantine": {}, "dp_fedavg": {}}

    # --- 1. ProductCD (cut graph): FedAvg E=1, FedProx mu=0.3, local-only ---
    print("=== P7 Train Phase 1/3: ProductCD (cut graph, train+val only) ===", flush=True)
    X_num_p4, X_cat_p4, b_p4_tv, vocab_p4 = _prepare_product_cd_features(cfg, max_rows=n_tv)
    p4_dir = fed_proc_dir / "p4_feature_ProductCD"
    cut_nbr, cut_et, cut_mk, cut_dt = _build_global_cut_val_graph(
        g_v1["nbr"], g_v1["etype"], g_v1["mask"], g_v1["log_dt"], b_p4_tv, n_tv
    )
    p4_x_num_t = torch.from_numpy(np.ascontiguousarray(X_num_p4, dtype=np.float32)).to(device)
    p4_x_cat_t = torch.from_numpy(np.ascontiguousarray(X_cat_p4, dtype=np.int64)).to(device)
    p4_cut_sampler = CausalNeighborSampler(
        torch.from_numpy(np.ascontiguousarray(cut_nbr, dtype=np.int64)).to(device),
        torch.from_numpy(np.ascontiguousarray(cut_et, dtype=np.int64)).to(device),
        torch.from_numpy(np.ascontiguousarray(cut_mk, dtype=bool)).to(device),
        torch.from_numpy(np.ascontiguousarray(cut_dt, dtype=np.float32)).to(device),
        fanouts=FANOUTS,
    )
    va_idx_t = torch.from_numpy(va_idx_all).to(device)
    y_va_np = y_tv[va_idx_all]
    p4_va_banks = b_p4_tv[va_idx_all]
    p4_clients = [
        load_bank_client_data(
            bid, X_num_p4, X_cat_p4, y_tv, splits_tv,
            p4_dir / f"graph_bank_{bid}.npz", n_tv, device, FANOUTS,
        )
        for bid in range(NUM_BANKS)
    ]
    p4_pw, _, _ = compute_global_pos_weight(p4_clients)

    for label, mu in [("FedAvg_E1_cut", 0.0), ("FedProx_mu0.3_cut", 0.3)]:
        meta_path = ckpt_dir / f"p4_{label}_meta.json"
        if meta_path.exists() and all((ckpt_dir / f"p4_{label}_s{s}.pt").exists() for s in SEEDS):
            info = json.loads(meta_path.read_text(encoding="utf-8"))
            repro_log["product_cd"][label] = info
            print(f"  [SKIP] {label} already trained (val_PR_mean={info['val_pr_mean']:.4f})", flush=True)
            continue
        val_prs = []
        best_rounds = []
        for seed in SEEDS:
            _set_seed(seed)
            gm = _make_gat(int(X_num_p4.shape[1]), vocab_p4).to(device)
            g_state = {k: v.detach().cpu().clone() for k, v in gm.state_dict().items()}
            best_pr = -1.0
            best_r = 0
            best_st = None
            no_imp = 0
            t0 = time.perf_counter()
            for rnd in range(1, MAX_ROUNDS + 1):
                updates = []
                for c in p4_clients:
                    rs = seed * 10000 + rnd * 100 + c.bank_id
                    upd = client_train_local_fedprox(
                        global_state=g_state,
                        client=c,
                        model_factory=lambda: _make_gat(int(X_num_p4.shape[1]), vocab_p4),
                        local_epochs=1,
                        global_pos_weight=p4_pw,
                        mu=mu,
                        lr=LR,
                        weight_decay=WEIGHT_DECAY,
                        batch_size=BATCH_SIZE,
                        grad_clip=GRAD_CLIP,
                        round_seed=rs,
                        use_amp=use_amp,
                        device=device,
                    )
                    updates.append(upd)
                g_state = fedavg_aggregate([u.state_dict for u in updates], [float(u.n_samples) for u in updates])
                gm.load_state_dict({k: v.to(device) for k, v in g_state.items()})
                pm, _ = evaluate_pooled_and_per_bank(
                    gm, p4_cut_sampler, p4_x_num_t, p4_x_cat_t,
                    va_idx_t, y_va_np, p4_va_banks, batch_size=2048, use_amp=use_amp,
                )
                if pm["pr_auc"] > best_pr + 1e-5:
                    best_pr = float(pm["pr_auc"])
                    best_r = rnd
                    best_st = {k: v.clone() for k, v in g_state.items()}
                    no_imp = 0
                else:
                    no_imp += 1
                    if no_imp >= PATIENCE:
                        break
            assert best_st is not None
            torch.save(best_st, ckpt_dir / f"p4_{label}_s{seed}.pt")
            val_prs.append(best_pr)
            best_rounds.append(best_r)
            print(
                f"  [P4 {label} s={seed}] best_r={best_r} val_PR={best_pr:.4f} time={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
        mean_v = float(np.mean(val_prs))
        ref_v = P4_VAL_REFS[label]
        diff = mean_v - ref_v
        info = {"val_prs": val_prs, "best_rounds": best_rounds, "val_pr_mean": mean_v, "p4_ref": ref_v, "diff": diff}
        meta_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
        repro_log["product_cd"][label] = info
        print(f"  REPRO CHECK {label}: got={mean_v:.4f} vs P4={ref_v:.4f} (diff={diff:+.4f})", flush=True)
        assert abs(diff) <= 0.04, f"ProductCD {label} failed val reproduction check: diff={diff:+.4f}"

    # ProductCD local-only (5 banks x 3 seeds)
    p4_loc_meta = ckpt_dir / "p4_local_only_meta.json"
    if p4_loc_meta.exists() and all(
        (ckpt_dir / f"p4_local_b{b}_s{s}.pt").exists() for b in range(NUM_BANKS) for s in SEEDS
    ):
        info = json.loads(p4_loc_meta.read_text(encoding="utf-8"))
        repro_log["product_cd"]["local_only"] = info
        print(f"  [SKIP] ProductCD local-only already trained", flush=True)
    else:
        cut_eval = {
            "x_num": p4_x_num_t, "x_cat": p4_x_cat_t, "va_idx_t": va_idx_t,
            "y_va_np": y_va_np, "va_bank_ids": p4_va_banks, "sampler": p4_cut_sampler,
        }
        loc_info: dict[str, Any] = {}
        for bid in range(NUM_BANKS):
            bg = np.load(p4_dir / f"graph_bank_{bid}.npz")
            gids = bg["global_node_ids"]
            gids_tv = gids[gids < n_tv]
            n_b_tv = len(gids_tv)
            b_splits = splits_tv[gids_tv]
            b_tr_local = np.flatnonzero(b_splits == "train")
            b_va_local = np.flatnonzero(b_splits == "val")
            bx_num = torch.from_numpy(np.ascontiguousarray(X_num_p4[gids_tv], dtype=np.float32)).to(device)
            bx_cat = torch.from_numpy(np.ascontiguousarray(X_cat_p4[gids_tv], dtype=np.int64)).to(device)
            by_tv = y_tv[gids_tv]
            bnbr = torch.from_numpy(np.ascontiguousarray(bg["nbr"][:n_b_tv], dtype=np.int64)).to(device)
            bet = torch.from_numpy(np.ascontiguousarray(bg["etype"][:n_b_tv], dtype=np.int64)).to(device)
            bmk = torch.from_numpy(np.ascontiguousarray(bg["mask"][:n_b_tv], dtype=bool)).to(device)
            bdt = torch.from_numpy(np.ascontiguousarray(bg["log_dt"][:n_b_tv], dtype=np.float32)).to(device)

            own_prs = []
            for seed in SEEDS:
                res = _train_single_gat(
                    bx_num, bx_cat, by_tv, bnbr, bet, bmk, bdt,
                    torch.from_numpy(b_tr_local).to(device),
                    torch.from_numpy(b_va_local).to(device),
                    by_tv[b_va_local], vocab_p4, seed,
                    eval_pooled_data=cut_eval,
                    save_ckpt_path=ckpt_dir / f"p4_local_b{bid}_s{seed}.pt",
                    tag=f"P7-P4-LOC-B{bid}",
                )
                own_prs.append(float(res["own_metrics"]["pr_auc"]))
            mean_own = float(np.mean(own_prs))
            ref_own = P4_VAL_REFS["local_own_mean"][bid]
            loc_info[f"bank_{bid}"] = {"own_val_prs": own_prs, "own_val_mean": mean_own, "p4_ref": ref_own, "diff": mean_own - ref_own}
            print(f"  REPRO CHECK P4 local bank_{bid} ({PRODUCT_CD_NAMES[bid]}): got={mean_own:.4f} vs P4={ref_own:.4f} (diff={mean_own-ref_own:+.4f})", flush=True)
        p4_loc_meta.write_text(json.dumps(loc_info, indent=2), encoding="utf-8")
        repro_log["product_cd"]["local_only"] = loc_info

    # Free P4 GPU tensors before P5/P6.
    del p4_x_num_t, p4_x_cat_t, p4_cut_sampler, p4_clients
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --- 2. Load mild v1-fed tensors for P5 & P6 ---
    feat_info = json.loads((fed_art_dir / "features.json").read_text(encoding="utf-8"))
    vocab_info = json.loads((fed_art_dir / "vocab.json").read_text(encoding="utf-8"))
    vocab_sizes = [vocab_info["vocab_sizes"][c] for c in feat_info["cat_features"]]
    X_num_tv = np.load(fed_proc_dir / "X_num.npy")[:n_tv]
    X_cat_tv = np.load(fed_proc_dir / "X_cat.npy")[:n_tv]
    bank_ids_tv = meta["bank_id"].to_numpy(dtype=np.int8)[:n_tv]
    mild_va_banks = bank_ids_tv[va_idx_all]

    x_num_t = torch.from_numpy(np.ascontiguousarray(X_num_tv, dtype=np.float32)).to(device)
    x_cat_t = torch.from_numpy(np.ascontiguousarray(X_cat_tv, dtype=np.int64)).to(device)
    pooled_sampler = CausalNeighborSampler(
        torch.from_numpy(np.ascontiguousarray(g_v1["nbr"][:n_tv], dtype=np.int64)).to(device),
        torch.from_numpy(np.ascontiguousarray(g_v1["etype"][:n_tv], dtype=np.int64)).to(device),
        torch.from_numpy(np.ascontiguousarray(g_v1["mask"][:n_tv], dtype=bool)).to(device),
        torch.from_numpy(np.ascontiguousarray(g_v1["log_dt"][:n_tv], dtype=np.float32)).to(device),
        fanouts=FANOUTS,
    )

    # --- 2a. Byzantine (exact P5 protocol, best round on clean pooled val) ---
    print("\n=== P7 Train Phase 2/3: Byzantine (mild bank_id, root=2000, P5 protocol) ===", flush=True)
    root_idx = tr_idx_all[:ROOT_SIZE]
    root_set = set(int(i) for i in root_idx.tolist())
    root_idx_t = torch.from_numpy(root_idx).to(device)
    root_y_t = torch.from_numpy(np.ascontiguousarray(y_tv[root_idx], dtype=np.float32)).to(device)
    fl_clients = [
        _load_bank_client_excluding_root(
            bid, X_num_tv, X_cat_tv, y_tv, splits_tv,
            fed_proc_dir / f"graph_bank_{bid}.npz", n_tv, root_set, device,
        )
        for bid in range(NUM_BANKS)
    ]
    fl_pw, _, _ = compute_global_pos_weight(fl_clients)

    for attack_name, mal_banks, agg_name in P7_BYZ_SPECS:
        n_mal = len(mal_banks)
        mal_set = set(mal_banks)
        key = f"{attack_name}_k{n_mal}_{agg_name}"
        meta_path = ckpt_dir / f"p5_{key}_meta.json"
        if meta_path.exists() and all((ckpt_dir / f"p5_{key}_s{s}.pt").exists() for s in SEEDS):
            info = json.loads(meta_path.read_text(encoding="utf-8"))
            repro_log["byzantine"][key] = info
            print(f"  [SKIP] {key} already trained (val_PR_mean={info['val_pr_mean']:.4f})", flush=True)
            continue
        print(f"\n--- P5 {key} ---", flush=True)
        val_prs = []
        best_rounds = []
        for seed in SEEDS:
            _set_seed(seed)
            gm = _make_gat(int(X_num_tv.shape[1]), vocab_sizes).to(device)
            g_state = {k: v.detach().cpu().clone() for k, v in gm.state_dict().items()}
            best_pr = -1.0
            best_r = 0
            best_st = None
            no_imp = 0
            t0 = time.perf_counter()
            for rnd in range(1, MAX_ROUNDS + 1):
                c_states = []
                c_weights = []
                for c in fl_clients:
                    is_mal = c.bank_id in mal_set
                    rs = seed * 10000 + rnd * 100 + c.bank_id
                    upd = _client_train_step_with_optional_flip(
                        global_state=g_state,
                        client=c,
                        model_factory=lambda: _make_gat(int(X_num_tv.shape[1]), vocab_sizes),
                        global_pos_weight=fl_pw,
                        flip_labels=(is_mal and attack_name == "label_flip"),
                        round_seed=rs,
                        device=device,
                    )
                    st = upd.state_dict
                    if is_mal and attack_name in ("sign_flip_scaled", "random_noise"):
                        st = apply_byzantine_attack(g_state, st, attack_name, rs + 777)
                    c_states.append(st)
                    c_weights.append(float(c.n_train))
                if agg_name == "FedAvg":
                    g_state = fedavg_aggregate(c_states, c_weights)
                elif agg_name == "CoordMedian":
                    g_state = coord_median_aggregate(g_state, c_states)
                else:
                    root_state = compute_root_update(
                        global_state=g_state,
                        model_factory=lambda: _make_gat(int(X_num_tv.shape[1]), vocab_sizes),
                        root_x_num=x_num_t,
                        root_x_cat=x_cat_t,
                        root_y_t=root_y_t,
                        root_idx_t=root_idx_t,
                        root_sampler=pooled_sampler,
                        global_pos_weight=fl_pw,
                        use_amp=use_amp,
                        device=device,
                    )
                    g_state, _ = fltrust_aggregate(g_state, c_states, root_state)
                gm.load_state_dict({k: v.to(device) for k, v in g_state.items()})
                pm, _ = evaluate_pooled_and_per_bank(
                    gm, pooled_sampler, x_num_t, x_cat_t,
                    va_idx_t, y_va_np, mild_va_banks, batch_size=2048, use_amp=use_amp,
                )
                if pm["pr_auc"] > best_pr + 1e-5:
                    best_pr = float(pm["pr_auc"])
                    best_r = rnd
                    best_st = {k: v.clone() for k, v in g_state.items()}
                    no_imp = 0
                else:
                    no_imp += 1
                    if no_imp >= PATIENCE:
                        break
            assert best_st is not None
            torch.save(best_st, ckpt_dir / f"p5_{key}_s{seed}.pt")
            val_prs.append(best_pr)
            best_rounds.append(best_r)
            print(
                f"  [P5 {key} s={seed}] best_r={best_r} val_PR={best_pr:.4f} time={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
        mean_v = float(np.mean(val_prs))
        ref_v = P5_VAL_REFS[(attack_name, n_mal, agg_name)]
        info = {"val_prs": val_prs, "best_rounds": best_rounds, "val_pr_mean": mean_v, "p5_ref": ref_v, "diff": mean_v - ref_v}
        meta_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
        repro_log["byzantine"][key] = info
        print(f"  REPRO CHECK P5 {key}: got={mean_v:.4f} vs P5={ref_v:.4f} (diff={mean_v-ref_v:+.4f})", flush=True)

    del fl_clients
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --- 2b. Client-level DP-FedAvg (fixed T=30, C=4.5, delta=1e-5, fp32, NO early stop) ---
    print("\n=== P7 Train Phase 3/3: Client-level DP-FedAvg (C=4.5, T=30, fp32, no ES) ===", flush=True)
    mild_clients = [
        load_bank_client_data(
            bid, X_num_tv, X_cat_tv, y_tv, splits_tv,
            fed_proc_dir / f"graph_bank_{bid}.npz", n_tv, device, FANOUTS,
        )
        for bid in range(NUM_BANKS)
    ]
    mild_pw, _, _ = compute_global_pos_weight(mild_clients)

    for sigma in P7_DP_SIGMAS:
        s_tag = str(sigma).replace(".", "p")
        meta_path = ckpt_dir / f"p6_dp_s{s_tag}_meta.json"
        if meta_path.exists() and all((ckpt_dir / f"p6_dp_s{s_tag}_seed{s}.pt").exists() for s in SEEDS):
            info = json.loads(meta_path.read_text(encoding="utf-8"))
            repro_log["dp_fedavg"][str(sigma)] = info
            print(f"  [SKIP] DP sigma={sigma} already trained (val_PR_mean={info['val_pr_mean']:.4f})", flush=True)
            continue
        eps_local, _ = rdp_epsilon_gaussian(sigma, DP_FIXED_ROUNDS, DP_DELTA)
        eps_central, _ = rdp_epsilon_gaussian(sigma * math.sqrt(NUM_BANKS), DP_FIXED_ROUNDS, DP_DELTA)
        print(f"\n--- DP-FedAvg sigma={sigma} (eps_central={eps_central:.3f}, eps_local={eps_local:.3f}) ---", flush=True)
        val_prs = []
        for seed in SEEDS:
            _set_seed(seed)
            gm = _make_gat(int(X_num_tv.shape[1]), vocab_sizes).to(device)
            g_state = {k: v.detach().cpu().clone() for k, v in gm.state_dict().items()}
            t0 = time.perf_counter()
            for rnd in range(1, DP_FIXED_ROUNDS + 1):
                noisy_states = []
                for c in mild_clients:
                    rs = seed * 10000 + rnd * 100 + c.bank_id
                    upd = client_train_local(
                        global_state=g_state,
                        client=c,
                        model_factory=lambda: _make_gat(int(X_num_tv.shape[1]), vocab_sizes),
                        local_epochs=1,
                        global_pos_weight=mild_pw,
                        lr=LR,
                        weight_decay=WEIGHT_DECAY,
                        batch_size=BATCH_SIZE,
                        grad_clip=GRAD_CLIP,
                        round_seed=rs,
                        use_amp=False,
                        device=device,
                    )
                    n_st, _, _ = clip_and_noise_state(
                        g_state, upd.state_dict, clip_norm=DP_CLIP_C, sigma=sigma, seed=rs + 9001
                    )
                    noisy_states.append(n_st)
                g_state = fedavg_aggregate(noisy_states, [1.0] * NUM_BANKS)
            torch.save(g_state, ckpt_dir / f"p6_dp_s{s_tag}_seed{seed}.pt")
            gm.load_state_dict({k: v.to(device) for k, v in g_state.items()})
            pm, _ = evaluate_pooled_and_per_bank(
                gm, pooled_sampler, x_num_t, x_cat_t,
                va_idx_t, y_va_np, mild_va_banks, batch_size=2048, use_amp=False,
            )
            val_prs.append(float(pm["pr_auc"]))
            print(
                f"  [DP σ={sigma} s={seed}] final_r=30 val_PR={pm['pr_auc']:.4f} time={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
        mean_v = float(np.mean(val_prs))
        ref_v = P6_VAL_REFS[sigma]
        info = {
            "sigma": sigma, "eps_central": eps_central, "eps_local": eps_local,
            "val_prs": val_prs, "val_pr_mean": mean_v, "p6_ref": ref_v, "diff": mean_v - ref_v,
        }
        meta_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
        repro_log["dp_fedavg"][str(sigma)] = info
        print(f"  REPRO CHECK DP σ={sigma}: got={mean_v:.4f} vs P6={ref_v:.4f} (diff={mean_v-ref_v:+.4f})", flush=True)

    (fed_rep_dir / "p7_train_repro_checks.json").write_text(json.dumps(repro_log, indent=2), encoding="utf-8")
    print("\n=== P7 Train Phase Complete (all val repro checks saved, test/monitor untouched) ===")


def run_eval_phase() -> None:
    """Single-pass test evaluation for all pre-registered models + 50-window monitor (Centralized GAT & FedAvg E=1)."""
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    fed_proc_dir = proc_dir / "v1_fed"
    fed_art_dir = resolve_path(cfg["paths"]["artifacts_dir"]) / "v1_fed"
    art_dir = resolve_path(cfg["paths"]["artifacts_dir"])
    ckpt_root = art_dir / "checkpoints"
    p2_dir = ckpt_root / "p2"
    p3_dir = ckpt_root / "p3"
    p7_dir = ckpt_root / "p7"
    fed_rep_dir = resolve_path(cfg["paths"]["reports_dir"]) / "fed"
    fed_rep_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    meta = pd.read_parquet(proc_dir / "meta.parquet")
    splits = meta["split"].to_numpy(dtype=str)
    va_idx = np.flatnonzero(splits == "val")
    te_idx = np.flatnonzero(splits == "test")
    mon_win_mask = (meta["window_id"].to_numpy() >= 0)
    mon_idx = np.flatnonzero(mon_win_mask)
    y = np.load(fed_proc_dir / "y.npy")
    y_va = y[va_idx]
    y_te = y[te_idx]
    y_mon = y[mon_idx]
    bank_ids = meta["bank_id"].to_numpy(dtype=np.int8)
    te_banks_mild = bank_ids[te_idx]

    feat_info = json.loads((fed_art_dir / "features.json").read_text(encoding="utf-8"))
    vocab_info = json.loads((fed_art_dir / "vocab.json").read_text(encoding="utf-8"))
    vocab_sizes = [vocab_info["vocab_sizes"][c] for c in feat_info["cat_features"]]

    X_num = np.load(fed_proc_dir / "X_num.npy")
    X_cat = np.load(fed_proc_dir / "X_cat.npy")
    g_v1 = np.load(proc_dir / "graph_v1.npz")
    n_all = len(y)

    x_num_t = torch.from_numpy(np.ascontiguousarray(X_num, dtype=np.float32)).to(device)
    x_cat_t = torch.from_numpy(np.ascontiguousarray(X_cat, dtype=np.int64)).to(device)
    pooled_sampler = CausalNeighborSampler(
        torch.from_numpy(np.ascontiguousarray(g_v1["nbr"], dtype=np.int64)).to(device),
        torch.from_numpy(np.ascontiguousarray(g_v1["etype"], dtype=np.int64)).to(device),
        torch.from_numpy(np.ascontiguousarray(g_v1["mask"], dtype=bool)).to(device),
        torch.from_numpy(np.ascontiguousarray(g_v1["log_dt"], dtype=np.float32)).to(device),
        fanouts=FANOUTS,
    )
    va_idx_t = torch.from_numpy(va_idx).to(device)
    te_idx_t = torch.from_numpy(te_idx).to(device)
    mon_idx_t = torch.from_numpy(mon_idx).to(device)

    all_runs: list[dict[str, Any]] = []
    local_mild_rows: list[dict[str, Any]] = []
    mon_val_preds: dict[str, list[np.ndarray]] = {"Centralized_CausalGAT": [], "FedAvg_E1_mild": []}
    mon_eval_preds: dict[str, list[np.ndarray]] = {"Centralized_CausalGAT": [], "FedAvg_E1_mild": []}

    def _score_gat_ckpt(
        group: str,
        method: str,
        ckpt_path: Path,
        seed: int,
        amp: bool = use_amp,
        extra: dict[str, Any] | None = None,
        record_monitor: bool = False,
    ) -> dict[str, Any]:
        model = _make_gat(int(X_num.shape[1]), vocab_sizes).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        p_va = _predict_gat(model, pooled_sampler, x_num_t, x_cat_t, va_idx_t, use_amp=amp)
        m_va = evaluate_binary_predictions(y_va, p_va)
        thr_f1 = best_f1_threshold(y_va, p_va)
        thr_1fpr = threshold_at_fpr(y_va, p_va, 0.01)

        p_te = _predict_gat(model, pooled_sampler, x_num_t, x_cat_t, te_idx_t, use_amp=amp)
        m_te = _eval_with_val_thrs(y_te, p_te, thr_f1, thr_1fpr)
        if record_monitor:
            p_mon = _predict_gat(model, pooled_sampler, x_num_t, x_cat_t, mon_idx_t, use_amp=amp)
            mon_val_preds[method].append(p_va)
            mon_eval_preds[method].append(p_mon)

        row = {
            "group": group, "method": method, "seed": seed,
            "val_pr_auc": m_va["pr_auc"], "val_roc_auc": m_va["roc_auc"], "val_rec1fpr": m_va["recall_at_1pct_fpr"],
            "val_thr_f1": thr_f1, "val_thr_1fpr": thr_1fpr,
            "test_pr_auc": m_te["pr_auc"], "test_roc_auc": m_te["roc_auc"], "test_rec1fpr": m_te["recall_at_1pct_fpr"],
            "test_f1_at_val_thr": m_te["f1_at_val_thr"],
            "test_bal_acc_at_val_thr": m_te["bal_acc_at_val_thr"],
            "test_acc_at_val_thr": m_te["acc_at_val_thr"],
            "test_fpr_at_val_1fpr_thr": m_te["fpr_at_val_1fpr_thr"],
            "test_tpr_at_val_1fpr_thr": m_te["tpr_at_val_1fpr_thr"],
        }
        if extra:
            row.update(extra)
        all_runs.append(row)
        print(
            f"  [{method} s={seed}] val_PR={m_va['pr_auc']:.4f} | test_PR={m_te['pr_auc']:.4f} "
            f"ROC={m_te['roc_auc']:.4f} Rec@1%={m_te['recall_at_1pct_fpr']:.4f} F1={m_te['f1_at_val_thr']:.4f}",
            flush=True,
        )
        return row

    # 1. Centralized CausalGAT & BaselineMLP (P2 checkpoints)
    print("=== P7 Eval 1: Centralized CausalGAT & BaselineMLP (P2) ===", flush=True)
    for seed in SEEDS:
        _score_gat_ckpt("P2_Centralized", "Centralized_CausalGAT", p2_dir / f"centralized_gat_s{seed}.pt", seed, record_monitor=True)

        mlp = BaselineMLP(int(X_num.shape[1]), vocab_sizes, d_model=D_MODEL, n_blocks=N_LAYERS, dropout=DROPOUT).to(device)
        mlp.load_state_dict(torch.load(p2_dir / f"centralized_mlp_s{seed}.pt", map_location=device, weights_only=True))
        p_va = _predict_mlp(mlp, x_num_t, x_cat_t, va_idx_t, use_amp=use_amp)
        m_va = evaluate_binary_predictions(y_va, p_va)
        thr_f1 = best_f1_threshold(y_va, p_va)
        thr_1fpr = threshold_at_fpr(y_va, p_va, 0.01)
        p_te = _predict_mlp(mlp, x_num_t, x_cat_t, te_idx_t, use_amp=use_amp)
        m_te = _eval_with_val_thrs(y_te, p_te, thr_f1, thr_1fpr)
        all_runs.append({
            "group": "P2_Centralized", "method": "Centralized_BaselineMLP", "seed": seed,
            "val_pr_auc": m_va["pr_auc"], "val_roc_auc": m_va["roc_auc"], "val_rec1fpr": m_va["recall_at_1pct_fpr"],
            "val_thr_f1": thr_f1, "val_thr_1fpr": thr_1fpr,
            "test_pr_auc": m_te["pr_auc"], "test_roc_auc": m_te["roc_auc"], "test_rec1fpr": m_te["recall_at_1pct_fpr"],
            "test_f1_at_val_thr": m_te["f1_at_val_thr"],
            "test_bal_acc_at_val_thr": m_te["bal_acc_at_val_thr"],
            "test_acc_at_val_thr": m_te["acc_at_val_thr"],
            "test_fpr_at_val_1fpr_thr": m_te["fpr_at_val_1fpr_thr"],
            "test_tpr_at_val_1fpr_thr": m_te["tpr_at_val_1fpr_thr"],
        })
        print(
            f"  [Centralized_BaselineMLP s={seed}] val_PR={m_va['pr_auc']:.4f} | test_PR={m_te['pr_auc']:.4f} "
            f"ROC={m_te['roc_auc']:.4f} Rec@1%={m_te['recall_at_1pct_fpr']:.4f} F1={m_te['f1_at_val_thr']:.4f}",
            flush=True,
        )

    # 2. Local-only CausalGAT mild bank_id (P2 checkpoints: pooled + own-bank test)
    print("\n=== P7 Eval 2: Local-only CausalGAT (mild bank_id, P2) ===", flush=True)
    for bid in range(NUM_BANKS):
        bg = np.load(fed_proc_dir / f"graph_bank_{bid}.npz")
        gids = bg["global_node_ids"]
        b_splits = splits[gids]
        b_va_local = np.flatnonzero(b_splits == "val")
        b_te_local = np.flatnonzero(b_splits == "test")
        bx_num = torch.from_numpy(np.ascontiguousarray(X_num[gids], dtype=np.float32)).to(device)
        bx_cat = torch.from_numpy(np.ascontiguousarray(X_cat[gids], dtype=np.int64)).to(device)
        by_b = y[gids]
        b_sampler = CausalNeighborSampler(
            torch.from_numpy(np.ascontiguousarray(bg["nbr"], dtype=np.int64)).to(device),
            torch.from_numpy(np.ascontiguousarray(bg["etype"], dtype=np.int64)).to(device),
            torch.from_numpy(np.ascontiguousarray(bg["mask"], dtype=bool)).to(device),
            torch.from_numpy(np.ascontiguousarray(bg["log_dt"], dtype=np.float32)).to(device),
            fanouts=FANOUTS,
        )
        b_va_t = torch.from_numpy(b_va_local).to(device)
        b_te_t = torch.from_numpy(b_te_local).to(device)
        by_va = by_b[b_va_local]
        by_te = by_b[b_te_local]

        for seed in SEEDS:
            ckpt = p2_dir / f"local_bank{bid}_gat_s{seed}.pt"
            model = _make_gat(int(X_num.shape[1]), vocab_sizes).to(device)
            model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))

            # Own-bank eval (thresholds on bank's own val rows)
            po_va = _predict_gat(model, b_sampler, bx_num, bx_cat, b_va_t, use_amp=use_amp)
            mo_va = evaluate_binary_predictions(by_va, po_va)
            ot_f1 = best_f1_threshold(by_va, po_va)
            ot_1fpr = threshold_at_fpr(by_va, po_va, 0.01)
            po_te = _predict_gat(model, b_sampler, bx_num, bx_cat, b_te_t, use_amp=use_amp)
            mo_te = _eval_with_val_thrs(by_te, po_te, ot_f1, ot_1fpr)

            # Pooled eval (thresholds on pooled val)
            pp_va = _predict_gat(model, pooled_sampler, x_num_t, x_cat_t, va_idx_t, use_amp=use_amp)
            mp_va = evaluate_binary_predictions(y_va, pp_va)
            pt_f1 = best_f1_threshold(y_va, pp_va)
            pt_1fpr = threshold_at_fpr(y_va, pp_va, 0.01)
            pp_te = _predict_gat(model, pooled_sampler, x_num_t, x_cat_t, te_idx_t, use_amp=use_amp)
            mp_te = _eval_with_val_thrs(y_te, pp_te, pt_f1, pt_1fpr)

            local_mild_rows.append({
                "bank_id": bid, "seed": seed,
                "own_val_rows": int(len(by_va)), "own_test_rows": int(len(by_te)),
                "own_test_base_rate": float(by_te.mean()),
                "own_val_pr_auc": mo_va["pr_auc"],
                "own_test_pr_auc": mo_te["pr_auc"],
                "own_test_roc_auc": mo_te["roc_auc"],
                "own_test_rec1fpr": mo_te["recall_at_1pct_fpr"],
                "own_test_f1_at_val_thr": mo_te["f1_at_val_thr"],
                "pooled_val_pr_auc": mp_va["pr_auc"],
                "pooled_test_pr_auc": mp_te["pr_auc"],
                "pooled_test_roc_auc": mp_te["roc_auc"],
                "pooled_test_rec1fpr": mp_te["recall_at_1pct_fpr"],
                "pooled_test_f1_at_val_thr": mp_te["f1_at_val_thr"],
                "pooled_test_bal_acc_at_val_thr": mp_te["bal_acc_at_val_thr"],
                "pooled_test_acc_at_val_thr": mp_te["acc_at_val_thr"],
            })
        del bx_num, bx_cat, b_sampler

    loc_mild_df = pd.DataFrame(local_mild_rows)
    for seed in SEEDS:
        sub = loc_mild_df[loc_mild_df["seed"] == seed]
        all_runs.append({
            "group": "P2_LocalOnly_Mild", "method": "LocalOnly_CausalGAT_mean_pooled", "seed": seed,
            "val_pr_auc": float(sub["pooled_val_pr_auc"].mean()),
            "val_roc_auc": float("nan"), "val_rec1fpr": float("nan"),
            "val_thr_f1": float("nan"), "val_thr_1fpr": float("nan"),
            "test_pr_auc": float(sub["pooled_test_pr_auc"].mean()),
            "test_roc_auc": float(sub["pooled_test_roc_auc"].mean()),
            "test_rec1fpr": float(sub["pooled_test_rec1fpr"].mean()),
            "test_f1_at_val_thr": float(sub["pooled_test_f1_at_val_thr"].mean()),
            "test_bal_acc_at_val_thr": float(sub["pooled_test_bal_acc_at_val_thr"].mean()),
            "test_acc_at_val_thr": float(sub["pooled_test_acc_at_val_thr"].mean()),
        })
        all_runs.append({
            "group": "P2_LocalOnly_Mild", "method": "LocalOnly_CausalGAT_mean_ownbank", "seed": seed,
            "val_pr_auc": float(sub["own_val_pr_auc"].mean()),
            "val_roc_auc": float("nan"), "val_rec1fpr": float("nan"),
            "val_thr_f1": float("nan"), "val_thr_1fpr": float("nan"),
            "test_pr_auc": float(sub["own_test_pr_auc"].mean()),
            "test_roc_auc": float(sub["own_test_roc_auc"].mean()),
            "test_rec1fpr": float(sub["own_test_rec1fpr"].mean()),
            "test_f1_at_val_thr": float(sub["own_test_f1_at_val_thr"].mean()),
            "test_bal_acc_at_val_thr": float("nan"),
            "test_acc_at_val_thr": float("nan"),
        })

    # 3. FedAvg E=1 mild bank_id (P3 checkpoints)
    print("\n=== P7 Eval 3: FedAvg E=1 (mild bank_id, P3) ===", flush=True)
    for seed in SEEDS:
        _score_gat_ckpt("P3_FedAvg_Mild", "FedAvg_E1_mild", p3_dir / f"fedavg_E1_s{seed}.pt", seed, record_monitor=True)

    # 5. Byzantine mild bank_id (P7 checkpoints trained with P5 protocol)
    print("\n=== P7 Eval 5: Byzantine (mild bank_id, P5 protocol) ===", flush=True)
    for attack_name, mal_banks, agg_name in P7_BYZ_SPECS:
        n_mal = len(mal_banks)
        key = f"{attack_name}_k{n_mal}_{agg_name}"
        for seed in SEEDS:
            _score_gat_ckpt(
                "P5_Byzantine",
                f"P5_{key}",
                p7_dir / f"p5_{key}_s{seed}.pt",
                seed,
                extra={"attack": attack_name, "n_malicious": n_mal, "aggregator": agg_name},
            )

    # 6. DP-FedAvg mild bank_id (P7 checkpoints, strict fp32!)
    print("\n=== P7 Eval 6: Client-level DP-FedAvg (C=4.5, T=30, delta=1e-5, fp32) ===", flush=True)
    for sigma in P7_DP_SIGMAS:
        s_tag = str(sigma).replace(".", "p")
        eps_local, _ = rdp_epsilon_gaussian(sigma, DP_FIXED_ROUNDS, DP_DELTA)
        eps_central, _ = rdp_epsilon_gaussian(sigma * math.sqrt(NUM_BANKS), DP_FIXED_ROUNDS, DP_DELTA)
        for seed in SEEDS:
            _score_gat_ckpt(
                "P6_DP_FedAvg",
                f"DP_FedAvg_sigma{sigma}",
                p7_dir / f"p6_dp_s{s_tag}_seed{seed}.pt",
                seed,
                amp=False,
                extra={"sigma": sigma, "eps_central": eps_central, "eps_local": eps_local},
            )

    # 7. Monitor 50 windows (single pass, 3-seed ensembles, Centralized CausalGAT & FedAvg E=1 ONLY)
    print("\n=== P7 Eval 7: 50 Monitor Windows (Centralized CausalGAT & FedAvg E=1 only) ===", flush=True)
    mon_meta = meta.loc[mon_win_mask].reset_index(drop=True)
    win_ids = mon_meta["window_id"].to_numpy()
    dts_mon = mon_meta["TransactionDT"].to_numpy()
    drift_rows: list[dict[str, Any]] = []
    for method in ["Centralized_CausalGAT", "FedAvg_E1_mild"]:
        p_val_ens = np.mean(mon_val_preds[method], axis=0)
        p_mon_ens = np.mean(mon_eval_preds[method], axis=0)
        thr_f1_ens = best_f1_threshold(y_va, p_val_ens)
        thr_1fpr_ens = threshold_at_fpr(y_va, p_val_ens, 0.01)
        for w in range(50):
            wm = win_ids == w
            yw = y_mon[wm]
            mw = _eval_with_val_thrs(yw, p_mon_ens[wm], thr_f1_ens, thr_1fpr_ens)
            drift_rows.append({
                "window_id": w, "method": method, "n_rows": int(wm.sum()),
                "n_fraud": int(yw.sum()), "fraud_rate": float(yw.mean()),
                "dt_min": int(dts_mon[wm].min()), "dt_max": int(dts_mon[wm].max()),
                **mw,
            })
    drift_df = pd.DataFrame(drift_rows)

    # Free mild GPU tensors before ProductCD full eval
    del x_num_t, x_cat_t, pooled_sampler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. ProductCD split (cut graph): FedAvg E=1, FedProx mu=0.3, local-only side-by-side own-bank test
    print("\n=== P7 Eval 4: ProductCD (cut graph, pooled + bank-weighted + own-bank) ===", flush=True)
    X_num_p4, X_cat_p4, b_p4_all, vocab_p4 = _prepare_product_cd_features(cfg, max_rows=None)
    p4_dir = fed_proc_dir / "p4_feature_ProductCD"
    cut_nbr, cut_et, cut_mk, cut_dt = _build_global_cut_val_graph(
        g_v1["nbr"], g_v1["etype"], g_v1["mask"], g_v1["log_dt"], b_p4_all, n_all
    )
    p4_x_num_t = torch.from_numpy(np.ascontiguousarray(X_num_p4, dtype=np.float32)).to(device)
    p4_x_cat_t = torch.from_numpy(np.ascontiguousarray(X_cat_p4, dtype=np.int64)).to(device)
    p4_cut_sampler = CausalNeighborSampler(
        torch.from_numpy(np.ascontiguousarray(cut_nbr, dtype=np.int64)).to(device),
        torch.from_numpy(np.ascontiguousarray(cut_et, dtype=np.int64)).to(device),
        torch.from_numpy(np.ascontiguousarray(cut_mk, dtype=bool)).to(device),
        torch.from_numpy(np.ascontiguousarray(cut_dt, dtype=np.float32)).to(device),
        fanouts=FANOUTS,
    )
    te_banks_p4 = b_p4_all[te_idx]
    va_banks_p4 = b_p4_all[va_idx]
    p4_side_by_side_rows: list[dict[str, Any]] = []

    for label in ["FedAvg_E1_cut", "FedProx_mu0.3_cut"]:
        for seed in SEEDS:
            ckpt = p7_dir / f"p4_{label}_s{seed}.pt"
            model = _make_gat(int(X_num_p4.shape[1]), vocab_p4).to(device)
            model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            p_va = _predict_gat(model, p4_cut_sampler, p4_x_num_t, p4_x_cat_t, va_idx_t, use_amp=use_amp)
            m_va = evaluate_binary_predictions(y_va, p_va)
            wv_va, _ = _bank_weighted_metrics(y_va, p_va, va_banks_p4)
            thr_f1 = best_f1_threshold(y_va, p_va)
            thr_1fpr = threshold_at_fpr(y_va, p_va, 0.01)

            p_te = _predict_gat(model, p4_cut_sampler, p4_x_num_t, p4_x_cat_t, te_idx_t, use_amp=use_amp)
            m_te = _eval_with_val_thrs(y_te, p_te, thr_f1, thr_1fpr)
            wv_te, per_bank_te = _bank_weighted_metrics(y_te, p_te, te_banks_p4)

            all_runs.append({
                "group": "P4_ProductCD", "method": f"ProductCD_{label}", "seed": seed,
                "val_pr_auc": m_va["pr_auc"], "val_roc_auc": m_va["roc_auc"], "val_rec1fpr": m_va["recall_at_1pct_fpr"],
                "val_weighted_pr_auc": wv_va["pr_auc"],
                "val_thr_f1": thr_f1, "val_thr_1fpr": thr_1fpr,
                "test_pr_auc": m_te["pr_auc"], "test_roc_auc": m_te["roc_auc"], "test_rec1fpr": m_te["recall_at_1pct_fpr"],
                "test_weighted_pr_auc": wv_te["pr_auc"],
                "test_weighted_roc_auc": wv_te["roc_auc"],
                "test_weighted_rec1fpr": wv_te["recall_at_1pct_fpr"],
                "test_f1_at_val_thr": m_te["f1_at_val_thr"],
                "test_bal_acc_at_val_thr": m_te["bal_acc_at_val_thr"],
                "test_acc_at_val_thr": m_te["acc_at_val_thr"],
                "test_fpr_at_val_1fpr_thr": m_te["fpr_at_val_1fpr_thr"],
                "test_tpr_at_val_1fpr_thr": m_te["tpr_at_val_1fpr_thr"],
            })
            for bid in range(NUM_BANKS):
                p4_side_by_side_rows.append({
                    "method": label, "bank_id": bid, "product_cd": PRODUCT_CD_NAMES[bid], "seed": seed,
                    "own_test_rows": int((te_banks_p4 == bid).sum()),
                    "own_test_base_rate": float(y_te[te_banks_p4 == bid].mean()),
                    "own_test_pr_auc": per_bank_te[bid],
                })
            print(
                f"  [ProductCD_{label} s={seed}] val_PR={m_va['pr_auc']:.4f} | test_pooled_PR={m_te['pr_auc']:.4f} "
                f"test_weighted_PR={wv_te['pr_auc']:.4f} ROC={m_te['roc_auc']:.4f} Rec@1%={m_te['recall_at_1pct_fpr']:.4f}",
                flush=True,
            )

    # ProductCD local-only own-bank test
    for bid in range(NUM_BANKS):
        bg = np.load(p4_dir / f"graph_bank_{bid}.npz")
        gids = bg["global_node_ids"]
        b_splits = splits[gids]
        b_va_local = np.flatnonzero(b_splits == "val")
        b_te_local = np.flatnonzero(b_splits == "test")
        bx_num = torch.from_numpy(np.ascontiguousarray(X_num_p4[gids], dtype=np.float32)).to(device)
        bx_cat = torch.from_numpy(np.ascontiguousarray(X_cat_p4[gids], dtype=np.int64)).to(device)
        by_b = y[gids]
        b_sampler = CausalNeighborSampler(
            torch.from_numpy(np.ascontiguousarray(bg["nbr"], dtype=np.int64)).to(device),
            torch.from_numpy(np.ascontiguousarray(bg["etype"], dtype=np.int64)).to(device),
            torch.from_numpy(np.ascontiguousarray(bg["mask"], dtype=bool)).to(device),
            torch.from_numpy(np.ascontiguousarray(bg["log_dt"], dtype=np.float32)).to(device),
            fanouts=FANOUTS,
        )
        b_va_t = torch.from_numpy(b_va_local).to(device)
        b_te_t = torch.from_numpy(b_te_local).to(device)
        by_va = by_b[b_va_local]
        by_te = by_b[b_te_local]
        for seed in SEEDS:
            ckpt = p7_dir / f"p4_local_b{bid}_s{seed}.pt"
            model = _make_gat(int(X_num_p4.shape[1]), vocab_p4).to(device)
            model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            po_te = _predict_gat(model, b_sampler, bx_num, bx_cat, b_te_t, use_amp=use_amp)
            mo_te = evaluate_binary_predictions(by_te, po_te)
            p4_side_by_side_rows.append({
                "method": "LocalOnly_ownbank", "bank_id": bid, "product_cd": PRODUCT_CD_NAMES[bid], "seed": seed,
                "own_test_rows": int(len(by_te)),
                "own_test_base_rate": float(by_te.mean()),
                "own_test_pr_auc": mo_te["pr_auc"],
            })

    # Save all CSVs/JSONs/PNGs
    runs_df = pd.DataFrame(all_runs)
    summary_df = (
        runs_df.groupby(["group", "method"], sort=False)
        .agg(
            val_pr_mean=("val_pr_auc", "mean"),
            val_pr_std=("val_pr_auc", "std"),
            test_pr_mean=("test_pr_auc", "mean"),
            test_pr_std=("test_pr_auc", "std"),
            test_roc_mean=("test_roc_auc", "mean"),
            test_roc_std=("test_roc_auc", "std"),
            test_rec1_mean=("test_rec1fpr", "mean"),
            test_rec1_std=("test_rec1fpr", "std"),
            test_f1_mean=("test_f1_at_val_thr", "mean"),
            test_bal_acc_mean=("test_bal_acc_at_val_thr", "mean"),
            test_acc_mean=("test_acc_at_val_thr", "mean"),
            test_weighted_pr_mean=("test_weighted_pr_auc", "mean"),
            test_weighted_pr_std=("test_weighted_pr_auc", "std"),
        )
        .reset_index()
    )
    loc_mild_sum = (
        loc_mild_df.groupby("bank_id")
        .agg(
            own_val_rows=("own_val_rows", "first"),
            own_test_rows=("own_test_rows", "first"),
            own_test_base_rate=("own_test_base_rate", "first"),
            own_test_pr_mean=("own_test_pr_auc", "mean"),
            own_test_pr_std=("own_test_pr_auc", "std"),
            pooled_test_pr_mean=("pooled_test_pr_auc", "mean"),
            pooled_test_pr_std=("pooled_test_pr_auc", "std"),
        )
        .reset_index()
    )
    p4_sbs_df = pd.DataFrame(p4_side_by_side_rows)
    p4_sbs_sum = (
        p4_sbs_df.groupby(["bank_id", "product_cd", "own_test_rows", "own_test_base_rate", "method"])
        .agg(own_test_pr_mean=("own_test_pr_auc", "mean"), own_test_pr_std=("own_test_pr_auc", "std"))
        .reset_index()
    )
    drift_sum = (
        drift_df.groupby("method")[["pr_auc", "roc_auc", "recall_at_1pct_fpr", "bal_acc_at_val_thr", "acc_at_val_thr"]]
        .agg(["mean", "min", "max"])
    )

    runs_df.to_csv(fed_rep_dir / "p7_test_runs.csv", index=False)
    summary_df.to_csv(fed_rep_dir / "p7_test_summary.csv", index=False)
    loc_mild_df.to_csv(fed_rep_dir / "p7_local_mild_per_bank_runs.csv", index=False)
    loc_mild_sum.to_csv(fed_rep_dir / "p7_local_mild_per_bank_summary.csv", index=False)
    p4_sbs_df.to_csv(fed_rep_dir / "p7_productcd_per_bank_runs.csv", index=False)
    p4_sbs_sum.to_csv(fed_rep_dir / "p7_productcd_per_bank_summary.csv", index=False)
    drift_df.to_csv(fed_rep_dir / "p7_monitor_windows.csv", index=False)

    # Plot 50-window monitor drift curve alongside Phase 1 CausalGAT.
    p1_drift = pd.read_csv(resolve_path(cfg["paths"]["reports_dir"]) / "m6_drift_windows.csv")
    p1_gat = p1_drift[p1_drift["model"] == "CausalGAT"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5), sharex=True)
    panels = [
        ("pr_auc", "Monitor Window PR-AUC (Primary)"),
        ("roc_auc", "Monitor Window ROC-AUC"),
        ("recall_at_1pct_fpr", "Monitor Window Recall @ 1% FPR"),
        ("acc_at_val_thr", "Monitor Window Accuracy (val thr)"),
    ]
    for ax, (col, title) in zip(axes.flat, panels):
        ax.plot(p1_gat["window_id"], p1_gat[col], label="Phase 1 CausalGAT (v1)", linestyle=":", color="#718096", linewidth=1.6)
        for m, c in [("Centralized_CausalGAT", "#2b6cb0"), ("FedAvg_E1_mild", "#dd6b20")]:
            sub = drift_df[drift_df["method"] == m]
            ax.plot(sub["window_id"], sub[col], label=m, color=c, linewidth=1.8)
        ax.set_title(title)
        ax.set_ylabel(col)
        ax.grid(alpha=0.25)
    axes[1, 0].set_xlabel("Monitor Window ID (3,000 rows each, chronological)")
    axes[1, 1].set_xlabel("Monitor Window ID (3,000 rows each, chronological)")
    axes[0, 0].legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fed_rep_dir / "p7_monitor_drift.png", dpi=150)
    plt.close(fig)

    print("\n=== P7 Test Summary ===")
    print(summary_df.to_string(index=False))
    print("\n=== P7 Local-only Mild Per-Bank Test Summary ===")
    print(loc_mild_sum.to_string(index=False))
    print("\n=== P7 ProductCD Per-Bank Test Comparison ===")
    print(p4_sbs_sum.to_string(index=False))
    print("\n=== P7 50-Window Monitor Drift Summary (3-seed ensembles) ===")
    print(drift_sum.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 2 P7 final evaluation")
    parser.add_argument("--phase", choices=["train", "eval"], required=True)
    args = parser.parse_args()
    if args.phase == "train":
        run_train_phase()
    else:
        run_eval_phase()
