"""Phase 2 P4 follow-ups on the feature_ProductCD split only (val only, 3 seeds).

Why this module exists:
- Evaluates `FedAvg E=1`, `FedProx` (`mu in {0.01, 0.1, 0.3, 1.0}`), and
  `local-only` CausalGAT cleanly using the CUT val graph (each val node sees
  only edges inside its own ProductCD bank, matching training), while reporting
  both pooled val PR-AUC and per-bank-size-weighted val PR-AUC.
- Runs an explicit ORACLE ablation (`ORACLE_uncut_graph`) where clients train on
  the uncut `graph_v1[:n_tv]` to isolate edge-loss impact from ProductCD skew.
- Reports `local-only` on each bank's own val rows as well as on pooled cut val.
- Never touches test or monitor splits, and never overwrites `v1` or `graph_v1`.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.fed_baselines import _train_single_gat
from src.fed_client import (
    BankClientData,
    compute_global_pos_weight,
    load_bank_client_data,
)
from src.fed_noniid import (
    assign_product_cd_banks,
    client_train_local_fedprox,
)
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
from src.io import load_config, resolve_path
from src.metrics import evaluate_binary_predictions
from src.model import CausalGAT
from src.sampler import CausalNeighborSampler


def _build_global_cut_val_graph(
    nbr_v1: np.ndarray,
    et_v1: np.ndarray,
    mk_v1: np.ndarray,
    dt_v1: np.ndarray,
    bank_ids: np.ndarray,
    n_tv: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Filter global graph_v1[:n_tv] so no edge crosses bank_ids (stable order preserved)."""
    nbr = nbr_v1[:n_tv]
    et = et_v1[:n_tv]
    mk = mk_v1[:n_tv]
    dt = dt_v1[:n_tv]
    b_tv = bank_ids[:n_tv]

    same_bank = np.where(mk, b_tv[nbr] == b_tv[:, None], False)
    keep = mk & same_bank
    order = np.argsort(~keep, axis=1, kind="stable")
    rows = np.arange(n_tv)[:, None]

    out_nbr = nbr[rows, order]
    out_et = et[rows, order]
    out_mk = keep[rows, order]
    out_dt = dt[rows, order]
    out_nbr[~out_mk] = 0
    out_et[~out_mk] = 0
    out_dt[~out_mk] = 0.0
    # Assert zero cross-bank edges in cut val graph.
    dst, sc = np.nonzero(out_mk[:, 1:])
    src = out_nbr[dst, 1 + sc]
    assert np.all(b_tv[src] == b_tv[dst]), "Cut val graph still contains cross-bank edges!"
    return out_nbr, out_et, out_mk, out_dt


@torch.no_grad()
def _score_gat_cut_and_weighted(
    model: CausalGAT,
    eval_bundle: dict[str, Any],
    use_amp: bool = True,
) -> tuple[dict[str, float], dict[str, float], dict[int, float]]:
    """Return (pooled_metrics, bank_weighted_metrics, per_bank_pr_auc) on eval_bundle."""
    model.eval()
    x_num_t = eval_bundle["x_num"]
    x_cat_t = eval_bundle["x_cat"]
    va_idx_t = eval_bundle["va_idx_t"]
    y_va = eval_bundle["y_va_np"]
    vb = eval_bundle["va_bank_ids"]
    sampler = eval_bundle["sampler"]

    probs_parts = []
    device_type = x_num_t.device.type
    for start in range(0, len(va_idx_t), 2048):
        b_nodes = va_idx_t[start : start + 2048]
        in_nodes, blocks = sampler.sample_blocks(b_nodes)
        with torch.amp.autocast(device_type, enabled=use_amp and device_type == "cuda"):
            logits = model(x_num_t[in_nodes], x_cat_t[in_nodes], blocks)
        probs_parts.append(torch.sigmoid(logits.float()).cpu().numpy())
    probs = np.concatenate(probs_parts)

    pooled_m = evaluate_binary_predictions(y_va, probs)
    per_bank_pr: dict[int, float] = {}
    w_pr, w_roc, w_rec = 0.0, 0.0, 0.0
    total_n = float(len(y_va))
    for bid in sorted(np.unique(vb).tolist()):
        sel = vb == bid
        bm = evaluate_binary_predictions(y_va[sel], probs[sel])
        per_bank_pr[int(bid)] = float(bm["pr_auc"])
        wt = float(sel.sum()) / total_n
        w_pr += wt * float(bm["pr_auc"])
        w_roc += wt * float(bm["roc_auc"])
        w_rec += wt * float(bm["recall_at_1pct_fpr"])
    weighted_m = {
        "pr_auc": float(w_pr),
        "roc_auc": float(w_roc),
        "recall_at_1pct_fpr": float(w_rec),
    }
    return pooled_m, weighted_m, per_bank_pr


def _load_oracle_bank_client_data(
    bank_id: int,
    bank_ids_tv: np.ndarray,
    splits_tv: np.ndarray,
    x_num_t: torch.Tensor,
    x_cat_t: torch.Tensor,
    y_tv: np.ndarray,
    uncut_sampler: CausalNeighborSampler,
    device: torch.device,
) -> BankClientData:
    """ORACLE ONLY: bank client sees its own ProductCD train nodes but queries UNCUT graph_v1."""
    tr_idx = np.flatnonzero((splits_tv == "train") & (bank_ids_tv == bank_id))
    y_tr_np = y_tv[tr_idx]
    return BankClientData(
        bank_id=int(bank_id),
        x_num=x_num_t,
        x_cat=x_cat_t,
        y_tr_t=torch.from_numpy(np.ascontiguousarray(y_tr_np, dtype=np.float32)).to(device),
        tr_idx_t=torch.from_numpy(tr_idx).to(device),
        n_train=int(len(tr_idx)),
        n_pos=int(y_tr_np.sum()),
        n_neg=int(len(y_tr_np) - int(y_tr_np.sum())),
        sampler=uncut_sampler,
    )


def _run_fed_experiment(
    label: str,
    clients: list[BankClientData],
    cut_eval: dict[str, Any],
    uncut_eval: dict[str, Any],
    vocab_sizes: list[int],
    num_features: int,
    mu: float,
    seed: int,
    eval_primary: str = "cut",
    max_rounds: int = MAX_ROUNDS,
    patience: int = PATIENCE,
) -> dict[str, Any]:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = cut_eval["x_num"].device
    use_amp = device.type == "cuda"
    global_pw, _, _ = compute_global_pos_weight(clients)

    def _make_model() -> CausalGAT:
        return CausalGAT(
            num_features=num_features,
            vocab_sizes=vocab_sizes,
            d_model=D_MODEL,
            n_layers=N_LAYERS,
            n_heads=N_HEADS,
            n_etypes=N_ETYPES,
            dropout=DROPOUT,
        )

    global_model = _make_model().to(device)
    global_state = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()}

    primary_eval = cut_eval if eval_primary == "cut" else uncut_eval
    best_pr = -1.0
    best_round = 0
    best_state = None
    no_improve = 0
    r_times = []

    for rnd in range(1, max_rounds + 1):
        t0 = time.perf_counter()
        updates = []
        for client in clients:
            round_seed = seed * 10000 + rnd * 100 + client.bank_id
            upd = client_train_local_fedprox(
                global_state=global_state,
                client=client,
                model_factory=_make_model,
                local_epochs=1,
                global_pos_weight=global_pw,
                mu=mu,
                lr=LR,
                weight_decay=WEIGHT_DECAY,
                batch_size=BATCH_SIZE,
                grad_clip=GRAD_CLIP,
                round_seed=round_seed,
                use_amp=use_amp,
                device=device,
            )
            updates.append(upd)

        global_state = fedavg_aggregate(
            [u.state_dict for u in updates],
            [float(u.n_samples) for u in updates],
        )
        global_model.load_state_dict({k: v.to(device) for k, v in global_state.items()})
        pooled_m, _, _ = _score_gat_cut_and_weighted(global_model, primary_eval, use_amp=use_amp)
        if use_amp:
            torch.cuda.synchronize(device)
        r_times.append(time.perf_counter() - t0)

        if rnd <= 2 or rnd % 10 == 0 or pooled_m["pr_auc"] > best_pr:
            print(f"  [{label} s={seed} r={rnd:02d}] {eval_primary}_PR={pooled_m['pr_auc']:.4f} sec={r_times[-1]:.2f}", flush=True)

        if pooled_m["pr_auc"] > best_pr + 1e-5:
            best_pr = float(pooled_m["pr_auc"])
            best_round = rnd
            best_state = {k: v.clone() for k, v in global_state.items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    assert best_state is not None
    global_model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    cut_p, cut_w, cut_banks = _score_gat_cut_and_weighted(global_model, cut_eval, use_amp=use_amp)
    uncut_p, uncut_w, _ = _score_gat_cut_and_weighted(global_model, uncut_eval, use_amp=use_amp)

    row: dict[str, Any] = {
        "method": label,
        "mu": float(mu),
        "is_oracle": eval_primary == "uncut",
        "seed": int(seed),
        "best_round": int(best_round),
        "rounds_run": int(len(r_times)),
        "cut_pooled_pr_auc": cut_p["pr_auc"],
        "cut_pooled_roc_auc": cut_p["roc_auc"],
        "cut_pooled_rec1fpr": cut_p["recall_at_1pct_fpr"],
        "cut_weighted_pr_auc": cut_w["pr_auc"],
        "cut_weighted_roc_auc": cut_w["roc_auc"],
        "cut_weighted_rec1fpr": cut_w["recall_at_1pct_fpr"],
        "uncut_pooled_pr_auc": uncut_p["pr_auc"],
        "uncut_pooled_roc_auc": uncut_p["roc_auc"],
        "uncut_weighted_pr_auc": uncut_w["pr_auc"],
        "mean_sec_per_round": float(np.mean(r_times)),
    }
    for bid in range(5):
        row[f"cut_bank_{bid}_pr_auc"] = cut_banks[bid]
    return row


def run_p4_productcd_followups(save_outputs: bool = True) -> dict[str, Any]:
    cfg = load_config()
    interim_dir = resolve_path(cfg["paths"]["interim_dir"])
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    art_dir = resolve_path(cfg["paths"]["artifacts_dir"])
    p4_dir = proc_dir / "v1_fed" / "p4_feature_ProductCD"
    fed_rep_dir = resolve_path(cfg["paths"]["reports_dir"]) / "fed"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pooled_feat = json.loads((art_dir / "features.json").read_text(encoding="utf-8"))
    pooled_trans = json.loads((art_dir / "transforms.json").read_text(encoding="utf-8"))
    num_order = list(pooled_feat["num_features"])
    cat_order = list(pooled_feat["cat_features"])

    meta = pd.read_parquet(proc_dir / "meta.parquet")
    y_all = np.load(proc_dir / "y.npy")
    splits = meta["split"].to_numpy(dtype=str)
    tr_mask = splits == "train"
    va_idx_all = np.flatnonzero(splits == "val")
    n_tv = int(va_idx_all.max()) + 1
    assert np.all(splits[:n_tv] != "test") and np.all(splits[:n_tv] != "monitor")
    splits_tv = splits[:n_tv]

    df_raw = pd.read_parquet(interim_dir / "merged_split.parquet")
    df_eng, _ = compute_engineered_features(df_raw)
    df_clean = apply_clean_spec(df_eng, pooled_trans["clean_spec"])
    if pooled_trans["v_pruning"]["dropped_v_cols"]:
        df_clean = df_clean.drop(columns=pooled_trans["v_pruning"]["dropped_v_cols"])

    bank_ids, _ = assign_product_cd_banks(df_raw["ProductCD"])
    bank_train_dfs = [df_clean.loc[tr_mask & (bank_ids == b)] for b in range(5)]
    fed_enc, fed_num, _ = fit_federated_preprocessing(
        bank_train_dfs,
        skew_threshold=float(cfg["features"]["skew_threshold"]),
        z_clip=float(cfg["features"]["z_clip"]),
    )
    X_num_tv, X_cat_tv = apply_federated_transforms_per_bank(
        df_clean.iloc[:n_tv], bank_ids[:n_tv], fed_enc, fed_num, num_order, cat_order
    )
    y_tv = y_all[:n_tv]
    bank_ids_tv = bank_ids[:n_tv]
    vocab_sizes = [fed_enc.vocab_sizes[c] for c in cat_order]

    g_v1 = np.load(proc_dir / "graph_v1.npz")
    cut_nbr, cut_et, cut_mk, cut_dt = _build_global_cut_val_graph(
        g_v1["nbr"], g_v1["etype"], g_v1["mask"], g_v1["log_dt"], bank_ids, n_tv
    )

    x_num_t = torch.from_numpy(np.ascontiguousarray(X_num_tv, dtype=np.float32)).to(device)
    x_cat_t = torch.from_numpy(np.ascontiguousarray(X_cat_tv, dtype=np.int64)).to(device)
    va_idx_t = torch.from_numpy(va_idx_all).to(device)

    cut_sampler = CausalNeighborSampler(
        torch.from_numpy(np.ascontiguousarray(cut_nbr, dtype=np.int64)).to(device),
        torch.from_numpy(np.ascontiguousarray(cut_et, dtype=np.int64)).to(device),
        torch.from_numpy(np.ascontiguousarray(cut_mk, dtype=bool)).to(device),
        torch.from_numpy(np.ascontiguousarray(cut_dt, dtype=np.float32)).to(device),
        fanouts=FANOUTS,
    )
    uncut_sampler = CausalNeighborSampler(
        torch.from_numpy(np.ascontiguousarray(g_v1["nbr"][:n_tv], dtype=np.int64)).to(device),
        torch.from_numpy(np.ascontiguousarray(g_v1["etype"][:n_tv], dtype=np.int64)).to(device),
        torch.from_numpy(np.ascontiguousarray(g_v1["mask"][:n_tv], dtype=bool)).to(device),
        torch.from_numpy(np.ascontiguousarray(g_v1["log_dt"][:n_tv], dtype=np.float32)).to(device),
        fanouts=FANOUTS,
    )

    cut_eval = {
        "x_num": x_num_t, "x_cat": x_cat_t, "va_idx_t": va_idx_t,
        "y_va_np": y_tv[va_idx_all], "va_bank_ids": bank_ids_tv[va_idx_all],
        "sampler": cut_sampler,
    }
    uncut_eval = {
        "x_num": x_num_t, "x_cat": x_cat_t, "va_idx_t": va_idx_t,
        "y_va_np": y_tv[va_idx_all], "va_bank_ids": bank_ids_tv[va_idx_all],
        "sampler": uncut_sampler,
    }

    cut_clients = [
        load_bank_client_data(
            bid, X_num_tv, X_cat_tv, y_tv, splits_tv,
            p4_dir / f"graph_bank_{bid}.npz", n_tv, device, FANOUTS,
        )
        for bid in range(5)
    ]
    oracle_clients = [
        _load_oracle_bank_client_data(
            bid, bank_ids_tv, splits_tv, x_num_t, x_cat_t, y_tv, uncut_sampler, device
        )
        for bid in range(5)
    ]

    # 1. Local-only on ProductCD (report own val + pooled cut val + bank-weighted cut val).
    print("=== P4 Follow-up 1/3: Local-only CausalGAT on ProductCD (cut val) ===", flush=True)
    local_rows: list[dict[str, Any]] = []
    for bid in range(5):
        bg = np.load(p4_dir / f"graph_bank_{bid}.npz")
        gids = bg["global_node_ids"]
        gids_tv = gids[gids < n_tv]
        n_b_tv = len(gids_tv)
        b_splits = splits_tv[gids_tv]
        b_tr_local = np.flatnonzero(b_splits == "train")
        b_va_local = np.flatnonzero(b_splits == "val")

        bx_num = torch.from_numpy(np.ascontiguousarray(X_num_tv[gids_tv], dtype=np.float32)).to(device)
        bx_cat = torch.from_numpy(np.ascontiguousarray(X_cat_tv[gids_tv], dtype=np.int64)).to(device)
        by_tv = y_tv[gids_tv]
        by_va = by_tv[b_va_local]
        bnbr = torch.from_numpy(np.ascontiguousarray(bg["nbr"][:n_b_tv], dtype=np.int64)).to(device)
        bet = torch.from_numpy(np.ascontiguousarray(bg["etype"][:n_b_tv], dtype=np.int64)).to(device)
        bmk = torch.from_numpy(np.ascontiguousarray(bg["mask"][:n_b_tv], dtype=bool)).to(device)
        bdt = torch.from_numpy(np.ascontiguousarray(bg["log_dt"][:n_b_tv], dtype=np.float32)).to(device)

        for seed in SEEDS:
            res = _train_single_gat(
                bx_num, bx_cat, by_tv, bnbr, bet, bmk, bdt,
                torch.from_numpy(b_tr_local).to(device),
                torch.from_numpy(b_va_local).to(device),
                by_va, vocab_sizes, seed,
                eval_pooled_data=cut_eval,
                save_ckpt_path=None,
                tag=f"P4F-LOC-B{bid}",
            )
            # Compute bank-weighted score over cut val predictions.
            vb = cut_eval["va_bank_ids"]
            p_cut = res["pooled_probs"]
            w_pr = sum(
                (float((vb == k).sum()) / len(vb)) * evaluate_binary_predictions(cut_eval["y_va_np"][vb == k], p_cut[vb == k])["pr_auc"]
                for k in range(5)
            )
            local_rows.append(
                {
                    "bank_id": bid,
                    "product_cd": {0: "W", 1: "C", 2: "H", 3: "R", 4: "S"}[bid],
                    "seed": seed,
                    "own_val_rows": int(len(by_va)),
                    "own_val_base_rate": float(by_va.mean()),
                    "own_val_pr_auc": float(res["own_metrics"]["pr_auc"]),
                    "own_val_roc_auc": float(res["own_metrics"]["roc_auc"]),
                    "own_val_rec1fpr": float(res["own_metrics"]["recall_at_1pct_fpr"]),
                    "cut_pooled_pr_auc": float(res["pooled_metrics"]["pr_auc"]),
                    "cut_pooled_roc_auc": float(res["pooled_metrics"]["roc_auc"]),
                    "cut_pooled_rec1fpr": float(res["pooled_metrics"]["recall_at_1pct_fpr"]),
                    "cut_weighted_pr_auc": float(w_pr),
                }
            )

    local_df = pd.DataFrame(local_rows)

    # 2. Federated runs: FedAvg E=1 (cut), FedProx mu in {0.01, 0.1, 0.3, 1.0} (cut), ORACLE uncut FedAvg E=1.
    configs = [
        ("FedAvg_E1_cut", cut_clients, 0.0, "cut"),
        ("FedProx_mu0.01_cut", cut_clients, 0.01, "cut"),
        ("FedProx_mu0.1_cut", cut_clients, 0.1, "cut"),
        ("FedProx_mu0.3_cut", cut_clients, 0.3, "cut"),
        ("FedProx_mu1.0_cut", cut_clients, 1.0, "cut"),
        ("ORACLE_FedAvg_E1_uncut_graph", oracle_clients, 0.0, "uncut"),
    ]
    print("\n=== P4 Follow-up 2/3: FedAvg, FedProx (0.01..1.0), and ORACLE uncut ===", flush=True)
    fed_rows: list[dict[str, Any]] = []
    for label, cl_list, mu, prim in configs:
        for seed in SEEDS:
            r = _run_fed_experiment(
                label, cl_list, cut_eval, uncut_eval, vocab_sizes, len(num_order),
                mu=mu, seed=seed, eval_primary=prim,
            )
            fed_rows.append(r)

    fed_df = pd.DataFrame(fed_rows)

    # 3. Summaries.
    summary_rows = []
    for label, _, mu, prim in configs:
        sub = fed_df[fed_df["method"] == label]
        summary_rows.append(
            {
                "method": label,
                "is_oracle": prim == "uncut",
                "mu": mu,
                "cut_pooled_pr_mean": float(sub["cut_pooled_pr_auc"].mean()),
                "cut_pooled_pr_std": float(sub["cut_pooled_pr_auc"].std(ddof=1)),
                "cut_weighted_pr_mean": float(sub["cut_weighted_pr_auc"].mean()),
                "cut_weighted_pr_std": float(sub["cut_weighted_pr_auc"].std(ddof=1)),
                "cut_pooled_roc_mean": float(sub["cut_pooled_roc_auc"].mean()),
                "cut_pooled_rec1_mean": float(sub["cut_pooled_rec1fpr"].mean()),
                "uncut_pooled_pr_mean": float(sub["uncut_pooled_pr_auc"].mean()),
                "uncut_weighted_pr_mean": float(sub["uncut_weighted_pr_auc"].mean()),
                "best_round_mean": float(sub["best_round"].mean()),
            }
        )
    summary_df = pd.DataFrame(summary_rows)

    loc_bank_summary = (
        local_df.groupby(["bank_id", "product_cd", "own_val_rows", "own_val_base_rate"])
        .agg(
            own_pr_mean=("own_val_pr_auc", "mean"),
            own_pr_std=("own_val_pr_auc", "std"),
            cut_pooled_pr_mean=("cut_pooled_pr_auc", "mean"),
            cut_pooled_pr_std=("cut_pooled_pr_auc", "std"),
            cut_weighted_pr_mean=("cut_weighted_pr_auc", "mean"),
        )
        .reset_index()
    )

    if save_outputs:
        fed_rep_dir.mkdir(parents=True, exist_ok=True)
        fed_df.to_csv(fed_rep_dir / "p4_productcd_followup_runs.csv", index=False)
        summary_df.to_csv(fed_rep_dir / "p4_productcd_followup_summary.csv", index=False)
        local_df.to_csv(fed_rep_dir / "p4_productcd_local_only_runs.csv", index=False)
        loc_bank_summary.to_csv(fed_rep_dir / "p4_productcd_local_only_summary.csv", index=False)

    print("\n=== P4 ProductCD Follow-up Summary (cut & weighted & uncut) ===")
    print(summary_df.to_string(index=False))
    print("\n=== P4 ProductCD Local-Only per Bank (own val & pooled cut val) ===")
    print(loc_bank_summary.to_string(index=False))
    return {"summary": summary_rows, "local_only": loc_bank_summary.to_dict(orient="records")}


if __name__ == "__main__":
    run_p4_productcd_followups(save_outputs=True)
