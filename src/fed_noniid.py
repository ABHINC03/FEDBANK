"""Phase 2 P4 strong non-IID bank splits, FedAvg E=1, local-only, and conditional FedProx.

Why this module exists:
- The default `bank_id` hash split (`card1 % 5`) produces mild non-IID skew and
  zero cross-bank edge loss because all active `graph_v1` edges share `card1`.
- Adds two deliberately strong 5-bank non-IID settings (without altering `v1`,
  `graph_v1`, or `v1-fed` baseline files):
  (a) Label skew: card-level Dirichlet assignment (`alpha=1.0` and `alpha=0.3`)
      fitted strictly on `train` card fraud indicators so bank fraud rates
      differ widely while keeping all active edges intact (0% edge loss).
  (b) Feature skew: split by `ProductCD` (`W=0, C=1, H=2, R=3, S=4`), creating
      strong feature & label shifts and genuine cross-bank edge loss removed via
      `filter_graph_for_bank`.
- Recomputes federated preprocessing statistics (including weighted medians) for
  each strong split, reports per-bank skew and edge loss per edge type, runs
  `FedAvg E=1` and `Local-only` CausalGAT (3 seeds, val only), and triggers
  FedProx (`mu in {0.01, 0.1}`) only if `FedAvg E=1` drops > 0.02 PR-AUC vs the
  mild `bank_id` `FedAvg E=1` result.
"""

from __future__ import annotations

import hashlib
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

from src.fed_bank_graph import compute_edge_loss_tables, filter_graph_for_bank
from src.fed_baselines import _train_single_gat
from src.fed_client import (
    BankClientData,
    ClientUpdate,
    compute_global_pos_weight,
    compute_state_delta_norm,
    load_bank_client_data,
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
from src.model import CausalGAT
from src.sampler import CausalNeighborSampler


PRODUCT_CD_TO_BANK = {"W": 0, "C": 1, "H": 2, "R": 3, "S": 4}
FEDPROX_DROP_THRESHOLD = 0.02
FEDPROX_MUS = (0.01, 0.1)


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _get_peak_rss_mb() -> float:
    mi = psutil.Process().memory_info()
    peak_bytes = getattr(mi, "peak_wset", mi.rss)
    return float(max(peak_bytes, mi.rss) / (1024**2))


def _stable_hash_bank(val: Any, num_banks: int = 5) -> int:
    digest = hashlib.sha256(str(val).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % num_banks


def assign_card_dirichlet_banks(
    card1: np.ndarray,
    tx_ids: np.ndarray,
    splits: np.ndarray,
    y_train_only: np.ndarray,
    alpha: float,
    num_banks: int = 5,
    seed: int = 42,
    min_train_rows: int = 1000,
    min_train_fraud: int = 50,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Assign each `card1` to a single bank using train-only fraud indicators and Dirichlet draws.

    No val/test/monitor labels are ever read (`y_train_only` is indexed strictly
    on `splits == 'train'`). Cards absent from train or rows with missing `card1`
    receive a deterministic hashlib assignment.
    """
    n = len(tx_ids)
    tr_mask = splits == "train"
    assert len(y_train_only) == n
    c1_f = np.asarray(card1, dtype=np.float64)
    valid_c1 = ~np.isnan(c1_f)

    # Summarize train-only card counts and fraud presence.
    tr_idx = np.flatnonzero(tr_mask & valid_c1)
    tr_df = pd.DataFrame({"c1": c1_f[tr_idx], "y": y_train_only[tr_idx].astype(np.int64)})
    card_stats = tr_df.groupby("c1")["y"].agg(rows="count", fraud="sum").reset_index()
    cards_all = card_stats["c1"].to_numpy(dtype=np.float64)
    card_rows = card_stats["rows"].to_numpy(dtype=np.int64)
    card_has_fraud = (card_stats["fraud"].to_numpy(dtype=np.int64) > 0)

    rng = np.random.default_rng(seed)
    chosen_mapping: dict[float, int] | None = None
    p0_used = None
    p1_used = None

    for attempt in range(200):
        # Floor tiny Dirichlet entries lightly only if retries fail; first draw is pure Dirichlet(alpha).
        p0 = rng.dirichlet(np.full(num_banks, alpha, dtype=np.float64))
        p1 = rng.dirichlet(np.full(num_banks, alpha, dtype=np.float64))
        p0_safe = np.maximum(p0, 1e-12)
        p0_safe /= p0_safe.sum()
        p1_safe = np.maximum(p1, 1e-12)
        p1_safe /= p1_safe.sum()

        banks_c = np.empty(len(cards_all), dtype=np.int8)
        f_idx = np.flatnonzero(card_has_fraud)
        n_idx = np.flatnonzero(~card_has_fraud)
        banks_c[f_idx] = rng.choice(num_banks, size=len(f_idx), p=p1_safe).astype(np.int8)
        banks_c[n_idx] = rng.choice(num_banks, size=len(n_idx), p=p0_safe).astype(np.int8)

        # Verify every bank has enough train rows & fraud (adaptive thresholds for tiny synthetic sets).
        tr_tot_rows = int(card_rows.sum())
        tr_tot_fraud = int(card_stats["fraud"].sum())
        req_rows = min(min_train_rows, max(1, tr_tot_rows // (num_banks * 4)))
        req_fraud = min(min_train_fraud, max(1, tr_tot_fraud // (num_banks * 4)))
        ok = True
        for b in range(num_banks):
            sel = banks_c == b
            if int(card_rows[sel].sum()) < req_rows or int(card_stats["fraud"].to_numpy()[sel].sum()) < req_fraud:
                ok = False
                break
        if ok:
            chosen_mapping = {float(c): int(b) for c, b in zip(cards_all, banks_c)}
            p0_used = [float(x) for x in p0_safe]
            p1_used = [float(x) for x in p1_safe]
            break

    if chosen_mapping is None:
        raise RuntimeError(f"Could not find valid 5-bank Dirichlet card assignment for alpha={alpha}")

    out_banks = np.empty(n, dtype=np.int8)
    for i in range(n):
        if not valid_c1[i]:
            out_banks[i] = _stable_hash_bank(f"NA_{tx_ids[i]}", num_banks)
        else:
            c = float(c1_f[i])
            if c in chosen_mapping:
                out_banks[i] = chosen_mapping[c]
            else:
                out_banks[i] = _stable_hash_bank(f"C1_{c}", num_banks)

    meta_info = {
        "scheme": "card_dirichlet_label_skew",
        "alpha": float(alpha),
        "seed": int(seed),
        "attempt_used": int(attempt + 1),
        "dirichlet_p_nonfraud_cards": p0_used,
        "dirichlet_p_fraud_cards": p1_used,
        "n_train_cards": int(len(cards_all)),
        "n_train_fraud_cards": int(card_has_fraud.sum()),
    }
    return out_banks, meta_info


def assign_product_cd_banks(product_cd: pd.Series) -> tuple[np.ndarray, dict[str, Any]]:
    """Map the 5 ProductCD values (W, C, H, R, S) directly to banks 0..4."""
    vals = product_cd.fillna("W").astype(str).to_numpy()
    out = np.array([PRODUCT_CD_TO_BANK.get(v, 0) for v in vals], dtype=np.int8)
    return out, {"scheme": "product_cd_feature_skew", "mapping": PRODUCT_CD_TO_BANK}


def fedprox_penalty(
    model: nn.Module,
    global_params: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Compute sum(||w - w_global||^2) across all trainable model parameters."""
    pen = None
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        diff = param - global_params[name]
        term = torch.sum(diff * diff)
        pen = term if pen is None else (pen + term)
    return pen if pen is not None else torch.tensor(0.0, device=next(model.parameters()).device)


def client_train_local_fedprox(
    global_state: dict[str, torch.Tensor],
    client: BankClientData,
    model_factory: Any,
    local_epochs: int,
    global_pos_weight: float,
    mu: float = 0.0,
    lr: float = LR,
    weight_decay: float = WEIGHT_DECAY,
    batch_size: int = BATCH_SIZE,
    grad_clip: float = GRAD_CLIP,
    round_seed: int = 42,
    use_amp: bool = True,
    device: torch.device | None = None,
) -> ClientUpdate:
    """Train one client locally with optional FedProx proximal term (mu/2)||w - w_global||^2."""
    dev = client.x_num.device if device is None else device
    amp_enabled = bool(use_amp and dev.type == "cuda")

    model = model_factory().to(dev)
    model.load_state_dict({k: v.to(dev) for k, v in global_state.items()})
    model.train()

    global_params = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([global_pos_weight], dtype=torch.float32, device=dev)
    )
    gen = torch.Generator(device=dev).manual_seed(int(round_seed))

    n_tr = len(client.tr_idx_t)
    total_loss = 0.0
    n_seen = 0

    for _ in range(local_epochs):
        perm = torch.randperm(n_tr, generator=gen, device=dev)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            b_nodes = client.tr_idx_t[idx]
            in_nodes, blocks = client.sampler.sample_blocks(b_nodes)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                logits = model(client.x_num[in_nodes], client.x_cat[in_nodes], blocks)
                loss = criterion(logits, client.y_tr_t[idx])
                if mu > 0.0:
                    loss = loss + 0.5 * mu * fedprox_penalty(model, global_params)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

            bs = len(b_nodes)
            total_loss += float(loss.item()) * bs
            n_seen += bs

    local_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    delta_norm = compute_state_delta_norm(local_state_cpu, global_state)
    return ClientUpdate(
        bank_id=client.bank_id,
        n_samples=client.n_train,
        state_dict=local_state_cpu,
        delta_l2_norm=delta_norm,
        mean_loss=total_loss / max(n_seen, 1),
    )


def _run_fed_loop(
    clients: list[BankClientData],
    pooled_eval: dict[str, Any],
    vocab_sizes: list[int],
    num_features: int,
    seed: int,
    local_epochs: int = 1,
    mu: float = 0.0,
    max_rounds: int = MAX_ROUNDS,
    patience: int = PATIENCE,
    tag: str = "",
) -> dict[str, Any]:
    _set_seed(seed)
    device = pooled_eval["x_num"].device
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
    if use_amp:
        torch.cuda.reset_peak_memory_stats(device)

    best_pr = -1.0
    best_round = 0
    best_metrics: dict[str, float] = {}
    best_per_bank_pr: dict[int, float] = {}
    no_improve = 0
    round_times: list[float] = []

    for rnd in range(1, max_rounds + 1):
        t0 = time.perf_counter()
        updates = []
        for client in clients:
            round_seed = seed * 10000 + rnd * 100 + client.bank_id
            upd = client_train_local_fedprox(
                global_state=global_state,
                client=client,
                model_factory=_make_model,
                local_epochs=local_epochs,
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

        pooled_m, per_bank_pr = evaluate_pooled_and_per_bank(
            global_model,
            pooled_eval["sampler"],
            pooled_eval["x_num"],
            pooled_eval["x_cat"],
            pooled_eval["va_idx_t"],
            pooled_eval["y_va_np"],
            pooled_eval["va_bank_ids"],
            batch_size=2048,
            use_amp=use_amp,
        )
        if use_amp:
            torch.cuda.synchronize(device)
        sec = time.perf_counter() - t0
        round_times.append(sec)

        if rnd <= 2 or rnd % 5 == 0 or pooled_m["pr_auc"] > best_pr:
            print(
                f"  [{tag} s={seed} r={rnd:02d}] PR={pooled_m['pr_auc']:.4f} "
                f"ROC={pooled_m['roc_auc']:.4f} Rec@1%={pooled_m['recall_at_1pct_fpr']:.4f} sec={sec:.2f}",
                flush=True,
            )

        if pooled_m["pr_auc"] > best_pr + 1e-5:
            best_pr = float(pooled_m["pr_auc"])
            best_round = rnd
            best_metrics = pooled_m
            best_per_bank_pr = per_bank_pr
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    return {
        "seed": int(seed),
        "mu": float(mu),
        "global_pos_weight": float(global_pw),
        "best_round": int(best_round),
        "rounds_run": int(len(round_times)),
        "best_metrics": best_metrics,
        "best_per_bank_pr": best_per_bank_pr,
        "mean_sec_per_round": float(np.mean(round_times)),
        "peak_gpu_mb": float(torch.cuda.max_memory_allocated(device) / (1024**2)) if use_amp else 0.0,
        "peak_ram_mb": _get_peak_rss_mb(),
    }


def run_p4_noniid(save_outputs: bool = True) -> dict[str, Any]:
    """Run P4: strong label-skew and feature-skew splits with federated medians, FedAvg, local-only, and conditional FedProx."""
    cfg = load_config()
    interim_dir = resolve_path(cfg["paths"]["interim_dir"])
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    art_dir = resolve_path(cfg["paths"]["artifacts_dir"])
    fed_proc_dir = proc_dir / "v1_fed"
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

    # Reference mild bank_id numbers from P2/P3.
    p2_df = pd.read_csv(fed_rep_dir / "p2_summary.csv")
    p3_df = pd.read_csv(fed_rep_dir / "p3_fedavg_summary.csv")
    cent_pr = float(p2_df[(p2_df["setting"] == "centralized") & (p2_df["model"] == "CausalGAT")]["pooled_pr_auc_mean"].iloc[0])
    mild_local_pr = float(p2_df[(p2_df["setting"] == "local_only_mean_over_banks") & (p2_df["model"] == "CausalGAT")]["pooled_pr_auc_mean"].iloc[0])
    mild_fedavg_pr = float(p3_df[p3_df["setting"] == "FedAvg_E1"]["pooled_val_pr_auc_mean"].iloc[0])

    # Load raw merged table once for split creation and federated median recomputation.
    df_raw = pd.read_parquet(interim_dir / "merged_split.parquet")
    assert meta["TransactionID"].equals(df_raw["TransactionID"])
    df_eng, _ = compute_engineered_features(df_raw)
    df_clean = apply_clean_spec(df_eng, pooled_trans["clean_spec"])
    dropped_v = pooled_trans["v_pruning"]["dropped_v_cols"]
    if dropped_v:
        df_clean = df_clean.drop(columns=dropped_v)

    g_v1 = np.load(proc_dir / "graph_v1.npz")
    nbr_v1, et_v1, mk_v1, dt_v1 = g_v1["nbr"], g_v1["etype"], g_v1["mask"], g_v1["log_dt"]

    # Build the 3 strong split assignments (card1 train-only Dirichlet 1.0/0.3, ProductCD).
    y_train_only = np.where(tr_mask, y_all, -1)
    card1_arr = df_raw["card1"].to_numpy(dtype=np.float64)
    tx_ids = meta["TransactionID"].to_numpy(dtype=np.int64)

    banks_dir10, meta_dir10 = assign_card_dirichlet_banks(card1_arr, tx_ids, splits, y_train_only, alpha=1.0, seed=42)
    banks_dir03, meta_dir03 = assign_card_dirichlet_banks(card1_arr, tx_ids, splits, y_train_only, alpha=0.3, seed=42)
    banks_prod, meta_prod = assign_product_cd_banks(df_raw["ProductCD"])

    split_specs = [
        ("label_dirichlet_a1.0", banks_dir10, meta_dir10),
        ("label_dirichlet_a0.3", banks_dir03, meta_dir03),
        ("feature_ProductCD", banks_prod, meta_prod),
    ]

    pooled_medians = {k: float(v) for k, v in pooled_trans["numeric_transforms"]["medians"].items()}
    pooled_log1p = set(pooled_trans["numeric_transforms"]["log1p_cols"])

    bank_stat_rows: list[dict[str, Any]] = []
    edge_loss_rows: list[dict[str, Any]] = []
    fedavg_run_rows: list[dict[str, Any]] = []
    local_run_rows: list[dict[str, Any]] = []
    fedprox_run_rows: list[dict[str, Any]] = []
    split_summary_rows: list[dict[str, Any]] = []
    fed_median_diffs: dict[str, Any] = {}

    for split_name, bank_ids, split_meta in split_specs:
        print(f"\n================ P4 Split: {split_name} ================", flush=True)
        out_dir = fed_proc_dir / f"p4_{split_name}"
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1. Per-bank split stats (train & val).
        for sp in ["train", "val"]:
            sp_m = splits == sp
            for bid in range(5):
                sel = sp_m & (bank_ids == bid)
                cnt = int(sel.sum())
                fr = int(y_all[sel].sum())
                bank_stat_rows.append(
                    {
                        "split_scheme": split_name,
                        "data_split": sp,
                        "bank_id": bid,
                        "rows": cnt,
                        "fraud_count": fr,
                        "fraud_rate": float(fr / cnt) if cnt > 0 else 0.0,
                    }
                )
        tr_rates = [
            float(y_all[tr_mask & (bank_ids == b)].mean())
            for b in range(5)
        ]
        print(f"  train fraud rates by bank: {[round(r, 4) for r in tr_rates]} (range={max(tr_rates)-min(tr_rates):.4f})", flush=True)

        # 2. Edge loss per edge type + per-bank causal graphs.
        loss_df, _, loss_overall = compute_edge_loss_tables(nbr_v1, et_v1, mk_v1, bank_ids, splits)
        loss_df.insert(0, "split_scheme", split_name)
        edge_loss_rows.extend(loss_df.to_dict(orient="records"))
        print(
            f"  edge loss (all splits): {loss_overall['removed_cross_bank_edges']} / "
            f"{loss_overall['v1_total_entity_edges']} ({100*loss_overall['cross_bank_loss_share']:.2f}%)",
            flush=True,
        )

        dts = meta["TransactionDT"].to_numpy(dtype=np.int64)
        for bid in range(5):
            bg = filter_graph_for_bank(nbr_v1, et_v1, mk_v1, dt_v1, bank_ids, bid)
            gids = bg["global_node_ids"]
            non_self = bg["mask"][:, 1:]
            dst_l, slot_c = np.nonzero(non_self)
            src_l = bg["nbr"][dst_l, 1 + slot_c]
            assert np.all(bank_ids[gids[src_l]] == bid)
            assert np.all(dts[gids[src_l]] < dts[gids[dst_l]])
            np.savez(out_dir / f"graph_bank_{bid}.npz", **bg)

        # 3. Recompute federated preprocessing (weighted medians -> skew/log1p -> mean/std) for this split.
        bank_train_dfs = [df_clean.loc[tr_mask & (bank_ids == bid)] for bid in range(5)]
        fed_enc, fed_num, _ = fit_federated_preprocessing(
            bank_train_dfs,
            skew_threshold=float(cfg["features"]["skew_threshold"]),
            z_clip=float(cfg["features"]["z_clip"]),
        )
        med_diffs = [abs(float(fed_num.medians[c]) - pooled_medians[c]) for c in pooled_medians]
        fed_median_diffs[split_name] = {
            "n_medians_changed": int(sum(1 for d in med_diffs if d > 1e-12)),
            "max_median_abs_diff": float(max(med_diffs)),
            "log1p_symmetric_diff": sorted(list(pooled_log1p ^ set(fed_num.log1p_cols))),
        }
        print(f"  recomputed fed medians: {fed_median_diffs[split_name]}", flush=True)

        # Transform train+val rows ONLY with this split's combined federated params.
        df_tv = df_clean.iloc[:n_tv]
        bank_ids_tv = bank_ids[:n_tv]
        y_tv = y_all[:n_tv]
        X_num_tv, X_cat_tv = apply_federated_transforms_per_bank(
            df_tv, bank_ids_tv, fed_enc, fed_num, num_order, cat_order
        )
        vocab_sizes = [fed_enc.vocab_sizes[c] for c in cat_order]

        pooled_eval = {
            "x_num": torch.from_numpy(np.ascontiguousarray(X_num_tv, dtype=np.float32)).to(device),
            "x_cat": torch.from_numpy(np.ascontiguousarray(X_cat_tv, dtype=np.int64)).to(device),
            "va_idx_t": torch.from_numpy(va_idx_all).to(device),
            "y_va_np": y_tv[va_idx_all],
            "va_bank_ids": bank_ids_tv[va_idx_all],
            "sampler": CausalNeighborSampler(
                torch.from_numpy(np.ascontiguousarray(nbr_v1[:n_tv], dtype=np.int64)).to(device),
                torch.from_numpy(np.ascontiguousarray(et_v1[:n_tv], dtype=np.int64)).to(device),
                torch.from_numpy(np.ascontiguousarray(mk_v1[:n_tv], dtype=bool)).to(device),
                torch.from_numpy(np.ascontiguousarray(dt_v1[:n_tv], dtype=np.float32)).to(device),
                fanouts=FANOUTS,
            ),
        }

        clients = [
            load_bank_client_data(
                bid, X_num_tv, X_cat_tv, y_tv, splits_tv,
                out_dir / f"graph_bank_{bid}.npz", n_tv, device, FANOUTS,
            )
            for bid in range(5)
        ]

        # 4. Run Local-only CausalGAT (5 banks x 3 seeds, early stop on own val).
        print(f"  Running local-only CausalGAT on {split_name}...", flush=True)
        cur_local_rows = []
        for bid in range(5):
            bg = np.load(out_dir / f"graph_bank_{bid}.npz")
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
                    eval_pooled_data=pooled_eval,
                    save_ckpt_path=None,
                    tag=f"P4-LOC-{split_name}-B{bid}",
                )
                lrow = {
                    "split_scheme": split_name,
                    "bank_id": bid,
                    "seed": seed,
                    "own_val_pr_auc": float(res["own_metrics"]["pr_auc"]),
                    "pooled_val_pr_auc": float(res["pooled_metrics"]["pr_auc"]),
                    "pooled_val_roc_auc": float(res["pooled_metrics"]["roc_auc"]),
                    "pooled_val_rec1fpr": float(res["pooled_metrics"]["recall_at_1pct_fpr"]),
                }
                cur_local_rows.append(lrow)
                local_run_rows.append(lrow)

        loc_by_seed = pd.DataFrame(cur_local_rows).groupby("seed")["pooled_val_pr_auc"].mean()
        loc_pr_mean = float(loc_by_seed.mean())
        loc_pr_std = float(loc_by_seed.std(ddof=1))

        # 5. Run FedAvg E=1 (3 seeds).
        print(f"  Running FedAvg E=1 on {split_name}...", flush=True)
        cur_fed_rows = []
        for seed in SEEDS:
            res = _run_fed_loop(
                clients, pooled_eval, vocab_sizes, len(num_order), seed,
                local_epochs=1, mu=0.0, max_rounds=MAX_ROUNDS, patience=PATIENCE,
                tag=f"P4-FA-{split_name}",
            )
            frow = {
                "split_scheme": split_name,
                "method": "FedAvg_E1",
                "mu": 0.0,
                "seed": seed,
                "best_round": res["best_round"],
                "rounds_run": res["rounds_run"],
                "pooled_val_pr_auc": float(res["best_metrics"]["pr_auc"]),
                "pooled_val_roc_auc": float(res["best_metrics"]["roc_auc"]),
                "pooled_val_rec1fpr": float(res["best_metrics"]["recall_at_1pct_fpr"]),
                "mean_sec_per_round": res["mean_sec_per_round"],
                "peak_gpu_mb": res["peak_gpu_mb"],
                "peak_ram_mb": res["peak_ram_mb"],
            }
            cur_fed_rows.append(frow)
            fedavg_run_rows.append(frow)

        f_df = pd.DataFrame(cur_fed_rows)
        fa_pr_m = float(f_df["pooled_val_pr_auc"].mean())
        fa_pr_s = float(f_df["pooled_val_pr_auc"].std(ddof=1))
        fa_roc_m = float(f_df["pooled_val_roc_auc"].mean())
        fa_rec_m = float(f_df["pooled_val_rec1fpr"].mean())
        drop_vs_mild = mild_fedavg_pr - fa_pr_m

        # 6. Conditional FedProx if FedAvg drops > 0.02 PR-AUC vs mild bank_id FedAvg E=1.
        fedprox_triggered = bool(drop_vs_mild > FEDPROX_DROP_THRESHOLD)
        fp_results: dict[str, Any] = {}
        if fedprox_triggered:
            print(f"  !! Drop vs mild FedAvg = {drop_vs_mild:.4f} > 0.02 -> triggering FedProx {FEDPROX_MUS}", flush=True)
            for mu in FEDPROX_MUS:
                mu_rows = []
                for seed in SEEDS:
                    res = _run_fed_loop(
                        clients, pooled_eval, vocab_sizes, len(num_order), seed,
                        local_epochs=1, mu=mu, max_rounds=MAX_ROUNDS, patience=PATIENCE,
                        tag=f"P4-FP-{split_name}-mu{mu}",
                    )
                    pr_row = {
                        "split_scheme": split_name,
                        "method": f"FedProx_mu{mu}",
                        "mu": mu,
                        "seed": seed,
                        "best_round": res["best_round"],
                        "rounds_run": res["rounds_run"],
                        "pooled_val_pr_auc": float(res["best_metrics"]["pr_auc"]),
                        "pooled_val_roc_auc": float(res["best_metrics"]["roc_auc"]),
                        "pooled_val_rec1fpr": float(res["best_metrics"]["recall_at_1pct_fpr"]),
                        "mean_sec_per_round": res["mean_sec_per_round"],
                    }
                    mu_rows.append(pr_row)
                    fedprox_run_rows.append(pr_row)
                mdf = pd.DataFrame(mu_rows)
                fp_results[f"mu_{mu}"] = {
                    "pr_auc_mean": float(mdf["pooled_val_pr_auc"].mean()),
                    "pr_auc_std": float(mdf["pooled_val_pr_auc"].std(ddof=1)),
                    "roc_auc_mean": float(mdf["pooled_val_roc_auc"].mean()),
                    "rec1fpr_mean": float(mdf["pooled_val_rec1fpr"].mean()),
                }

        split_summary_rows.append(
            {
                "split_scheme": split_name,
                "train_fraud_rate_min": float(min(tr_rates)),
                "train_fraud_rate_max": float(max(tr_rates)),
                "cross_bank_edge_loss_share": float(loss_overall["cross_bank_loss_share"]),
                "fedavg_e1_pr_auc_mean": fa_pr_m,
                "fedavg_e1_pr_auc_std": fa_pr_s,
                "fedavg_e1_roc_auc_mean": fa_roc_m,
                "fedavg_e1_rec1fpr_mean": fa_rec_m,
                "local_only_pooled_pr_auc_mean": loc_pr_mean,
                "local_only_pooled_pr_auc_std": loc_pr_std,
                "centralized_pr_auc_ref": cent_pr,
                "drop_vs_mild_fedavg": float(drop_vs_mild),
                "fedprox_triggered": fedprox_triggered,
                "fedprox_results_json": json.dumps(fp_results) if fp_results else "",
                "split_meta": json.dumps(split_meta),
            }
        )

        # Save incremental CSVs after every split finishes so progress is never lost.
        if save_outputs:
            fed_rep_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(bank_stat_rows).to_csv(fed_rep_dir / "p4_bank_split_stats.csv", index=False)
            pd.DataFrame(edge_loss_rows).to_csv(fed_rep_dir / "p4_edge_loss_by_type.csv", index=False)
            pd.DataFrame(fedavg_run_rows).to_csv(fed_rep_dir / "p4_fedavg_runs.csv", index=False)
            pd.DataFrame(local_run_rows).to_csv(fed_rep_dir / "p4_local_only_runs.csv", index=False)
            if fedprox_run_rows:
                pd.DataFrame(fedprox_run_rows).to_csv(fed_rep_dir / "p4_fedprox_runs.csv", index=False)
            pd.DataFrame(split_summary_rows).to_csv(fed_rep_dir / "p4_summary.csv", index=False)

    # Prepend mild bank_id reference row in final JSON summary.
    payload = {
        "mild_reference": {
            "split_scheme": "mild_bank_id",
            "centralized_pr_auc_mean": cent_pr,
            "local_only_pooled_pr_auc_mean": mild_local_pr,
            "fedavg_e1_pr_auc_mean": mild_fedavg_pr,
            "cross_bank_edge_loss_share": 0.0,
        },
        "fedprox_drop_threshold": FEDPROX_DROP_THRESHOLD,
        "fed_median_diffs_vs_pooled_v1": fed_median_diffs,
        "strong_splits": split_summary_rows,
    }
    if save_outputs:
        (fed_rep_dir / "p4_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== P4 Non-IID Summary ===")
    print(pd.DataFrame(split_summary_rows).drop(columns=["split_meta"]).to_string(index=False))
    return payload


if __name__ == "__main__":
    run_p4_noniid(save_outputs=True)
