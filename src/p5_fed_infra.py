"""Improve P5 (branch improve-p5-gnn-fed-infra): Federated feature selection, realistic cut split & SecAgg.

Why this module exists:
- Addresses the final three infrastructure/simulation limitations from Phase 2
  (`src/model.py`, `v1`, `graph_v1`, and `phase2-fed` untouched; `val` only,
  3 seeds, zero `test`/`monitor` access):
  1. **Federated feature ranking:** Replaces pooled `v1` ranking with exact
     federated class-separation scores (pooled Cohen's |d| reconstructed purely
     from per-bank `(count, sum, sum_sq)` per class — zero raw rows shared!).
     Compares CausalGAT val PR-AUC using federated-selected vs `v1-fed` features.
  2. **Realistic cross-bank cut-graph split (`hash(card2)`):** Unlike `card1`
     hash (`0.0%` edge loss), hashing `card2` (issuer BIN/bank proxy) cuts real
     cross-bank edges across `uid`, `card1_addr1`, and `pemail_addr1_card1`.
     Reports per-edge-type loss and runs 3-seed `FedAvg E=1` on the cut graph.
  3. **Pairwise additive-masking SecAgg demo:** Simulates Bonawitz-style
     pairwise random masks (`mask_{i,j} = -mask_{j,i}`) across 5 banks on real
     CausalGAT updates, proving the masked sum equals plaintext FedAvg `< 1e-5`
     while hiding every individual client update from the server.
"""

from __future__ import annotations

import hashlib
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
    _predict_gat,
    _set_seed,
)
from src.fed_client import BankClientData, client_train_local, compute_global_pos_weight
from src.fed_p4_followup import _build_global_cut_val_graph
from src.fed_server import (
    BATCH_SIZE,
    GRAD_CLIP,
    LR,
    MAX_ROUNDS,
    PATIENCE,
    WEIGHT_DECAY,
    evaluate_pooled_and_per_bank,
    fedavg_aggregate,
)
from src.io import load_config, resolve_path
from src.metrics import evaluate_binary_predictions
from src.model import CausalGAT
from src.sampler import CausalNeighborSampler


NUM_BANKS = 5


def assign_hash_banks(series: pd.Series, n_banks: int = NUM_BANKS, salt: str = "card2_fed") -> np.ndarray:
    """Deterministically hash a column value into `n_banks` bank IDs via SHA-256."""
    out = np.zeros(len(series), dtype=np.int8)
    vals = series.astype(str).fillna("__MISSING__").to_numpy()
    cache: dict[str, int] = {}
    for i, v in enumerate(vals):
        bid = cache.get(v)
        if bid is None:
            digest = hashlib.sha256(f"{salt}:{v}".encode("utf-8")).digest()
            bid = int.from_bytes(digest[:4], "little") % int(n_banks)
            cache[v] = bid
        out[i] = bid
    return out


def federated_cohen_d_scores(
    bank_X_list: list[np.ndarray],
    bank_y_list: list[np.ndarray],
) -> np.ndarray:
    """Compute exact global |Cohen's d| per feature from per-bank class moments only."""
    d_feat = int(bank_X_list[0].shape[1])
    n0 = np.zeros(d_feat, dtype=np.float64)
    s0 = np.zeros(d_feat, dtype=np.float64)
    q0 = np.zeros(d_feat, dtype=np.float64)
    n1 = np.zeros(d_feat, dtype=np.float64)
    s1 = np.zeros(d_feat, dtype=np.float64)
    q1 = np.zeros(d_feat, dtype=np.float64)

    for Xb, yb in zip(bank_X_list, bank_y_list):
        Xf = np.asarray(Xb, dtype=np.float64)
        valid = np.isfinite(Xf)
        m0 = (yb == 0)[:, None] & valid
        m1 = (yb == 1)[:, None] & valid
        X0 = np.where(m0, Xf, 0.0)
        X1 = np.where(m1, Xf, 0.0)
        n0 += m0.sum(axis=0)
        s0 += X0.sum(axis=0)
        q0 += (X0 * X0).sum(axis=0)
        n1 += m1.sum(axis=0)
        s1 += X1.sum(axis=0)
        q1 += (X1 * X1).sum(axis=0)

    mu0 = np.divide(s0, np.maximum(n0, 1.0))
    mu1 = np.divide(s1, np.maximum(n1, 1.0))
    v0 = np.maximum(np.divide(q0, np.maximum(n0, 1.0)) - mu0 * mu0, 0.0)
    v1 = np.maximum(np.divide(q1, np.maximum(n1, 1.0)) - mu1 * mu1, 0.0)
    denom_n = np.maximum(n0 + n1 - 2.0, 1.0)
    sp = np.sqrt(np.maximum(((n0 - 1.0) * v0 + (n1 - 1.0) * v1) / denom_n, 1e-12))
    scores = np.abs(mu1 - mu0) / sp
    scores[(n0 < 2) | (n1 < 2)] = 0.0
    return scores


def secagg_masked_average(
    client_states: list[dict[str, torch.Tensor]],
    client_weights: list[float],
    seed: int = 42,
    mask_std: float = 10.0,
) -> tuple[dict[str, torch.Tensor], float, float]:
    """Simulate pairwise additive-masking SecAgg: masks cancel exactly across clients.

    Returns `(agg_state, max_abs_err_vs_plaintext, mean_masked_to_raw_norm_ratio)`.
    """
    m = len(client_states)
    assert m >= 2 and len(client_weights) == m
    tot_w = float(sum(client_weights))
    norm_w = [float(w) / tot_w for w in client_weights]
    keys = [k for k, v in client_states[0].items() if v.is_floating_point()]

    # Weighted client vectors (each client multiplies its update by norm_w[i] before masking).
    masked: list[dict[str, torch.Tensor]] = [
        {k: client_states[i][k].detach().cpu().to(torch.float64) * norm_w[i] for k in keys}
        for i in range(m)
    ]
    raw_norms = [
        math.sqrt(sum(float(torch.sum(masked[i][k] * masked[i][k]).item()) for k in keys))
        for i in range(m)
    ]

    # Pairwise antisymmetric masks: client i adds +r_{i,j}, client j adds -r_{i,j} (sum == 0).
    for i in range(m):
        for j in range(i + 1, m):
            gen = torch.Generator(device="cpu").manual_seed(int(seed * 1000 + i * 31 + j))
            for k in keys:
                r = torch.randn(masked[i][k].shape, generator=gen, dtype=torch.float64) * float(mask_std)
                masked[i][k] = masked[i][k] + r
                masked[j][k] = masked[j][k] - r

    masked_norms = [
        math.sqrt(sum(float(torch.sum(masked[i][k] * masked[i][k]).item()) for k in keys))
        for i in range(m)
    ]
    ratio = float(np.mean([mn / max(rn, 1e-12) for mn, rn in zip(masked_norms, raw_norms)]))

    plain_agg = fedavg_aggregate(client_states, client_weights)
    sec_agg: dict[str, torch.Tensor] = {}
    max_err = 0.0
    for k, ref in client_states[0].items():
        if ref.is_floating_point():
            acc = torch.zeros_like(ref, dtype=torch.float64)
            for i in range(m):
                acc.add_(masked[i][k])
            sec_t = acc.to(ref.dtype)
            err = float(torch.max(torch.abs(sec_t.double() - plain_agg[k].double())).item())
            max_err = max(max_err, err)
            sec_agg[k] = sec_t
        else:
            sec_agg[k] = ref.detach().cpu().clone()
    return sec_agg, max_err, ratio


def _edge_loss_report(
    mk_v1: np.ndarray,
    nbr_v1: np.ndarray,
    et_v1: np.ndarray,
    bank_ids: np.ndarray,
) -> list[dict[str, Any]]:
    names = {0: "uid", 1: "card1_addr1", 2: "device_id31_id33", 3: "pemail_addr1_card1"}
    dst, sc = np.nonzero(mk_v1[:, 1:])
    src = nbr_v1[dst, 1 + sc]
    et = et_v1[dst, 1 + sc]
    cut = bank_ids[src] != bank_ids[dst]
    rows = []
    for tid in (0, 1, 2, 3):
        sel = et == tid
        tot = int(sel.sum())
        rem = int((sel & cut).sum())
        rows.append({"edge_type": names[tid], "total": tot, "removed": rem, "loss_share": float(rem / tot) if tot else 0.0})
    tot_all = int(len(et))
    rem_all = int(cut.sum())
    rows.append({"edge_type": "TOTAL", "total": tot_all, "removed": rem_all, "loss_share": float(rem_all / tot_all) if tot_all else 0.0})
    return rows


def _make_gat(n_num: int, vocab_sizes: list[int]) -> CausalGAT:
    return CausalGAT(n_num, vocab_sizes, D_MODEL, N_LAYERS, N_HEADS, N_ETYPES, DROPOUT)


def run_p5_fed_infra() -> None:
    cfg = load_config()
    interim_dir = resolve_path(cfg["paths"]["interim_dir"])
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    fed_proc_dir = proc_dir / "v1_fed"
    fed_art_dir = resolve_path(cfg["paths"]["artifacts_dir"]) / "v1_fed"
    out_dir = resolve_path(cfg["paths"]["reports_dir"]) / "improve_p5"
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
    mild_b_tv = meta["bank_id"].to_numpy(dtype=np.int8)[:n_tv]
    y_va_np = y_tv[va_idx]
    va_idx_t = torch.from_numpy(va_idx).to(device)

    g_v1 = np.load(proc_dir / "graph_v1.npz")
    raw_nbr, raw_et, raw_mk, raw_dt = g_v1["nbr"], g_v1["etype"], g_v1["mask"], g_v1["log_dt"]

    # --- 1. Federated Cohen's |d| feature ranking vs v1-fed (keep top-K=66/88 numerics) ---
    print("=== P5 Step 1/3: Federated Feature Ranking (Cohen's |d| from bank moments) ===", flush=True)
    # Build bank slices of the v1-fed 88 numeric features (zero raw rows shared!).
    bank_X = [X_num_tv[(splits_tv == "train") & (mild_b_tv == b)] for b in range(NUM_BANKS)]
    bank_y = [y_tv[(splits_tv == "train") & (mild_b_tv == b)] for b in range(NUM_BANKS)]
    scores = federated_cohen_d_scores(bank_X, bank_y)
    # Keep top 80% (~70 of 88 numerics) by federated Cohen's |d| to test compact federated pruning!
    k_keep = 70
    top_idx = np.sort(np.argsort(-scores)[:k_keep])
    X_num_fed_sel = X_num_tv[:, top_idx]
    selected_names = [feat_info["num_features"][i] for i in top_idx.tolist()]
    dropped_names = [feat_info["num_features"][i] for i in range(X_num_tv.shape[1]) if i not in set(top_idx.tolist())]
    print(f"Kept {k_keep}/{X_num_tv.shape[1]} numerics via exact federated Cohen's |d| (dropped {len(dropped_names)}: {dropped_names[:6]}...)", flush=True)

    full_sampler = CausalNeighborSampler(
        torch.from_numpy(np.ascontiguousarray(raw_nbr[:n_tv], dtype=np.int64)).to(device),
        torch.from_numpy(np.ascontiguousarray(raw_et[:n_tv], dtype=np.int64)).to(device),
        torch.from_numpy(np.ascontiguousarray(raw_mk[:n_tv], dtype=bool)).to(device),
        torch.from_numpy(np.ascontiguousarray(raw_dt[:n_tv], dtype=np.float32)).to(device),
        fanouts=FANOUTS,
    )
    x_cat_t = torch.from_numpy(np.ascontiguousarray(X_cat_tv, dtype=np.int64)).to(device)
    y_tr_t = torch.from_numpy(np.ascontiguousarray(y_tv[tr_idx], dtype=np.float32)).to(device)
    tr_idx_t = torch.from_numpy(tr_idx).to(device)
    pw = float(math.sqrt((len(tr_idx) - int(y_tv[tr_idx].sum())) / max(int(y_tv[tr_idx].sum()), 1)))

    # Quick centralized CausalGAT comparison: all 88 numerics vs federated top-70 numerics (3 seeds).
    sel_rows = []
    for lbl, X_use in [("v1_fed_all88", X_num_tv), ("fed_cohen_top70", X_num_fed_sel)]:
        xn_t = torch.from_numpy(np.ascontiguousarray(X_use, dtype=np.float32)).to(device)
        for seed in SEEDS:
            _set_seed(seed)
            m = _make_gat(int(X_use.shape[1]), vocab_sizes).to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
            crit = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw], dtype=torch.float32, device=device))
            gen = torch.Generator(device=device).manual_seed(seed)
            best_pr, best_m, no_imp = -1.0, {}, 0
            for ep in range(1, 35):
                m.train()
                perm = torch.randperm(len(tr_idx_t), generator=gen, device=device)
                for start in range(0, len(tr_idx_t), BATCH_SIZE):
                    idx = perm[start : start + BATCH_SIZE]
                    in_n, blk = full_sampler.sample_blocks(tr_idx_t[idx])
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device.type, enabled=use_amp):
                        loss = crit(m(xn_t[in_n], x_cat_t[in_n], blk), y_tr_t[idx])
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(m.parameters(), GRAD_CLIP)
                    scaler.step(opt)
                    scaler.update()
                pr_m = evaluate_binary_predictions(y_va_np, _predict_gat(m, full_sampler, xn_t, x_cat_t, va_idx_t, batch_size=2048, use_amp=use_amp))
                if pr_m["pr_auc"] > best_pr + 1e-5:
                    best_pr, best_m, no_imp = float(pr_m["pr_auc"]), pr_m, 0
                else:
                    no_imp += 1
                    if no_imp >= PATIENCE:
                        break
            print(f"  [{lbl} s={seed}] PR={best_m['pr_auc']:.4f} ROC={best_m['roc_auc']:.4f} Rec@1%={best_m['recall_at_1pct_fpr']:.4f}", flush=True)
            sel_rows.append({"config": lbl, "n_num": int(X_use.shape[1]), "seed": seed, "val_pr_auc": best_m["pr_auc"], "val_roc_auc": best_m["roc_auc"], "val_rec1fpr": best_m["recall_at_1pct_fpr"]})
    sel_df = pd.DataFrame(sel_rows)
    sel_sum = sel_df.groupby(["config", "n_num"], sort=False).agg(val_pr_mean=("val_pr_auc", "mean"), val_pr_std=("val_pr_auc", "std"), val_roc_mean=("val_roc_auc", "mean"), val_rec1_mean=("val_rec1fpr", "mean")).reset_index()

    # --- 2. Realistic cross-bank cut-graph split: hash(card2) ---
    print("\n=== P5 Step 2/3: Realistic Cross-Bank Split (hash(card2), real edge loss) ===", flush=True)
    df_raw = pd.read_parquet(interim_dir / "merged_split.parquet", columns=["card2"])
    c2_banks = assign_hash_banks(df_raw["card2"], n_banks=NUM_BANKS, salt="card2_fed")
    loss_rows = _edge_loss_report(raw_mk, raw_nbr, raw_et, c2_banks)
    loss_df = pd.DataFrame(loss_rows)
    print(loss_df.to_string(index=False), flush=True)

    c2_tv = c2_banks[:n_tv]
    bank_stats = []
    for b in range(NUM_BANKS):
        tr_b = (splits_tv == "train") & (c2_tv == b)
        va_b = (splits_tv == "val") & (c2_tv == b)
        bank_stats.append({"bank_id": b, "train_rows": int(tr_b.sum()), "train_frauds": int(y_tv[tr_b].sum()), "train_fraud_rate": float(y_tv[tr_b].mean()), "val_rows": int(va_b.sum())})
    print(pd.DataFrame(bank_stats).to_string(index=False), flush=True)

    cut_nbr, cut_et, cut_mk, cut_dt = _build_global_cut_val_graph(raw_nbr, raw_et, raw_mk, raw_dt, c2_banks, n_tv)
    xn_all_t = torch.from_numpy(np.ascontiguousarray(X_num_tv, dtype=np.float32)).to(device)
    cut_sampler = CausalNeighborSampler(
        torch.from_numpy(np.ascontiguousarray(cut_nbr, dtype=np.int64)).to(device),
        torch.from_numpy(np.ascontiguousarray(cut_et, dtype=np.int64)).to(device),
        torch.from_numpy(np.ascontiguousarray(cut_mk, dtype=bool)).to(device),
        torch.from_numpy(np.ascontiguousarray(cut_dt, dtype=np.float32)).to(device),
        fanouts=FANOUTS,
    )
    c2_clients = [
        BankClientData(
            bank_id=b, x_num=xn_all_t, x_cat=x_cat_t,
            y_tr_t=torch.from_numpy(np.ascontiguousarray(y_tv[np.flatnonzero((splits_tv == "train") & (c2_tv == b))], dtype=np.float32)).to(device),
            tr_idx_t=torch.from_numpy(np.flatnonzero((splits_tv == "train") & (c2_tv == b))).to(device),
            n_train=int(((splits_tv == "train") & (c2_tv == b)).sum()),
            n_pos=int(y_tv[(splits_tv == "train") & (c2_tv == b)].sum()),
            n_neg=int(((splits_tv == "train") & (c2_tv == b)).sum() - int(y_tv[(splits_tv == "train") & (c2_tv == b)].sum())),
            sampler=cut_sampler,
        )
        for b in range(NUM_BANKS)
    ]
    c2_pw, _, _ = compute_global_pos_weight(c2_clients)
    c2_va_banks = c2_tv[va_idx]

    c2_rows = []
    secagg_check: dict[str, float] = {}
    for seed in SEEDS:
        _set_seed(seed)
        gm = _make_gat(int(X_num_tv.shape[1]), vocab_sizes).to(device)
        g_state = {k: v.detach().cpu().clone() for k, v in gm.state_dict().items()}
        best_pr, best_r, best_m, no_imp = -1.0, 0, {}, 0
        t0 = time.perf_counter()
        for rnd in range(1, MAX_ROUNDS + 1):
            c_states, c_ns = [], []
            for c in c2_clients:
                upd = client_train_local(
                    global_state=g_state, client=c,
                    model_factory=lambda: _make_gat(int(X_num_tv.shape[1]), vocab_sizes),
                    local_epochs=1, global_pos_weight=c2_pw,
                    lr=LR, weight_decay=WEIGHT_DECAY, batch_size=BATCH_SIZE,
                    grad_clip=GRAD_CLIP, round_seed=seed * 10000 + rnd * 100 + c.bank_id,
                    use_amp=use_amp, device=device,
                )
                c_states.append(upd.state_dict)
                c_ns.append(float(c.n_train))
            if seed == 42 and rnd == 1:
                # --- 3. Pairwise additive-masking SecAgg verification on REAL CausalGAT round-1 updates ---
                print("\n=== P5 Step 3/3: Pairwise Additive-Masking SecAgg Verification (Real Round 1) ===", flush=True)
                sec_state, max_err, mask_ratio = secagg_masked_average(c_states, c_ns, seed=99, mask_std=10.0)
                secagg_check = {"max_abs_err_vs_plaintext": max_err, "masked_to_raw_norm_ratio": mask_ratio}
                print(f"  SecAgg max_abs_err={max_err:.3e} (<1e-5 check), masked/raw norm ratio={mask_ratio:.1f}x", flush=True)
                assert max_err < 1e-5, f"SecAgg mismatch: {max_err}"
                g_state = sec_state
            else:
                g_state = fedavg_aggregate(c_states, c_ns)

            gm.load_state_dict({k: v.to(device) for k, v in g_state.items()})
            pm, _ = evaluate_pooled_and_per_bank(gm, cut_sampler, xn_all_t, x_cat_t, va_idx_t, y_va_np, c2_va_banks, batch_size=2048, use_amp=use_amp)
            if pm["pr_auc"] > best_pr + 1e-5:
                best_pr, best_r, best_m, no_imp = float(pm["pr_auc"]), rnd, pm, 0
            else:
                no_imp += 1
                if no_imp >= PATIENCE:
                    break
        print(f"  [FedAvg_card2_cut s={seed}] r={best_r:02d} PR={best_m['pr_auc']:.4f} ROC={best_m['roc_auc']:.4f} Rec@1%={best_m['recall_at_1pct_fpr']:.4f} time={time.perf_counter()-t0:.1f}s", flush=True)
        c2_rows.append({"split": "card2_hash_cut", "seed": seed, "best_round": best_r, "val_pr_auc": best_m["pr_auc"], "val_roc_auc": best_m["roc_auc"], "val_rec1fpr": best_m["recall_at_1pct_fpr"]})

    c2_df = pd.DataFrame(c2_rows)
    sel_df.to_csv(out_dir / "p5_fed_feat_runs.csv", index=False)
    sel_sum.to_csv(out_dir / "p5_fed_feat_summary.csv", index=False)
    loss_df.to_csv(out_dir / "p5_card2_edge_loss.csv", index=False)
    pd.DataFrame(bank_stats).to_csv(out_dir / "p5_card2_bank_stats.csv", index=False)
    c2_df.to_csv(out_dir / "p5_card2_fedavg_runs.csv", index=False)
    (out_dir / "p5_summary.json").write_text(
        json.dumps(
            {
                "fed_feature_selection": sel_sum.to_dict(orient="records"),
                "fed_feature_kept_k": k_keep,
                "fed_feature_dropped": dropped_names,
                "card2_edge_loss": loss_rows,
                "card2_fedavg_mean_pr": float(c2_df["val_pr_auc"].mean()),
                "card2_fedavg_std_pr": float(c2_df["val_pr_auc"].std(ddof=1)),
                "card2_fedavg_mean_roc": float(c2_df["val_roc_auc"].mean()),
                "card2_fedavg_mean_rec1": float(c2_df["val_rec1fpr"].mean()),
                "secagg_check": secagg_check,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== Improve P5 Summary ===")
    print(sel_sum.to_string(index=False))
    print(f"card2_hash_cut FedAvg E=1: PR={c2_df['val_pr_auc'].mean():.4f} ± {c2_df['val_pr_auc'].std(ddof=1):.4f}, ROC={c2_df['val_roc_auc'].mean():.4f}, Rec@1%={c2_df['val_rec1fpr'].mean():.4f}")
    print(f"SecAgg check: {secagg_check}")


if __name__ == "__main__":
    run_p5_fed_infra()
