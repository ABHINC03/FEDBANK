"""Improve P4 Iteration 2: Properly regularized root warm-start + matched clip C for head-only DP.

Why this module exists:
- P4 Iteration 1 proved low-dimensional DP (`head`, d=129) preserves **91.4%**
  of its non-DP ceiling at `eps_central = 7.08` (`0.2146` vs `0.2348`, vs
  `0.0413` for full `445,717`-param warm-started CausalGAT!).
- Why was the ceiling only `0.2348`? Because `root_only_warm` (`12` epochs on
  `2,000` rows, `lr=1e-3`) under/over-fit badly (`ROC 0.421–0.632`).
- Tests properly regularized public/server root pretraining (`2,000` and `5,000`
  latest train rows, excluded from client training, `eps=0` bank cost) with
  **matched clip `C=0.15`** on `head` (`d=129`) and `T=10` (`eps_central <= 15`).
  Zero `test`/`monitor` access, `src/model.py` unmodified.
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

from src.fed_client import compute_global_pos_weight
from src.fed_dp import DELTA, NUM_BANKS, rdp_epsilon_gaussian
from src.fed_server import D_MODEL, DROPOUT, FANOUTS, GRAD_CLIP, N_ETYPES, N_HEADS, N_LAYERS, SEEDS, evaluate_pooled_and_per_bank, fedavg_aggregate
from src.fltrust import _load_bank_client_excluding_root
from src.io import load_config, resolve_path
from src.model import CausalGAT
from src.p4_gnn_dp import _client_train_subset, _set_seed, clip_and_noise_subset, get_trainable_keys
from src.sampler import CausalNeighborSampler


def _pretrain_root_reg(
    model: CausalGAT,
    sampler: CausalNeighborSampler,
    x_num_t: torch.Tensor,
    x_cat_t: torch.Tensor,
    root_idx_t: torch.Tensor,
    root_y_t: torch.Tensor,
    pos_weight: float,
    epochs: int,
    lr: float,
    wd: float,
    seed: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Regularized server root pretraining (splits root internally 80/20 for root-only ES)."""
    model = model.to(device)
    n_r = len(root_idx_t)
    cut = int(0.8 * n_r)
    r_tr_idx, r_tr_y = root_idx_t[:cut], root_y_t[:cut]
    r_va_idx, r_va_y = root_idx_t[cut:], root_y_t[cut:].cpu().numpy()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device))
    gen = torch.Generator(device=device).manual_seed(int(seed))

    best_loss = math.inf
    best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(r_tr_idx), generator=gen, device=device)
        for start in range(0, len(r_tr_idx), 256):
            idx = perm[start : start + 256]
            in_nodes, blocks = sampler.sample_blocks(r_tr_idx[idx])
            opt.zero_grad(set_to_none=True)
            logits = model(x_num_t[in_nodes], x_cat_t[in_nodes], blocks)
            loss = crit(logits, r_tr_y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()

        model.eval()
        with torch.no_grad():
            in_v, blk_v = sampler.sample_blocks(r_va_idx)
            lv = model(x_num_t[in_v], x_cat_t[in_v], blk_v)
            vloss = float(crit(lv, torch.from_numpy(r_va_y).to(device)).item())
        if vloss < best_loss:
            best_loss = vloss
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return best_st


def run_p4_iter2() -> None:
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    fed_proc_dir = proc_dir / "v1_fed"
    fed_art_dir = resolve_path(cfg["paths"]["artifacts_dir"]) / "v1_fed"
    out_dir = resolve_path(cfg["paths"]["reports_dir"]) / "improve_p4"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    meta = pd.read_parquet(proc_dir / "meta.parquet")
    feat_info = json.loads((fed_art_dir / "features.json").read_text(encoding="utf-8"))
    vocab_info = json.loads((fed_art_dir / "vocab.json").read_text(encoding="utf-8"))
    vocab_sizes = [vocab_info["vocab_sizes"][c] for c in feat_info["cat_features"]]

    splits = meta["split"].to_numpy(dtype=str)
    tr_idx_all = np.flatnonzero(splits == "train")
    va_idx_all = np.flatnonzero(splits == "val")
    n_tv = int(va_idx_all.max()) + 1
    assert np.all(splits[:n_tv] != "test") and np.all(splits[:n_tv] != "monitor")
    splits_tv = splits[:n_tv]

    X_num_tv = np.load(fed_proc_dir / "X_num.npy")[:n_tv]
    X_cat_tv = np.load(fed_proc_dir / "X_cat.npy")[:n_tv]
    y_tv = np.load(fed_proc_dir / "y.npy")[:n_tv]
    va_banks = meta["bank_id"].to_numpy(dtype=np.int8)[va_idx_all]
    y_va_np = y_tv[va_idx_all]

    g_v1 = np.load(proc_dir / "graph_v1.npz")
    x_num_t = torch.from_numpy(np.ascontiguousarray(X_num_tv, dtype=np.float32)).to(device)
    x_cat_t = torch.from_numpy(np.ascontiguousarray(X_cat_tv, dtype=np.int64)).to(device)
    pooled_sampler = CausalNeighborSampler(
        torch.from_numpy(np.ascontiguousarray(g_v1["nbr"][:n_tv], dtype=np.int64)).to(device),
        torch.from_numpy(np.ascontiguousarray(g_v1["etype"][:n_tv], dtype=np.int64)).to(device),
        torch.from_numpy(np.ascontiguousarray(g_v1["mask"][:n_tv], dtype=bool)).to(device),
        torch.from_numpy(np.ascontiguousarray(g_v1["log_dt"][:n_tv], dtype=np.float32)).to(device),
        fanouts=FANOUTS,
    )
    va_idx_t = torch.from_numpy(va_idx_all).to(device)

    def _make_model() -> CausalGAT:
        return CausalGAT(int(X_num_tv.shape[1]), vocab_sizes, D_MODEL, N_LAYERS, N_HEADS, N_ETYPES, DROPOUT)

    rows: list[dict[str, Any]] = []
    for root_size in (2000, 5000):
        root_idx = tr_idx_all[-root_size:]
        r_set = set(int(i) for i in root_idx.tolist())
        clients = [
            _load_bank_client_excluding_root(
                bid, X_num_tv, X_cat_tv, y_tv, splits_tv,
                fed_proc_dir / f"graph_bank_{bid}.npz", n_tv, r_set, device,
            )
            for bid in range(NUM_BANKS)
        ]
        global_pw, _, _ = compute_global_pos_weight(clients)
        root_idx_t = torch.from_numpy(root_idx).to(device)
        root_y_t = torch.from_numpy(np.ascontiguousarray(y_tv[root_idx], dtype=np.float32)).to(device)

        print(f"\n=== Public Root Pretrain (n={root_size}, frauds={int(y_tv[root_idx].sum())}, eps=0) ===", flush=True)
        warm: dict[int, dict[str, torch.Tensor]] = {}
        for seed in SEEDS:
            _set_seed(seed)
            m = _make_model()
            ws = _pretrain_root_reg(m, pooled_sampler, x_num_t, x_cat_t, root_idx_t, root_y_t, global_pw, epochs=25, lr=5e-4, wd=1e-2, seed=seed, device=device)
            warm[seed] = ws
            m.load_state_dict({k: v.to(device) for k, v in ws.items()})
            pm, _ = evaluate_pooled_and_per_bank(m, pooled_sampler, x_num_t, x_cat_t, va_idx_t, y_va_np, va_banks, batch_size=2048, use_amp=False)
            print(f"  [warm_{root_size} s={seed}] PR={pm['pr_auc']:.4f} ROC={pm['roc_auc']:.4f} Rec@1%={pm['recall_at_1pct_fpr']:.4f}", flush=True)
            rows.append({
                "root_size": root_size, "mode": "root_only_warm", "d": 0, "rounds": 0, "sigma": 0.0,
                "clip_c": 0.0, "eps_central": 0.0, "eps_local": 0.0, "seed": seed,
                "val_pr_auc": float(pm["pr_auc"]), "val_roc_auc": float(pm["roc_auc"]), "val_rec1fpr": float(pm["recall_at_1pct_fpr"]),
            })

        # Private head-only DP-FedAvg (d=129) + full-model control on root_size=5000.
        dp_specs = [( "head", 10, 0.15, 0.0, 2e-3), ("head", 10, 0.15, 0.7, 2e-3), ("head", 10, 0.15, 1.0, 2e-3), ("head", 10, 0.15, 2.0, 2e-3)]
        if root_size == 5000:
            dp_specs.append(("full", 10, 4.5, 1.0, 1e-3))

        for mode, T, clip_c, sigma, lr_loc in dp_specs:
            t_keys = get_trainable_keys(warm[SEEDS[0]], mode)
            d_tr = sum(int(warm[SEEDS[0]][k].numel()) for k in t_keys)
            eps_local, _ = rdp_epsilon_gaussian(sigma, T, DELTA)
            eps_central, _ = rdp_epsilon_gaussian(sigma * math.sqrt(NUM_BANKS), T, DELTA)
            for seed in SEEDS:
                _set_seed(seed)
                g_state = {k: v.clone() for k, v in warm[seed].items()}
                gm = _make_model().to(device)
                for rnd in range(1, T + 1):
                    noisy = []
                    for c in clients:
                        rs = seed * 10000 + rnd * 100 + c.bank_id
                        ls = _client_train_subset(g_state, c, _make_model, t_keys, global_pw, lr_loc, rs, device)
                        ns, _ = clip_and_noise_subset(g_state, ls, t_keys, clip_c, sigma, rs + 9001)
                        noisy.append(ns)
                    g_state = fedavg_aggregate(noisy, [1.0] * NUM_BANKS)
                gm.load_state_dict({k: v.to(device) for k, v in g_state.items()})
                try:
                    pm, _ = evaluate_pooled_and_per_bank(gm, pooled_sampler, x_num_t, x_cat_t, va_idx_t, y_va_np, va_banks, batch_size=2048, use_amp=False)
                except ValueError:
                    pm = {"pr_auc": float("nan"), "roc_auc": float("nan"), "recall_at_1pct_fpr": float("nan")}
                print(
                    f"  [r={root_size} {mode} σ={sigma} eps_c={eps_central:.2f} s={seed}] "
                    f"PR={pm['pr_auc']:.4f} ROC={pm['roc_auc']:.4f} Rec@1%={pm['recall_at_1pct_fpr']:.4f}",
                    flush=True,
                )
                rows.append({
                    "root_size": root_size, "mode": mode, "d": d_tr, "rounds": T, "sigma": sigma,
                    "clip_c": clip_c, "eps_central": eps_central, "eps_local": eps_local, "seed": seed,
                    "val_pr_auc": float(pm["pr_auc"]), "val_roc_auc": float(pm["roc_auc"]), "val_rec1fpr": float(pm["recall_at_1pct_fpr"]),
                })

    df = pd.DataFrame(rows)
    sm = (
        df.groupby(["root_size", "mode", "d", "rounds", "sigma", "clip_c", "eps_central", "eps_local"], sort=False)
        .agg(val_pr_mean=("val_pr_auc", "mean"), val_pr_std=("val_pr_auc", "std"), val_roc_mean=("val_roc_auc", "mean"), val_rec1_mean=("val_rec1fpr", "mean"))
        .reset_index()
    )
    df.to_csv(out_dir / "p4_iter2_runs.csv", index=False)
    sm.to_csv(out_dir / "p4_iter2_summary.csv", index=False)
    print("\n=== Improve P4 Iteration 2 Summary ===")
    print(sm.to_string(index=False))


if __name__ == "__main__":
    run_p4_iter2()
