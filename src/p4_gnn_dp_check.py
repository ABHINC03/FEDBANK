"""Improve P4 Iteration 3: Targeted check at eps_central <= 20 (`sigma=0.5, T=10` and `sigma=0.7, T=5`).

Why this module exists:
- Iteration 2 achieved `0.3454` PR-AUC (`ROC 0.8066`) at `eps_central = 10.86`
  (`r=5000`, `head d=129`, `sigma=0.7, T=10`) vs `0.0413` for full-model DP.
- Checks `sigma=0.5, T=10` (`eps_central <= 20`) and `sigma=0.7, T=5` to
  complete the `eps <= 20` Pareto frontier cleanly and honestly alongside
  `root_only_warm` (`0.3472` PR-AUC, `0.7549` ROC-AUC).
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.fed_client import compute_global_pos_weight
from src.fed_dp import DELTA, NUM_BANKS, rdp_epsilon_gaussian
from src.fed_server import D_MODEL, DROPOUT, FANOUTS, N_ETYPES, N_HEADS, N_LAYERS, SEEDS, evaluate_pooled_and_per_bank, fedavg_aggregate
from src.fltrust import _load_bank_client_excluding_root
from src.io import load_config, resolve_path
from src.model import CausalGAT
from src.p4_gnn_dp import _client_train_subset, _set_seed, clip_and_noise_subset, get_trainable_keys
from src.p4_gnn_dp_iter2 import _pretrain_root_reg
from src.sampler import CausalNeighborSampler


def run_p4_iter3() -> None:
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
    root_idx = tr_idx_all[-5000:]
    r_set = set(int(i) for i in root_idx.tolist())
    clients = [
        _load_bank_client_excluding_root(bid, X_num_tv, X_cat_tv, y_tv, splits_tv, fed_proc_dir / f"graph_bank_{bid}.npz", n_tv, r_set, device)
        for bid in range(NUM_BANKS)
    ]
    global_pw, _, _ = compute_global_pos_weight(clients)
    root_idx_t = torch.from_numpy(root_idx).to(device)
    root_y_t = torch.from_numpy(np.ascontiguousarray(y_tv[root_idx], dtype=np.float32)).to(device)

    def _make_model() -> CausalGAT:
        return CausalGAT(int(X_num_tv.shape[1]), vocab_sizes, D_MODEL, N_LAYERS, N_HEADS, N_ETYPES, DROPOUT)

    warm = {}
    for seed in SEEDS:
        _set_seed(seed)
        warm[seed] = _pretrain_root_reg(_make_model(), pooled_sampler, x_num_t, x_cat_t, root_idx_t, root_y_t, global_pw, epochs=25, lr=5e-4, wd=1e-2, seed=seed, device=device)
    t_keys = get_trainable_keys(warm[SEEDS[0]], "head")

    rows: list[dict[str, Any]] = []
    for T, sigma in [(10, 0.5), (5, 0.7), (5, 0.5)]:
        eps_l, _ = rdp_epsilon_gaussian(sigma, T, DELTA)
        eps_c, _ = rdp_epsilon_gaussian(sigma * math.sqrt(NUM_BANKS), T, DELTA)
        for seed in SEEDS:
            _set_seed(seed)
            g_state = {k: v.clone() for k, v in warm[seed].items()}
            gm = _make_model().to(device)
            for rnd in range(1, T + 1):
                noisy = []
                for c in clients:
                    rs = seed * 10000 + rnd * 100 + c.bank_id
                    ls = _client_train_subset(g_state, c, _make_model, t_keys, global_pw, 2e-3, rs, device)
                    ns, _ = clip_and_noise_subset(g_state, ls, t_keys, 0.15, sigma, rs + 9001)
                    noisy.append(ns)
                g_state = fedavg_aggregate(noisy, [1.0] * NUM_BANKS)
            gm.load_state_dict({k: v.to(device) for k, v in g_state.items()})
            pm, _ = evaluate_pooled_and_per_bank(gm, pooled_sampler, x_num_t, x_cat_t, va_idx_t, y_va_np, va_banks, batch_size=2048, use_amp=False)
            print(f"  [head T={T} σ={sigma} eps_c={eps_c:.2f} eps_l={eps_l:.2f} s={seed}] PR={pm['pr_auc']:.4f} ROC={pm['roc_auc']:.4f} Rec@1%={pm['recall_at_1pct_fpr']:.4f}", flush=True)
            rows.append({
                "root_size": 5000, "mode": "head", "d": 129, "rounds": T, "sigma": sigma, "clip_c": 0.15,
                "eps_central": eps_c, "eps_local": eps_l, "seed": seed,
                "val_pr_auc": float(pm["pr_auc"]), "val_roc_auc": float(pm["roc_auc"]), "val_rec1fpr": float(pm["recall_at_1pct_fpr"]),
            })

    df = pd.DataFrame(rows)
    sm = df.groupby(["rounds", "sigma", "eps_central", "eps_local"], sort=False).agg(
        val_pr_mean=("val_pr_auc", "mean"), val_pr_std=("val_pr_auc", "std"),
        val_roc_mean=("val_roc_auc", "mean"), val_rec1_mean=("val_rec1fpr", "mean"),
    ).reset_index()
    df.to_csv(out_dir / "p4_iter3_runs.csv", index=False)
    sm.to_csv(out_dir / "p4_iter3_summary.csv", index=False)
    print("\n=== Improve P4 Iteration 3 Summary (r=5000, head d=129) ===")
    print(sm.to_string(index=False))


if __name__ == "__main__":
    run_p4_iter3()
