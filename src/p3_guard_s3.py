"""Improve P3 Iteration 3: Guarded FLTrust at stable `step_scale=3.0` (fixed T=30, 3 seeds).

Why this module exists:
- Iteration 2 showed `reject_mult=3.0` completely stopped `adaptive_orth_k2`
  (`0.4248 -> 0.4942`, malicious trust `0.2500 -> 0.0361`), but `step_scale=5.0`
  overshot on `label_flip k=2` seed 42 (`0.0273`, while seeds 43/44 hit `0.5034/0.5017`)
  and had higher clean std (`0.0118` vs `0.0043` at `step_scale=3.0`).
- Verifies `reject_mult=3.0` at the stable `step_scale=3.0` (`latest` root,
  fixed `T=30`, no clean-`val` ES) on `adaptive_orth_k2` and `label_flip_k2`
  (plus `honest` already measured at `0.5072 ± 0.0043` and `sign_flip_k2` `0.4799`).
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.fed_client import compute_global_pos_weight
from src.fed_server import D_MODEL, DROPOUT, FANOUTS, N_ETYPES, N_HEADS, N_LAYERS, SEEDS, evaluate_pooled_and_per_bank
from src.fltrust import ROOT_SIZE, _client_train_step_with_optional_flip, _load_bank_client_excluding_root, compute_root_update
from src.io import load_config, resolve_path
from src.model import CausalGAT
from src.p3_gnn_robust import FIXED_ROUNDS, NUM_BANKS, _set_seed, apply_adaptive_orth_attack
from src.p3_trustcap import fltrust_aggregate_guarded
from src.sampler import CausalNeighborSampler


def run_p3_iter3() -> None:
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    fed_proc_dir = proc_dir / "v1_fed"
    fed_art_dir = resolve_path(cfg["paths"]["artifacts_dir"]) / "v1_fed"
    out_dir = resolve_path(cfg["paths"]["reports_dir"]) / "improve_p3"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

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

    root_idx = tr_idx_all[-ROOT_SIZE:]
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

    def _make_model() -> CausalGAT:
        return CausalGAT(int(X_num_tv.shape[1]), vocab_sizes, D_MODEL, N_LAYERS, N_HEADS, N_ETYPES, DROPOUT)

    rows: list[dict[str, Any]] = []
    for label, attack in [("guard_s3.0_adaptive_orth_k2", "adaptive_orth"), ("guard_s3.0_label_flip_k2", "label_flip")]:
        mal_set = {0, 1}
        print(f"\n--- {label} (step_scale=3.0, reject_mult=3.0, fixed T={FIXED_ROUNDS}) ---", flush=True)
        for seed in SEEDS:
            _set_seed(seed)
            gm = _make_model().to(device)
            g_state = {k: v.detach().cpu().clone() for k, v in gm.state_dict().items()}
            t_hon, t_mal = [], []
            t0 = time.perf_counter()
            for rnd in range(1, FIXED_ROUNDS + 1):
                root_state = compute_root_update(
                    global_state=g_state, model_factory=_make_model,
                    root_x_num=x_num_t, root_x_cat=x_cat_t, root_y_t=root_y_t,
                    root_idx_t=root_idx_t, root_sampler=pooled_sampler,
                    global_pos_weight=global_pw, use_amp=use_amp, device=device,
                )
                c_states = []
                for c in clients:
                    is_mal = c.bank_id in mal_set
                    rs = seed * 10000 + rnd * 100 + c.bank_id
                    upd = _client_train_step_with_optional_flip(
                        global_state=g_state, client=c, model_factory=_make_model,
                        global_pos_weight=global_pw, flip_labels=(is_mal and attack == "label_flip"),
                        round_seed=rs, device=device,
                    )
                    st = upd.state_dict
                    if is_mal and attack == "adaptive_orth":
                        st = apply_adaptive_orth_attack(g_state, st, root_state, align_cos=0.25, rng_seed=rs + 777)
                    c_states.append(st)
                g_state, t_info = fltrust_aggregate_guarded(g_state, c_states, root_state, step_scale=3.0, reject_mult=3.0)
                for b in range(NUM_BANKS):
                    (t_mal if b in mal_set else t_hon).append(t_info["trust_scores"][b])

            gm.load_state_dict({k: v.to(device) for k, v in g_state.items()})
            pm, _ = evaluate_pooled_and_per_bank(gm, pooled_sampler, x_num_t, x_cat_t, va_idx_t, y_va_np, va_banks, batch_size=2048, use_amp=use_amp)
            print(
                f"  [{label} s={seed}] final_r={FIXED_ROUNDS} PR={pm['pr_auc']:.4f} "
                f"ROC={pm['roc_auc']:.4f} Rec@1%={pm['recall_at_1pct_fpr']:.4f} "
                f"trust_h={np.mean(t_hon):.4f} trust_m={np.mean(t_mal):.4f} time={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            rows.append({
                "config": label, "step_scale": 3.0, "reject_mult": 3.0, "attack": attack, "n_malicious": 2, "seed": seed,
                "final_pr_auc": float(pm["pr_auc"]), "final_roc_auc": float(pm["roc_auc"]),
                "final_rec1fpr": float(pm["recall_at_1pct_fpr"]),
                "trust_honest_mean": float(np.mean(t_hon)), "trust_malicious_mean": float(np.mean(t_mal)),
            })

    df = pd.DataFrame(rows)
    sm = df.groupby("config", sort=False).agg(
        final_pr_mean=("final_pr_auc", "mean"), final_pr_std=("final_pr_auc", "std"),
        final_roc_mean=("final_roc_auc", "mean"), final_rec1_mean=("final_rec1fpr", "mean"),
        trust_honest=("trust_honest_mean", "mean"), trust_malicious=("trust_malicious_mean", "mean"),
    ).reset_index()
    df.to_csv(out_dir / "p3_iter3_runs.csv", index=False)
    sm.to_csv(out_dir / "p3_iter3_summary.csv", index=False)
    print("\n=== Improve P3 Iteration 3 Summary (Guarded FLTrust, step_scale=3.0) ===")
    print(sm.to_string(index=False))


if __name__ == "__main__":
    run_p3_iter3()
