"""Improve P3 Iteration 2: TrustCap / Outlier-Rejected FLTrust vs adaptive attack (fixed T=30).

Why this module exists:
- P3 Iteration 1 uncovered a textbook adaptive vulnerability: `adaptive_orth_k2`
  (exact cosine `+0.25` with `root_state`) achieved `trust=0.2500` vs honest
  banks' `trust=0.0357` (~7x higher weight!), hijacking FLTrust and dropping
  PR-AUC to `0.4248 ± 0.0191` (`ROC 0.8256`).
- Meanwhile, increasing `step_scale` from `1.0 -> 3.0` lifted clean fixed-T=30
  FLTrust from `0.4938 -> 0.5072` (`+0.0265` Rec@1%FPR).
- Applies a 3-line **majority-honest median trust guard**: because the median
  trust score across `M=5` banks with `k <= 2` attackers comes from an honest
  bank, any client whose cosine is anomalously high (`> reject_mult * median`)
  is rejected (`trust = 0`), while `sign_flip` / `label_flip` stay suppressed
  at low trust (`<= 0.006`). Also tests `step_scale = 5.0` to close the clean gap.
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.fed_client import compute_global_pos_weight
from src.fed_server import (
    D_MODEL,
    DROPOUT,
    FANOUTS,
    N_ETYPES,
    N_HEADS,
    N_LAYERS,
    SEEDS,
    evaluate_pooled_and_per_bank,
)
from src.fltrust import (
    ROOT_SIZE,
    _apply_vec_to_state,
    _client_train_step_with_optional_flip,
    _float_keys,
    _load_bank_client_excluding_root,
    _state_diff_to_vec,
    apply_byzantine_attack,
    compute_root_update,
)
from src.io import load_config, resolve_path
from src.model import CausalGAT
from src.p3_gnn_robust import FIXED_ROUNDS, NUM_BANKS, _set_seed, apply_adaptive_orth_attack
from src.sampler import CausalNeighborSampler


def fltrust_aggregate_guarded(
    global_state: dict[str, torch.Tensor],
    client_states: list[dict[str, torch.Tensor]],
    root_state: dict[str, torch.Tensor],
    step_scale: float = 5.0,
    reject_mult: float = 3.0,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """FLTrust with `step_scale` and upper-tail median outlier trust rejection."""
    keys = _float_keys(global_state)
    g0 = _state_diff_to_vec(root_state, global_state, keys)
    g0_norm = float(torch.linalg.vector_norm(g0).item())
    target_norm = g0_norm * float(step_scale)

    raw_trusts: list[float] = []
    normed_updates: list[torch.Tensor] = []
    for st in client_states:
        gi = _state_diff_to_vec(st, global_state, keys)
        gi_norm = float(torch.linalg.vector_norm(gi).item())
        if gi_norm <= 1e-12 or g0_norm <= 1e-12:
            raw_trusts.append(0.0)
            normed_updates.append(torch.zeros_like(g0))
            continue
        c_val = float(torch.dot(gi, g0).item() / (gi_norm * g0_norm))
        raw_trusts.append(max(0.0, c_val))
        normed_updates.append(gi * (target_norm / gi_norm))

    med_t = float(np.median(raw_trusts))
    trusts = [
        0.0 if (med_t > 1e-6 and t > float(reject_mult) * med_t) else t
        for t in raw_trusts
    ]
    t_sum = float(sum(trusts))
    if t_sum <= 1e-12:
        agg = {k: v.detach().cpu().clone() for k, v in global_state.items()}
    else:
        g_agg = torch.zeros_like(g0)
        for tv, u in zip(trusts, normed_updates):
            if tv > 0.0:
                g_agg.add_(u, alpha=tv / t_sum)
        agg = _apply_vec_to_state(global_state, g_agg, keys)
    return agg, {"trust_scores": trusts, "raw_trusts": raw_trusts, "median_trust": med_t}


def run_p3_iter2() -> None:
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

    specs = [
        ("guard_s5.0_honest", 5.0, 3.0, "honest", []),
        ("guard_s5.0_adaptive_orth_k2", 5.0, 3.0, "adaptive_orth", [0, 1]),
        ("guard_s5.0_sign_flip_k2", 5.0, 3.0, "sign_flip_scaled", [0, 1]),
        ("guard_s5.0_label_flip_k2", 5.0, 3.0, "label_flip", [0, 1]),
    ]

    rows: list[dict[str, Any]] = []
    print(f"=== Improve P3 Iter 2: Guarded FLTrust (reject_mult=3.0, step_scale=5.0, fixed T={FIXED_ROUNDS}) ===", flush=True)
    for label, s_scale, r_mult, attack, mal_banks in specs:
        mal_set = set(mal_banks)
        print(f"\n--- {label} ---", flush=True)
        for seed in SEEDS:
            _set_seed(seed)
            gm = _make_model().to(device)
            g_state = {k: v.detach().cpu().clone() for k, v in gm.state_dict().items()}
            t_hon, t_mal = [], []
            t0 = time.perf_counter()

            for rnd in range(1, FIXED_ROUNDS + 1):
                root_state = compute_root_update(
                    global_state=g_state,
                    model_factory=_make_model,
                    root_x_num=x_num_t,
                    root_x_cat=x_cat_t,
                    root_y_t=root_y_t,
                    root_idx_t=root_idx_t,
                    root_sampler=pooled_sampler,
                    global_pos_weight=global_pw,
                    use_amp=use_amp,
                    device=device,
                )
                c_states = []
                for c in clients:
                    is_mal = c.bank_id in mal_set
                    rs = seed * 10000 + rnd * 100 + c.bank_id
                    upd = _client_train_step_with_optional_flip(
                        global_state=g_state,
                        client=c,
                        model_factory=_make_model,
                        global_pos_weight=global_pw,
                        flip_labels=(is_mal and attack == "label_flip"),
                        round_seed=rs,
                        device=device,
                    )
                    st = upd.state_dict
                    if is_mal and attack == "sign_flip_scaled":
                        st = apply_byzantine_attack(g_state, st, "sign_flip_scaled", rs + 777)
                    elif is_mal and attack == "adaptive_orth":
                        st = apply_adaptive_orth_attack(g_state, st, root_state, align_cos=0.25, rng_seed=rs + 777)
                    c_states.append(st)

                g_state, t_info = fltrust_aggregate_guarded(
                    g_state, c_states, root_state, step_scale=s_scale, reject_mult=r_mult
                )
                for b in range(NUM_BANKS):
                    if b in mal_set:
                        t_mal.append(t_info["trust_scores"][b])
                    else:
                        t_hon.append(t_info["trust_scores"][b])

            gm.load_state_dict({k: v.to(device) for k, v in g_state.items()})
            pm, _ = evaluate_pooled_and_per_bank(
                gm, pooled_sampler, x_num_t, x_cat_t, va_idx_t, y_va_np, va_banks, batch_size=2048, use_amp=use_amp,
            )
            tm_mean = float(np.mean(t_mal)) if t_mal else float("nan")
            th_mean = float(np.mean(t_hon))
            print(
                f"  [{label} s={seed}] final_r={FIXED_ROUNDS} PR={pm['pr_auc']:.4f} "
                f"ROC={pm['roc_auc']:.4f} Rec@1%={pm['recall_at_1pct_fpr']:.4f} "
                f"trust_h={th_mean:.4f} trust_m={tm_mean:.4f} time={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            rows.append({
                "config": label, "step_scale": s_scale, "reject_mult": r_mult,
                "attack": attack, "n_malicious": len(mal_banks), "seed": seed,
                "final_pr_auc": float(pm["pr_auc"]), "final_roc_auc": float(pm["roc_auc"]),
                "final_rec1fpr": float(pm["recall_at_1pct_fpr"]),
                "trust_honest_mean": th_mean, "trust_malicious_mean": tm_mean,
            })

    df = pd.DataFrame(rows)
    sm = (
        df.groupby(["config", "step_scale", "reject_mult", "attack", "n_malicious"], sort=False)
        .agg(
            final_pr_mean=("final_pr_auc", "mean"), final_pr_std=("final_pr_auc", "std"),
            final_roc_mean=("final_roc_auc", "mean"), final_rec1_mean=("final_rec1fpr", "mean"),
            trust_honest=("trust_honest_mean", "mean"), trust_malicious=("trust_malicious_mean", "mean"),
        )
        .reset_index()
    )
    df.to_csv(out_dir / "p3_iter2_runs.csv", index=False)
    sm.to_csv(out_dir / "p3_iter2_summary.csv", index=False)
    print("\n=== Improve P3 Iteration 2 Summary (Guarded FLTrust, fixed T=30) ===")
    print(sm.to_string(index=False))


if __name__ == "__main__":
    run_p3_iter2()
