"""Improve P3 (branch improve-p3-gnn-robust): Robust FLTrust for CausalGAT (fixed T=30, no clean-val ES).

Why this module exists:
- Fixes all four P5 limitations in one simple, concentric module (`src/model.py`,
  `v1`, `graph_v1`, and `phase2-fed` untouched):
  1. Closes the clean-case gap (`FLTrust 0.5004` vs `FedAvg 0.5208` last-round)
     by rescaling the aggregated trust-weighted update to `step_scale * ||g0||`
     (since one root step `||g0|| ~ 0.65` is ~7x smaller than honest bank
     updates `||gi|| ~ 4.5`).
  2. Compares the stale earliest-2,000 root set against a **fresh latest-2,000
     train root set** (still strictly removed from client training data).
  3. Tests an **FLTrust-aware adaptive attack** (`adaptive_orth_k2`): injects
     orthogonal corruption while keeping positive cosine with the honest update
     direction so it bypasses naive `ReLU(cosine)` zeroing.
  4. Eliminates clean-validation model selection bias by reporting strictly
     **fixed-round `T=30`** last-round `val` PR-AUC (zero early stopping).
"""

from __future__ import annotations

import json
import math
import time
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.fed_client import compute_global_pos_weight
from src.fed_server import (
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
from src.sampler import CausalNeighborSampler


FIXED_ROUNDS = 30
NUM_BANKS = 5


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fltrust_aggregate_scaled(
    global_state: dict[str, torch.Tensor],
    client_states: list[dict[str, torch.Tensor]],
    root_state: dict[str, torch.Tensor],
    step_scale: float = 1.0,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """FLTrust aggregation rescaling normalized updates to `step_scale * ||g0||`."""
    assert step_scale > 0.0
    keys = _float_keys(global_state)
    g0 = _state_diff_to_vec(root_state, global_state, keys)
    g0_norm = float(torch.linalg.vector_norm(g0).item())
    target_norm = g0_norm * float(step_scale)

    trusts: list[float] = []
    cosines: list[float] = []
    normed_updates: list[torch.Tensor] = []
    for st in client_states:
        gi = _state_diff_to_vec(st, global_state, keys)
        gi_norm = float(torch.linalg.vector_norm(gi).item())
        if gi_norm <= 1e-12 or g0_norm <= 1e-12:
            cosines.append(0.0)
            trusts.append(0.0)
            normed_updates.append(torch.zeros_like(g0))
            continue
        c_val = float(torch.dot(gi, g0).item() / (gi_norm * g0_norm))
        cosines.append(c_val)
        trusts.append(max(0.0, c_val))
        normed_updates.append(gi * (target_norm / gi_norm))

    t_sum = float(sum(trusts))
    if t_sum <= 1e-12:
        agg = {k: v.detach().cpu().clone() for k, v in global_state.items()}
    else:
        g_agg = torch.zeros_like(g0)
        for tv, u in zip(trusts, normed_updates):
            if tv > 0.0:
                g_agg.add_(u, alpha=tv / t_sum)
        agg = _apply_vec_to_state(global_state, g_agg, keys)
    return agg, {"g0_norm": g0_norm, "trust_scores": trusts, "cosines": cosines, "trust_sum": t_sum}


def apply_adaptive_orth_attack(
    global_state: dict[str, torch.Tensor],
    honest_state: dict[str, torch.Tensor],
    ref_state: dict[str, torch.Tensor],
    align_cos: float = 0.25,
    rng_seed: int = 42,
) -> dict[str, torch.Tensor]:
    """Adaptive FLTrust-aware attack keeping `align_cos > 0` with `ref` plus orthogonal noise.

    By preserving a small positive cosine with the reference direction, this
    update evades simple `trust == 0` filtering while maximizing orthogonal drift.
    """
    assert 0.0 < align_cos < 1.0
    keys = _float_keys(global_state)
    gh = _state_diff_to_vec(honest_state, global_state, keys)
    gr = _state_diff_to_vec(ref_state, global_state, keys)
    gh_norm = float(torch.linalg.vector_norm(gh).item())
    gr_norm = float(torch.linalg.vector_norm(gr).item())
    if gh_norm <= 1e-12 or gr_norm <= 1e-12:
        return honest_state

    u_ref = gr / gr_norm
    gen = torch.Generator(device="cpu").manual_seed(int(rng_seed))
    noise = torch.cat([torch.randn(global_state[k].shape, generator=gen, dtype=torch.float64).reshape(-1) for k in keys], dim=0)
    # Gram-Schmidt orthogonalization against u_ref.
    orth = noise - torch.dot(noise, u_ref) * u_ref
    orth_norm = float(torch.linalg.vector_norm(orth).item())
    u_orth = orth / max(orth_norm, 1e-12)

    orth_wt = math.sqrt(1.0 - float(align_cos) ** 2)
    g_adv = (u_ref * float(align_cos) + u_orth * orth_wt) * gh_norm
    return _apply_vec_to_state(global_state, g_adv, keys)


def run_p3_robust() -> None:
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

    root_sets = {
        "earliest": tr_idx_all[:ROOT_SIZE],
        "latest": tr_idx_all[-ROOT_SIZE:],
    }
    client_cache: dict[str, tuple[list[Any], float, torch.Tensor, torch.Tensor]] = {}
    for r_name, r_idx in root_sets.items():
        r_set = set(int(i) for i in r_idx.tolist())
        cls = [
            _load_bank_client_excluding_root(
                bid, X_num_tv, X_cat_tv, y_tv, splits_tv,
                fed_proc_dir / f"graph_bank_{bid}.npz", n_tv, r_set, device,
            )
            for bid in range(NUM_BANKS)
        ]
        pw, _, _ = compute_global_pos_weight(cls)
        r_idx_t = torch.from_numpy(r_idx).to(device)
        r_y_t = torch.from_numpy(np.ascontiguousarray(y_tv[r_idx], dtype=np.float32)).to(device)
        client_cache[r_name] = (cls, pw, r_idx_t, r_y_t)
        print(
            f"Root '{r_name}': n={len(r_idx)}, idx=[{r_idx[0]}..{r_idx[-1]}], "
            f"frauds={int(y_tv[r_idx].sum())} ({100*float(y_tv[r_idx].mean()):.2f}%), pw={pw:.4f}",
            flush=True,
        )

    def _make_model() -> CausalGAT:
        return CausalGAT(int(X_num_tv.shape[1]), vocab_sizes, D_MODEL, N_LAYERS, N_HEADS, N_ETYPES, DROPOUT)

    specs = [
        ("earliest_s1.0_honest", "earliest", 1.0, "honest", []),
        ("earliest_s3.0_honest", "earliest", 3.0, "honest", []),
        ("latest_s2.0_honest", "latest", 2.0, "honest", []),
        ("latest_s3.0_honest", "latest", 3.0, "honest", []),
        ("latest_s3.0_label_flip_k2", "latest", 3.0, "label_flip", [0, 1]),
        ("latest_s3.0_sign_flip_k2", "latest", 3.0, "sign_flip_scaled", [0, 1]),
        ("latest_s3.0_adaptive_orth_k2", "latest", 3.0, "adaptive_orth", [0, 1]),
    ]

    rows: list[dict[str, Any]] = []
    print(f"\n=== Improve P3: Robust FLTrust (fixed T={FIXED_ROUNDS}, NO clean-val early stop) ===", flush=True)
    for label, r_name, s_scale, attack, mal_banks in specs:
        clients, global_pw, root_idx_t, root_y_t = client_cache[r_name]
        mal_set = set(mal_banks)
        print(f"\n--- {label} (root={r_name}, scale={s_scale}, attack={attack}, mal={mal_banks}) ---", flush=True)
        for seed in SEEDS:
            _set_seed(seed)
            gm = _make_model().to(device)
            g_state = {k: v.detach().cpu().clone() for k, v in gm.state_dict().items()}
            t_hon, t_mal = [], []
            t0 = time.perf_counter()

            for rnd in range(1, FIXED_ROUNDS + 1):
                # Compute root update first so adaptive attack can align strictly to it (worst-case).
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

                g_state, t_info = fltrust_aggregate_scaled(g_state, c_states, root_state, step_scale=s_scale)
                for b in range(NUM_BANKS):
                    if b in mal_set:
                        t_mal.append(t_info["trust_scores"][b])
                    else:
                        t_hon.append(t_info["trust_scores"][b])

            gm.load_state_dict({k: v.to(device) for k, v in g_state.items()})
            pm, _ = evaluate_pooled_and_per_bank(
                gm, pooled_sampler, x_num_t, x_cat_t, va_idx_t, y_va_np, va_banks, batch_size=2048, use_amp=use_amp,
            )
            elapsed = time.perf_counter() - t0
            tm_mean = float(np.mean(t_mal)) if t_mal else float("nan")
            th_mean = float(np.mean(t_hon))
            print(
                f"  [{label} s={seed}] final_r={FIXED_ROUNDS} PR={pm['pr_auc']:.4f} "
                f"ROC={pm['roc_auc']:.4f} Rec@1%={pm['recall_at_1pct_fpr']:.4f} "
                f"trust_h={th_mean:.4f} trust_m={tm_mean:.4f} time={elapsed:.1f}s",
                flush=True,
            )
            rows.append(
                {
                    "config": label,
                    "root_set": r_name,
                    "step_scale": s_scale,
                    "attack": attack,
                    "n_malicious": len(mal_banks),
                    "seed": seed,
                    "final_pr_auc": float(pm["pr_auc"]),
                    "final_roc_auc": float(pm["roc_auc"]),
                    "final_rec1fpr": float(pm["recall_at_1pct_fpr"]),
                    "trust_honest_mean": th_mean,
                    "trust_malicious_mean": tm_mean,
                    "elapsed_sec": elapsed,
                }
            )

    df = pd.DataFrame(rows)
    sm = (
        df.groupby(["config", "root_set", "step_scale", "attack", "n_malicious"], sort=False)
        .agg(
            final_pr_mean=("final_pr_auc", "mean"),
            final_pr_std=("final_pr_auc", "std"),
            final_roc_mean=("final_roc_auc", "mean"),
            final_rec1_mean=("final_rec1fpr", "mean"),
            trust_honest=("trust_honest_mean", "mean"),
            trust_malicious=("trust_malicious_mean", "mean"),
        )
        .reset_index()
    )
    df.to_csv(out_dir / "p3_runs.csv", index=False)
    sm.to_csv(out_dir / "p3_summary.csv", index=False)
    print("\n=== Improve P3 Summary (fixed T=30, no clean-val ES, 3 seeds) ===")
    print(sm.to_string(index=False))


if __name__ == "__main__":
    run_p3_robust()
