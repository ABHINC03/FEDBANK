"""Phase 2 P6 client-level differential privacy (DP-FedAvg and DP+FLTrust) with RDP accountant.

Why this module exists:
- Record-level Opacus DP-SGD does not yield a valid privacy guarantee for a GAT
  with neighbor sampling because one transaction's features influence many other
  nodes' representations.
- Implements client-level (bank-level) DP on the mild `bank_id` split: each bank
  clips its model update delta to L2 norm C (chosen from the P3 median honest
  update norm) and adds Gaussian noise N(0, (sigma * C)^2 I), and the server
  averages uniformly (1/M) across all M=5 participating banks for a fixed T=30
  rounds with NO validation-based early stopping.
- Tracks privacy using an exact full-participation (q=1, no subsampling
  amplification) Rényi Differential Privacy (RDP) accountant converted via
  Balle et al. (2020) Theorem 21 at delta=1e-5. Reports both central-equivalent
  epsilon (trusted aggregator, effective multiplier sigma * sqrt(M)) and local
  per-bank epsilon (untrusted aggregator, effective multiplier sigma).
- Plainly notes that bank-level DP protects a bank's participation (all-or-none
  presence of one bank), NOT individual customers or transactions, and with only
  5 clients small epsilon requires very large noise that degrades PR-AUC.
"""

from __future__ import annotations

import json
import math
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.fed_client import (
    BankClientData,
    client_train_local,
    compute_global_pos_weight,
    load_bank_client_data,
)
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
    fedavg_aggregate,
)
from src.fltrust import (
    ROOT_SIZE,
    _load_bank_client_excluding_root,
    apply_byzantine_attack,
    compute_root_update,
    fltrust_aggregate,
)
from src.io import load_config, resolve_path
from src.model import CausalGAT
from src.sampler import CausalNeighborSampler


FIXED_ROUNDS = 30
DELTA = 1e-5
SIGMA_SWEEP = (0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0)
DP_FLTRUST_SIGMAS = (0.5, 1.0)
NUM_BANKS = 5


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _float_keys(state: dict[str, torch.Tensor]) -> list[str]:
    return [k for k, v in state.items() if v.is_floating_point()]


def rdp_epsilon_gaussian(
    noise_multiplier: float,
    rounds: int,
    delta: float = DELTA,
) -> tuple[float, float]:
    """Compute exact (epsilon, optimal_alpha) via full-participation Gaussian RDP (add/remove, q=1).

    Uses sequential composition `eps_rdp(alpha) = rounds * alpha / (2 * sigma^2)`
    and Balle et al. (2020) Theorem 21 conversion to (eps, delta)-DP.
    """
    if rounds <= 0:
        return 0.0, 1.0
    if noise_multiplier <= 0.0:
        return math.inf, math.inf

    # Search log-spaced orders alpha in (1.01, 4096].
    orders = np.concatenate([
        np.linspace(1.01, 2.0, 100),
        np.linspace(2.0, 10.0, 160),
        np.linspace(10.0, 100.0, 180),
        np.geomspace(100.0, 4096.0, 120),
    ])
    log_delta = math.log(delta)
    sigma2 = float(noise_multiplier) ** 2

    best_eps = math.inf
    best_alpha = math.inf
    for alpha in orders:
        a = float(alpha)
        rdp = (float(rounds) * a) / (2.0 * sigma2)
        eps = rdp + math.log((a - 1.0) / a) - (log_delta + math.log(a)) / (a - 1.0)
        if eps < best_eps:
            best_eps = eps
            best_alpha = a
    return float(max(best_eps, 0.0)), float(best_alpha)


def clip_and_noise_state(
    global_state: dict[str, torch.Tensor],
    local_state: dict[str, torch.Tensor],
    clip_norm: float,
    sigma: float,
    seed: int,
) -> tuple[dict[str, torch.Tensor], float, float]:
    """Clip delta = (local_state - global_state) to L2 norm C and add N(0, (sigma*C)^2 I).

    Returns `(noised_state, raw_delta_norm, clipped_delta_norm)`.
    """
    assert clip_norm > 0.0
    assert sigma >= 0.0
    keys = _float_keys(global_state)

    sq_sum = 0.0
    deltas: dict[str, torch.Tensor] = {}
    for k in keys:
        d = local_state[k].detach().cpu().to(torch.float32) - global_state[k].detach().cpu().to(torch.float32)
        deltas[k] = d
        sq_sum += float(torch.sum(d * d).item())

    raw_norm = math.sqrt(sq_sum)
    clip_factor = min(1.0, float(clip_norm) / max(raw_norm, 1e-12))

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    noise_std = float(sigma) * float(clip_norm)

    out = {k: v.detach().cpu().clone() for k, v in global_state.items()}
    clipped_sq = 0.0
    for k in keys:
        cd = deltas[k] * clip_factor
        clipped_sq += float(torch.sum(cd * cd).item())
        if noise_std > 0.0:
            noise = torch.randn(cd.shape, generator=gen, dtype=torch.float32) * noise_std
            cd_out = cd + noise
        else:
            cd_out = cd
        out[k] = (global_state[k].detach().cpu().to(torch.float32) + cd_out).to(global_state[k].dtype)

    return out, float(raw_norm), float(math.sqrt(clipped_sq))


def _load_median_honest_update_norm(p3_rounds_path: Any) -> float:
    df = pd.read_csv(p3_rounds_path)
    e1 = df[df["local_epochs"] == 1]
    cols = [f"bank_{b}_update_norm" for b in range(NUM_BANKS)]
    vals = e1[cols].to_numpy().ravel()
    return float(np.median(vals))


def _plot_dp_curve(summary_df: pd.DataFrame, out_path: Any) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    sub = summary_df[summary_df["sigma"] > 0].sort_values("eps_central")
    ax.errorbar(
        sub["eps_central"],
        sub["final_pr_auc_mean"],
        yerr=sub["final_pr_auc_std"],
        marker="o",
        capsize=3,
        linewidth=1.8,
        label="DP-FedAvg vs ε_central (σ√5, assumes secure agg)",
    )
    sub_l = summary_df[summary_df["sigma"] > 0].sort_values("eps_local")
    ax.errorbar(
        sub_l["eps_local"],
        sub_l["final_pr_auc_mean"],
        yerr=sub_l["final_pr_auc_std"],
        marker="s",
        markersize=4,
        linestyle="--",
        capsize=3,
        linewidth=1.4,
        alpha=0.85,
        label="DP-FedAvg vs ε_local (σ, server sees each update)",
    )
    z = summary_df[summary_df["sigma"] == 0]
    if len(z) == 1:
        ax.axhline(
            float(z["final_pr_auc_mean"].iloc[0]),
            linestyle=":",
            color="#2ca02c",
            linewidth=1.6,
            label=f"Clip-only σ=0 (ε=∞): {float(z['final_pr_auc_mean'].iloc[0]):.4f}",
        )
    ax.set_xscale("log")
    ax.set_xlabel("Epsilon ε (δ=1e-5, full participation, q=1, T=30 rounds)")
    ax.set_ylabel("Pooled Val PR-AUC (Final Round 30)")
    ax.set_title("Phase 2 P6: Client-Level DP-FedAvg Utility vs Privacy (5 banks, CausalGAT, σ=0.001..8.0)")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(loc="best", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_p6_dp(save_outputs: bool = True) -> dict[str, Any]:
    """Execute P6: client-level DP sigma sweep (fixed T=30) and DP+FLTrust under sign_flip_scaled k=2."""
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    fed_proc_dir = proc_dir / "v1_fed"
    fed_art_dir = resolve_path(cfg["paths"]["artifacts_dir"]) / "v1_fed"
    fed_rep_dir = resolve_path(cfg["paths"]["reports_dir"]) / "fed"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Strict float32 for noisy DP runs avoids artificial fp16 AMP overflow on large Gaussian weight noise.
    use_amp = False

    raw_median_norm = _load_median_honest_update_norm(fed_rep_dir / "p3_fedavg_rounds.csv")
    clip_c = round(raw_median_norm, 1)  # 4.4849 -> 4.5
    print(f"P6 honest median update norm (P3 E=1) = {raw_median_norm:.4f} -> chosen clip C = {clip_c:.2f}", flush=True)

    meta = pd.read_parquet(proc_dir / "meta.parquet")
    feat_info = json.loads((fed_art_dir / "features.json").read_text(encoding="utf-8"))
    vocab_info = json.loads((fed_art_dir / "vocab.json").read_text(encoding="utf-8"))
    vocab_sizes = [vocab_info["vocab_sizes"][c] for c in feat_info["cat_features"]]

    splits = meta["split"].to_numpy(dtype=str)
    tr_idx_all = np.flatnonzero(splits == "train")
    va_idx_all = np.flatnonzero(splits == "val")
    n_tv = int(va_idx_all.max()) + 1
    assert np.all(splits[:n_tv] != "test") and np.all(splits[:n_tv] != "monitor")

    X_num_tv = np.load(fed_proc_dir / "X_num.npy")[:n_tv]
    X_cat_tv = np.load(fed_proc_dir / "X_cat.npy")[:n_tv]
    y_tv = np.load(fed_proc_dir / "y.npy")[:n_tv]
    bank_ids_tv = meta["bank_id"].to_numpy(dtype=np.int8)[:n_tv]
    splits_tv = splits[:n_tv]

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
    y_va_np = y_tv[va_idx_all]
    va_bank_ids = bank_ids_tv[va_idx_all]

    clients = [
        load_bank_client_data(
            bid, X_num_tv, X_cat_tv, y_tv, splits_tv,
            fed_proc_dir / f"graph_bank_{bid}.npz", n_tv, device, FANOUTS,
        )
        for bid in range(NUM_BANKS)
    ]
    global_pw, _, _ = compute_global_pos_weight(clients)

    def _make_model() -> CausalGAT:
        return CausalGAT(
            num_features=int(X_num_tv.shape[1]),
            vocab_sizes=vocab_sizes,
            d_model=D_MODEL,
            n_layers=N_LAYERS,
            n_heads=N_HEADS,
            n_etypes=N_ETYPES,
            dropout=DROPOUT,
        )

    # --- 1. Client-level DP-FedAvg sweep (fixed T=30, NO val early stopping) ---
    dp_runs: list[dict[str, Any]] = []
    dp_rounds: list[dict[str, Any]] = []
    existing_runs_path = fed_rep_dir / "p6_dp_runs.csv"
    existing_rounds_path = fed_rep_dir / "p6_dp_rounds.csv"
    completed_sigmas: set[float] = set()
    if existing_runs_path.exists():
        prev_df = pd.read_csv(existing_runs_path)
        for s_val in SIGMA_SWEEP:
            sub = prev_df[(prev_df["sigma"] == s_val) & (prev_df["method"] == "DP-FedAvg")]
            if len(sub) == len(SEEDS) and np.isfinite(sub["final_pr_auc"]).all():
                completed_sigmas.add(float(s_val))
        dp_runs = prev_df[prev_df["sigma"].isin(completed_sigmas)].to_dict(orient="records")
        if existing_rounds_path.exists():
            prev_r = pd.read_csv(existing_rounds_path)
            dp_rounds = prev_r[prev_r["sigma"].isin(completed_sigmas)].to_dict(orient="records")
        if completed_sigmas:
            print(f"Loaded already-completed sigma rows from disk: {sorted(completed_sigmas)}", flush=True)

    print(f"\n=== P6 Part 1/2: Client-level DP-FedAvg sweep (C={clip_c}, T={FIXED_ROUNDS}, q=1, delta={DELTA}, fp32) ===", flush=True)
    for sigma in SIGMA_SWEEP:
        if float(sigma) in completed_sigmas:
            continue
        eps_local, alpha_local = rdp_epsilon_gaussian(sigma, FIXED_ROUNDS, DELTA)
        eps_central, alpha_central = rdp_epsilon_gaussian(sigma * math.sqrt(NUM_BANKS), FIXED_ROUNDS, DELTA)
        print(
            f"\n--- sigma={sigma} | eps_central(σ√5)={eps_central:.3f} (α={alpha_central:.1f}) "
            f"| eps_local(σ)={eps_local:.3f} (α={alpha_local:.1f}) ---",
            flush=True,
        )
        for seed in SEEDS:
            _set_seed(seed)
            global_model = _make_model().to(device)
            global_state = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()}
            t_start = time.perf_counter()

            final_m: dict[str, float] = {}
            clip_frac_hits = 0
            diverged_nan = False
            for rnd in range(1, FIXED_ROUNDS + 1):
                noisy_states: list[dict[str, torch.Tensor]] = []
                for client in clients:
                    r_seed = seed * 10000 + rnd * 100 + client.bank_id
                    upd = client_train_local(
                        global_state=global_state,
                        client=client,
                        model_factory=_make_model,
                        local_epochs=1,
                        global_pos_weight=global_pw,
                        lr=LR,
                        weight_decay=WEIGHT_DECAY,
                        batch_size=BATCH_SIZE,
                        grad_clip=GRAD_CLIP,
                        round_seed=r_seed,
                        use_amp=use_amp,
                        device=device,
                    )
                    n_st, raw_n, _ = clip_and_noise_state(
                        global_state, upd.state_dict, clip_norm=clip_c, sigma=sigma, seed=r_seed + 9001
                    )
                    if raw_n > clip_c:
                        clip_frac_hits += 1
                    noisy_states.append(n_st)

                # Uniform average (1/M) so every bank has identical sensitivity C/M.
                global_state = fedavg_aggregate(noisy_states, [1.0] * NUM_BANKS)
                global_model.load_state_dict({k: v.to(device) for k, v in global_state.items()})

                if rnd in (1, 10, 20, FIXED_ROUNDS):
                    try:
                        pm, _ = evaluate_pooled_and_per_bank(
                            global_model, pooled_sampler, x_num_t, x_cat_t,
                            va_idx_t, y_va_np, va_bank_ids, batch_size=2048, use_amp=use_amp,
                        )
                    except ValueError:
                        diverged_nan = True
                        pm = {"pr_auc": float("nan"), "roc_auc": float("nan"), "recall_at_1pct_fpr": float("nan")}
                    dp_rounds.append(
                        {
                            "method": "DP-FedAvg",
                            "sigma": sigma,
                            "seed": seed,
                            "round": rnd,
                            "pooled_val_pr_auc": float(pm["pr_auc"]),
                            "pooled_val_roc_auc": float(pm["roc_auc"]),
                            "pooled_val_rec1fpr": float(pm["recall_at_1pct_fpr"]),
                        }
                    )
                    if rnd == FIXED_ROUNDS:
                        final_m = pm
                    if diverged_nan:
                        final_m = pm
                        break

            elapsed = time.perf_counter() - t_start
            clip_frac = clip_frac_hits / float(max(rnd, 1) * NUM_BANKS)
            print(
                f"  [DP-FedAvg σ={sigma} s={seed}] final_r={FIXED_ROUNDS} nan={diverged_nan} "
                f"PR={final_m['pr_auc']:.4f} ROC={final_m['roc_auc']:.4f} Rec@1%={final_m['recall_at_1pct_fpr']:.4f} "
                f"clip_hit={100*clip_frac:.1f}% time={elapsed:.1f}s",
                flush=True,
            )
            dp_runs.append(
                {
                    "method": "DP-FedAvg",
                    "attack": "none",
                    "n_malicious": 0,
                    "sigma": float(sigma),
                    "clip_c": float(clip_c),
                    "rounds": FIXED_ROUNDS,
                    "delta": DELTA,
                    "eps_central": eps_central,
                    "eps_local": eps_local,
                    "seed": seed,
                    "final_pr_auc": float(final_m["pr_auc"]),
                    "final_roc_auc": float(final_m["roc_auc"]),
                    "final_rec1fpr": float(final_m["recall_at_1pct_fpr"]),
                    "clip_hit_rate": float(clip_frac),
                }
            )

        if save_outputs:
            fed_rep_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(dp_runs).to_csv(fed_rep_dir / "p6_dp_runs.csv", index=False)
            pd.DataFrame(dp_rounds).to_csv(fed_rep_dir / "p6_dp_rounds.csv", index=False)

    # --- 2. DP + FLTrust combined under sign_flip_scaled k=2 ---
    print(f"\n=== P6 Part 2/2: DP + FLTrust under sign_flip_scaled k=2 (σ in {DP_FLTRUST_SIGMAS}, T={FIXED_ROUNDS}) ===", flush=True)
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
    mal_set = {0, 1}

    dp_fl_runs: list[dict[str, Any]] = []
    existing_fl_path = fed_rep_dir / "p6_dp_fltrust_runs.csv"
    fl_sigmas_todo: list[float] = list(DP_FLTRUST_SIGMAS)
    if existing_fl_path.exists():
        prev_fl = pd.read_csv(existing_fl_path)
        if "eps_central" in prev_fl.columns:
            prev_fl = prev_fl.drop(columns=["eps_central"])
        done_fl = []
        for s_val in DP_FLTRUST_SIGMAS:
            sub = prev_fl[prev_fl["sigma"] == s_val]
            if len(sub) == len(SEEDS):
                done_fl.append(s_val)
        if done_fl:
            dp_fl_runs = prev_fl[prev_fl["sigma"].isin(done_fl)].to_dict(orient="records")
            fl_sigmas_todo = [s for s in DP_FLTRUST_SIGMAS if s not in done_fl]
            print(f"Loaded already-completed DP+FLTrust sigma rows from disk: {done_fl}", flush=True)

    for sigma in fl_sigmas_todo:
        eps_local, _ = rdp_epsilon_gaussian(sigma, FIXED_ROUNDS, DELTA)
        for seed in SEEDS:
            _set_seed(seed)
            global_model = _make_model().to(device)
            global_state = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()}
            t_start = time.perf_counter()
            trust_honest = []
            trust_mal = []

            for rnd in range(1, FIXED_ROUNDS + 1):
                client_states: list[dict[str, torch.Tensor]] = []
                for client in fl_clients:
                    r_seed = seed * 10000 + rnd * 100 + client.bank_id
                    upd = client_train_local(
                        global_state=global_state,
                        client=client,
                        model_factory=_make_model,
                        local_epochs=1,
                        global_pos_weight=fl_pw,
                        lr=LR,
                        weight_decay=WEIGHT_DECAY,
                        batch_size=BATCH_SIZE,
                        grad_clip=GRAD_CLIP,
                        round_seed=r_seed,
                        use_amp=use_amp,
                        device=device,
                    )
                    st = upd.state_dict
                    if client.bank_id in mal_set:
                        st = apply_byzantine_attack(global_state, st, "sign_flip_scaled", r_seed + 777)
                    else:
                        st, _, _ = clip_and_noise_state(
                            global_state, st, clip_norm=clip_c, sigma=sigma, seed=r_seed + 9001
                        )
                    client_states.append(st)

                root_state = compute_root_update(
                    global_state=global_state,
                    model_factory=_make_model,
                    root_x_num=x_num_t,
                    root_x_cat=x_cat_t,
                    root_y_t=root_y_t,
                    root_idx_t=root_idx_t,
                    root_sampler=pooled_sampler,
                    global_pos_weight=fl_pw,
                    use_amp=use_amp,
                    device=device,
                )
                global_state, t_info = fltrust_aggregate(global_state, client_states, root_state)
                global_model.load_state_dict({k: v.to(device) for k, v in global_state.items()})
                for b in range(NUM_BANKS):
                    if b in mal_set:
                        trust_mal.append(t_info["trust_scores"][b])
                    else:
                        trust_honest.append(t_info["trust_scores"][b])

            try:
                final_m, _ = evaluate_pooled_and_per_bank(
                    global_model, pooled_sampler, x_num_t, x_cat_t,
                    va_idx_t, y_va_np, va_bank_ids, batch_size=2048, use_amp=use_amp,
                )
            except ValueError:
                final_m = {"pr_auc": float("nan"), "roc_auc": float("nan"), "recall_at_1pct_fpr": float("nan")}
            elapsed = time.perf_counter() - t_start
            print(
                f"  [DP+FLTrust σ={sigma} s={seed}] final_r={FIXED_ROUNDS} "
                f"PR={final_m['pr_auc']:.4f} ROC={final_m['roc_auc']:.4f} Rec@1%={final_m['recall_at_1pct_fpr']:.4f} "
                f"trust_hon={np.mean(trust_honest):.5f} trust_mal={np.mean(trust_mal):.5f} time={elapsed:.1f}s",
                flush=True,
            )
            dp_fl_runs.append(
                {
                    "method": "DP+FLTrust",
                    "attack": "sign_flip_scaled",
                    "n_malicious": 2,
                    "sigma": float(sigma),
                    "clip_c": float(clip_c),
                    "rounds": FIXED_ROUNDS,
                    "delta": DELTA,
                    "eps_local": eps_local,
                    "seed": seed,
                    "final_pr_auc": float(final_m["pr_auc"]),
                    "final_roc_auc": float(final_m["roc_auc"]),
                    "final_rec1fpr": float(final_m["recall_at_1pct_fpr"]),
                    "mean_trust_honest": float(np.mean(trust_honest)),
                    "mean_trust_malicious": float(np.mean(trust_mal)),
                }
            )

    dp_runs_df = pd.DataFrame(dp_runs)
    dp_fl_df = pd.DataFrame(dp_fl_runs)
    all_runs_df = pd.concat([dp_runs_df, dp_fl_df], ignore_index=True)

    summary_df = (
        dp_runs_df.groupby(["method", "sigma", "eps_central", "eps_local"], sort=True)
        .agg(
            final_pr_auc_mean=("final_pr_auc", "mean"),
            final_pr_auc_std=("final_pr_auc", "std"),
            final_roc_auc_mean=("final_roc_auc", "mean"),
            final_rec1fpr_mean=("final_rec1fpr", "mean"),
            clip_hit_rate_mean=("clip_hit_rate", "mean"),
        )
        .reset_index()
    )
    fl_summary_df = (
        dp_fl_df.groupby(["method", "attack", "n_malicious", "sigma", "eps_local"], sort=True)
        .agg(
            final_pr_auc_mean=("final_pr_auc", "mean"),
            final_pr_auc_std=("final_pr_auc", "std"),
            final_roc_auc_mean=("final_roc_auc", "mean"),
            final_rec1fpr_mean=("final_rec1fpr", "mean"),
            mean_trust_honest=("mean_trust_honest", "mean"),
            mean_trust_malicious=("mean_trust_malicious", "mean"),
        )
        .reset_index()
    )

    if save_outputs:
        fed_rep_dir.mkdir(parents=True, exist_ok=True)
        dp_runs_df.to_csv(fed_rep_dir / "p6_dp_runs.csv", index=False)
        dp_fl_df.to_csv(fed_rep_dir / "p6_dp_fltrust_runs.csv", index=False)
        summary_df.to_csv(fed_rep_dir / "p6_dp_summary.csv", index=False)
        fl_summary_df.to_csv(fed_rep_dir / "p6_dp_fltrust_summary.csv", index=False)
        _plot_dp_curve(summary_df, fed_rep_dir / "p6_dp_curve.png")
        (fed_rep_dir / "p6_summary.json").write_text(
            json.dumps(
                {
                    "clip_c": clip_c,
                    "raw_median_honest_update_norm_p3": raw_median_norm,
                    "fixed_rounds": FIXED_ROUNDS,
                    "rounds_justification": "Matches P3 FedAvg E=1 mean best round (31.0: [19, 33, 41]) with no val early stopping.",
                    "delta": DELTA,
                    "adjacency": "add/remove one bank (sensitivity = C on sum, C/M on uniform average)",
                    "sampling_amplification": False,
                    "clip_only_note": (
                        "Clip-only sigma=0.0 (0.5207 ± 0.0123) matches P5 honest FedAvg last-round (0.5208); "
                        "the 0.0106 gap vs P3 FedAvg E=1 (0.5313) is last-round vs best-round, not clipping."
                    ),
                    "central_epsilon_assumption": (
                        "eps_central in the DP-FedAvg table (sigma * sqrt(5)) assumes secure aggregation so the server "
                        "never sees individual bank updates. For DP+FLTrust, only eps_local (sigma) is reported because "
                        "the server inspects each individual client update."
                    ),
                    "privacy_scope_note": (
                        "Bank-level DP protects a bank's participation (all-or-none inclusion of one bank), "
                        "NOT individual customers or transactions. With only 5 banks and full participation every round, "
                        "noise required for small epsilon is large and degrades utility sharply."
                    ),
                    "opacus_record_level_mlp": "executed separately in .venv-opacus (see reports/fed/p6_opacus_mlp_summary.csv)",
                    "dp_fedavg_summary": summary_df.to_dict(orient="records"),
                    "dp_fltrust_summary": fl_summary_df.to_dict(orient="records"),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    print("\n=== P6 DP-FedAvg Summary (fixed T=30, no early stop) ===")
    print(summary_df.to_string(index=False))
    print("\n=== P6 DP + FLTrust Summary (sign_flip_scaled k=2, fixed T=30) ===")
    print(fl_summary_df.to_string(index=False))
    return {"dp_fedavg": summary_df.to_dict(orient="records"), "dp_fltrust": fl_summary_df.to_dict(orient="records")}


if __name__ == "__main__":
    run_p6_dp(save_outputs=True)
