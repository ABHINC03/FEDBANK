"""Improve P4 (branch improve-p4-gnn-dp): Low-dimensional client-level DP for CausalGAT.

Why this module exists:
- In Phase 2 P6, full-model client-level DP on CausalGAT (`d = 445,717` params)
  collapsed past `sigma = 0.01` (`0.5082 -> 0.0511` at `eps_central = 13.77`),
  because isotropic Gaussian noise norm scales with `sqrt(d) = 667.6` (~298x
  the clip norm at `sigma=1.0`).
- Tests the textbook low-dimensional DP-FL solution strictly for CausalGAT
  (`src/model.py`, `v1`, `graph_v1`, and `phase2-fed` untouched; `val` only,
  3 seeds, zero `test`/`monitor` access):
  1. Server warm-starts CausalGAT on the clean server-held `latest` 2,000-row
     root dataset (removed from bank training sets; zero bank privacy cost).
  2. Banks then run private client-level DP-FedAvg (clip + Gaussian noise,
     fixed `T` rounds, NO val early stopping) **only on a tiny trainable slice**:
     - `head` (`d = 129`, `sqrt(d) = 11.4`, **59x lower noise norm**!)
     - `norm2_head` (`layers.2.norm2` + `head`, `d = 385`, `sqrt(d) = 19.6`)
     - `last_layer_head` (`layers.2.ffn` + `norm2` + `head`, `d = 33,409`)
     - vs `full` (`d = 445,717`) control proving warm-start alone cannot fix
       full-model noise!
- Reports `eps_central` (sigma * sqrt(5), **assumes secure aggregation**) and
  `eps_local` (sigma) at `delta = 1e-5` via exact full-participation RDP, plus
  root-only baseline PR-AUC (0 bank rounds, `eps = 0`).
- Plainly notes that bank-level DP protects bank participation, NOT individual
  transactions.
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
from src.fltrust import ROOT_SIZE, _load_bank_client_excluding_root
from src.io import load_config, resolve_path
from src.model import CausalGAT
from src.sampler import CausalNeighborSampler


def get_trainable_keys(state: dict[str, torch.Tensor], mode: str) -> list[str]:
    """Return floating-point state keys updated privately under `mode`."""
    fkeys = [k for k, v in state.items() if v.is_floating_point()]
    if mode == "head":
        return [k for k in fkeys if k.startswith("head.")]
    if mode == "norm2_head":
        return [k for k in fkeys if k.startswith("head.") or k.startswith("layers.2.norm2.")]
    if mode == "last_ffn_head":
        return [
            k for k in fkeys
            if k.startswith("head.") or k.startswith("layers.2.norm2.") or k.startswith("layers.2.ffn.")
        ]
    if mode == "full":
        return fkeys
    raise ValueError(f"Unknown DP trainable mode: {mode}")


def clip_and_noise_subset(
    global_state: dict[str, torch.Tensor],
    local_state: dict[str, torch.Tensor],
    trainable_keys: list[str],
    clip_norm: float,
    sigma: float,
    seed: int,
) -> tuple[dict[str, torch.Tensor], float]:
    """Clip & add Gaussian noise ONLY on `trainable_keys` (frozen keys stay exact)."""
    assert clip_norm > 0.0 and sigma >= 0.0
    deltas: dict[str, torch.Tensor] = {}
    sq_sum = 0.0
    for k in trainable_keys:
        d = local_state[k].detach().cpu().to(torch.float32) - global_state[k].detach().cpu().to(torch.float32)
        deltas[k] = d
        sq_sum += float(torch.sum(d * d).item())

    raw_norm = math.sqrt(sq_sum)
    factor = min(1.0, float(clip_norm) / max(raw_norm, 1e-12))
    noise_std = float(sigma) * float(clip_norm)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    out = {k: v.detach().cpu().clone() for k, v in global_state.items()}
    for k in trainable_keys:
        cd = deltas[k] * factor
        if noise_std > 0.0:
            cd = cd + torch.randn(cd.shape, generator=gen, dtype=torch.float32) * noise_std
        out[k] = (global_state[k].detach().cpu().to(torch.float32) + cd).to(global_state[k].dtype)
    return out, raw_norm


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _pretrain_on_root(
    model: CausalGAT,
    root_sampler: CausalNeighborSampler,
    x_num_t: torch.Tensor,
    x_cat_t: torch.Tensor,
    root_idx_t: torch.Tensor,
    root_y_t: torch.Tensor,
    pos_weight: float,
    epochs: int,
    seed: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Warm-start CausalGAT on the public/server-held 2,000-row root set (zero bank privacy cost)."""
    model = model.to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device))
    gen = torch.Generator(device=device).manual_seed(int(seed))
    n_r = len(root_idx_t)
    for _ in range(epochs):
        perm = torch.randperm(n_r, generator=gen, device=device)
        for start in range(0, n_r, 512):
            idx = perm[start : start + 512]
            in_nodes, blocks = root_sampler.sample_blocks(root_idx_t[idx])
            opt.zero_grad(set_to_none=True)
            logits = model(x_num_t[in_nodes], x_cat_t[in_nodes], blocks)
            loss = crit(logits, root_y_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _client_train_subset(
    global_state: dict[str, torch.Tensor],
    client: Any,
    model_factory: Any,
    trainable_keys: list[str],
    global_pos_weight: float,
    lr_local: float,
    round_seed: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Train one bank for E=1 epoch updating ONLY `trainable_keys` (fp32 for DP stability)."""
    t_set = set(trainable_keys)
    model = model_factory().to(device)
    model.load_state_dict({k: v.to(device) for k, v in global_state.items()})
    for name, p in model.named_parameters():
        p.requires_grad = name in t_set
    model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr_local, weight_decay=WEIGHT_DECAY)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([global_pos_weight], dtype=torch.float32, device=device))
    gen = torch.Generator(device=device).manual_seed(int(round_seed))
    perm = torch.randperm(len(client.tr_idx_t), generator=gen, device=device)

    for start in range(0, len(client.tr_idx_t), BATCH_SIZE):
        idx = perm[start : start + BATCH_SIZE]
        in_nodes, blocks = client.sampler.sample_blocks(client.tr_idx_t[idx])
        opt.zero_grad(set_to_none=True)
        logits = model(client.x_num[in_nodes], client.x_cat[in_nodes], blocks)
        loss = crit(logits, client.y_tr_t[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
        opt.step()
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def run_p4_gnn_dp() -> None:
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

    # Pre-compute root-warmstarted initial states once per seed (eps=0 bank privacy cost).
    warm_states: dict[int, dict[str, torch.Tensor]] = {}
    rows: list[dict[str, Any]] = []
    print("=== Improve P4 Step 1: Root-only warm-start (2,000 latest train rows, eps=0) ===", flush=True)
    for seed in SEEDS:
        _set_seed(seed)
        m = _make_model()
        ws = _pretrain_on_root(m, pooled_sampler, x_num_t, x_cat_t, root_idx_t, root_y_t, global_pw, epochs=12, seed=seed, device=device)
        warm_states[seed] = ws
        m.load_state_dict({k: v.to(device) for k, v in ws.items()})
        pm, _ = evaluate_pooled_and_per_bank(m, pooled_sampler, x_num_t, x_cat_t, va_idx_t, y_va_np, va_banks, batch_size=2048, use_amp=False)
        print(f"  [root_only_warm s={seed}] PR={pm['pr_auc']:.4f} ROC={pm['roc_auc']:.4f} Rec@1%={pm['recall_at_1pct_fpr']:.4f}", flush=True)
        rows.append({
            "mode": "root_only_warm", "d_trainable": 0, "rounds": 0, "sigma": 0.0, "clip_c": 0.0,
            "eps_central": 0.0, "eps_local": 0.0, "seed": seed,
            "val_pr_auc": float(pm["pr_auc"]), "val_roc_auc": float(pm["roc_auc"]), "val_rec1fpr": float(pm["recall_at_1pct_fpr"]),
        })

    # Step 2: Low-dimensional DP-FedAvg sweep (plus full warm-start control).
    # Note: at T=10, sigma=1.0 -> eps_central ~ 9.1 (<=20 target!); sigma=0.7 -> ~13.9; sigma=0.5 -> ~21.0.
    # At T=15, sigma=1.0 -> eps_central ~ 10.6; sigma=0.8 -> ~13.8.
    sweep_specs = [
        # (mode, rounds, clip_c, sigma, lr_local)
        ("head", 10, 0.25, 0.0, 2e-3),
        ("head", 10, 0.25, 1.0, 2e-3),
        ("head", 10, 0.25, 2.0, 2e-3),
        ("head", 10, 0.25, 4.0, 2e-3),
        ("norm2_head", 10, 0.5, 0.0, 2e-3),
        ("norm2_head", 10, 0.5, 1.0, 2e-3),
        ("norm2_head", 10, 0.5, 2.0, 2e-3),
        ("last_ffn_head", 10, 1.0, 1.0, 1e-3),
        ("full", 10, 4.5, 1.0, 1e-3),
    ]

    print("\n=== Improve P4 Step 2: Low-dim DP-FedAvg on CausalGAT (fixed T, no val ES) ===", flush=True)
    for mode, T, clip_c, sigma, lr_loc in sweep_specs:
        t_keys = get_trainable_keys(warm_states[SEEDS[0]], mode)
        d_tr = sum(int(warm_states[SEEDS[0]][k].numel()) for k in t_keys)
        eps_local, _ = rdp_epsilon_gaussian(sigma, T, DELTA)
        eps_central, _ = rdp_epsilon_gaussian(sigma * math.sqrt(NUM_BANKS), T, DELTA)
        print(
            f"\n--- mode={mode} (d={d_tr:,}) T={T} C={clip_c} σ={sigma} | "
            f"eps_c(σ√5)={eps_central:.2f} eps_l(σ)={eps_local:.2f} ---",
            flush=True,
        )
        for seed in SEEDS:
            _set_seed(seed)
            g_state = {k: v.clone() for k, v in warm_states[seed].items()}
            gm = _make_model().to(device)
            raw_norms = []
            t0 = time.perf_counter()
            for rnd in range(1, T + 1):
                noisy_states = []
                for c in clients:
                    rs = seed * 10000 + rnd * 100 + c.bank_id
                    l_st = _client_train_subset(g_state, c, _make_model, t_keys, global_pw, lr_loc, rs, device)
                    n_st, rn = clip_and_noise_subset(g_state, l_st, t_keys, clip_c, sigma, rs + 9001)
                    raw_norms.append(rn)
                    noisy_states.append(n_st)
                g_state = fedavg_aggregate(noisy_states, [1.0] * NUM_BANKS)
            gm.load_state_dict({k: v.to(device) for k, v in g_state.items()})
            try:
                pm, _ = evaluate_pooled_and_per_bank(gm, pooled_sampler, x_num_t, x_cat_t, va_idx_t, y_va_np, va_banks, batch_size=2048, use_amp=False)
            except ValueError:
                pm = {"pr_auc": float("nan"), "roc_auc": float("nan"), "recall_at_1pct_fpr": float("nan")}
            print(
                f"  [{mode} σ={sigma} s={seed}] PR={pm['pr_auc']:.4f} ROC={pm['roc_auc']:.4f} "
                f"Rec@1%={pm['recall_at_1pct_fpr']:.4f} raw_norm_med={np.median(raw_norms):.3f} time={time.perf_counter()-t0:.1f}s",
                flush=True,
            )
            rows.append({
                "mode": mode, "d_trainable": d_tr, "rounds": T, "sigma": sigma, "clip_c": clip_c,
                "eps_central": eps_central, "eps_local": eps_local, "seed": seed,
                "val_pr_auc": float(pm["pr_auc"]), "val_roc_auc": float(pm["roc_auc"]),
                "val_rec1fpr": float(pm["recall_at_1pct_fpr"]),
            })

    df = pd.DataFrame(rows)
    sm = (
        df.groupby(["mode", "d_trainable", "rounds", "sigma", "clip_c", "eps_central", "eps_local"], sort=False)
        .agg(
            val_pr_mean=("val_pr_auc", "mean"),
            val_pr_std=("val_pr_auc", "std"),
            val_roc_mean=("val_roc_auc", "mean"),
            val_rec1_mean=("val_rec1fpr", "mean"),
        )
        .reset_index()
    )
    df.to_csv(out_dir / "p4_runs.csv", index=False)
    sm.to_csv(out_dir / "p4_summary.csv", index=False)
    print("\n=== Improve P4 Summary (Low-dim Client-Level DP on CausalGAT, val only) ===")
    print(sm.to_string(index=False))


if __name__ == "__main__":
    run_p4_gnn_dp()
