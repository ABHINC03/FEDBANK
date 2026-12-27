"""Optional P6 follow-up: record-level Opacus DP-SGD inside FedAvg on BaselineMLP only.

Why this module exists:
- Record-level differential privacy (per-sample gradient clipping + Poisson
  sampling + Gaussian noise via Opacus) protects INDIVIDUAL TRANSACTIONS within
  each bank — a completely different privacy unit from bank-level DP in
  `src/fed_dp.py`.
- It is applied strictly to `BaselineMLP` (never to `CausalGAT`), because
  graph neighbor sampling creates cross-record dependencies that break Opacus's
  per-record privacy assumption.
- Runs inside the isolated `.venv-opacus` environment (`opacus==1.6.0`,
  `torch==2.6.0+cu126`) so `.venv` remains untouched.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from opacus.accountants import RDPAccountant
from opacus.data_loader import DPDataLoader
from opacus.grad_sample import GradSampleModule
from opacus.optimizers import DPOptimizer
from opacus.validators import ModuleValidator
from torch.utils.data import DataLoader, TensorDataset

from src.io import load_config, resolve_path
from src.metrics import evaluate_binary_predictions
from src.model import BaselineMLP


# Matched Phase 1 / P3 hyperparameters (inlined so .venv-opacus does not need psutil via fed_server).
D_MODEL = 128
N_LAYERS = 3
DROPOUT = 0.3
LR = 1e-3
WEIGHT_DECAY = 1e-4
SEEDS = (42, 43, 44)


def fedavg_aggregate(
    client_states: list[dict[str, torch.Tensor]],
    client_weights: list[float],
) -> dict[str, torch.Tensor]:
    """Compute sample-weighted FedAvg across client state dicts in float64 precision."""
    assert len(client_states) >= 1 and len(client_states) == len(client_weights)
    total_w = float(sum(client_weights))
    assert total_w > 0.0, "Total aggregation weight must be positive"
    norm_w = [float(w) / total_w for w in client_weights]

    ref_state = client_states[0]
    agg: dict[str, torch.Tensor] = {}
    for k, ref_t in ref_state.items():
        if ref_t.is_floating_point():
            acc = torch.zeros_like(ref_t, dtype=torch.float64, device="cpu")
            for st, w in zip(client_states, norm_w):
                acc.add_(st[k].detach().cpu().to(torch.float64), alpha=w)
            agg[k] = acc.to(ref_t.dtype)
        else:
            agg[k] = ref_t.detach().cpu().clone()
    return agg


FIXED_ROUNDS = 20
BATCH_SIZE = 1024
MAX_GRAD_NORM = 1.0
DELTA = 1e-5
NOISE_MULTIPLIERS = (0.5, 1.0, 2.0, 4.0)
NUM_BANKS = 5


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def _eval_mlp(
    model: BaselineMLP,
    x_num: torch.Tensor,
    x_cat: torch.Tensor,
    y_np: np.ndarray,
    batch_size: int = 4096,
) -> dict[str, float]:
    model.eval()
    probs = []
    for start in range(0, len(y_np), batch_size):
        logits = model(x_num[start : start + batch_size], x_cat[start : start + batch_size])
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
    p = np.concatenate(probs)
    return evaluate_binary_predictions(y_np, p)


def _strip_opacus_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out = {}
    for k, v in state_dict.items():
        clean_k = k[len("_module."):] if k.startswith("_module.") else k
        out[clean_k] = v.detach().cpu().clone()
    return out


def _client_train_mlp_round(
    global_state: dict[str, torch.Tensor],
    x_num: torch.Tensor,
    x_cat: torch.Tensor,
    y_t: torch.Tensor,
    vocab_sizes: list[int],
    num_features: int,
    global_pos_weight: float,
    noise_multiplier: float | None,
    accountant: RDPAccountant | None,
    seed: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Train one bank for E=1 epoch on BaselineMLP (non-DP or Opacus Poisson DP-SGD)."""
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    base_model = BaselineMLP(
        num_features=num_features,
        vocab_sizes=vocab_sizes,
        d_model=D_MODEL,
        n_blocks=N_LAYERS,
        dropout=DROPOUT,
    ).to(device)
    base_model.load_state_dict({k: v.to(device) for k, v in global_state.items()})
    base_model.train()

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([global_pos_weight], dtype=torch.float32, device=device)
    )
    ds = TensorDataset(x_num, x_cat, y_t)

    if noise_multiplier is None:
        # Non-DP reference FedAvg-MLP.
        n = len(ds)
        gen = torch.Generator(device=device).manual_seed(int(seed))
        perm = torch.randperm(n, generator=gen, device=device)
        opt = torch.optim.AdamW(base_model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        for start in range(0, n, BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            opt.zero_grad(set_to_none=True)
            logits = base_model(x_num[idx], x_cat[idx])
            loss = criterion(logits, y_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(base_model.parameters(), MAX_GRAD_NORM)
            opt.step()
        return {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}

    # Record-level Opacus DP-SGD with Poisson sampling (no batching shortcut).
    gsm = GradSampleModule(base_model)
    base_opt = torch.optim.AdamW(gsm.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sample_rate = float(BATCH_SIZE) / float(len(ds))
    expected_batch_size = int(round(sample_rate * len(ds)))

    dp_loader = DPDataLoader.from_data_loader(
        DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0),
        distributed=False,
    )
    dp_opt = DPOptimizer(
        optimizer=base_opt,
        noise_multiplier=float(noise_multiplier),
        max_grad_norm=float(MAX_GRAD_NORM),
        expected_batch_size=expected_batch_size,
    )
    assert accountant is not None
    # Attach persistent per-bank RDP accountant so privacy composes across ALL T rounds.
    dp_opt.attach_step_hook(accountant.get_optimizer_hook_fn(sample_rate=sample_rate))

    for bx_num, bx_cat, by in dp_loader:
        if len(by) == 0:
            continue
        dp_opt.zero_grad(set_to_none=True)
        logits = gsm(bx_num.to(device), bx_cat.to(device))
        loss = criterion(logits, by.to(device))
        loss.backward()
        dp_opt.step()

    return _strip_opacus_prefix(gsm.state_dict())


def _plot_opacus_curve(summary_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    sub = summary_df[summary_df["noise_multiplier"].notna()].sort_values("eps_max_bank")
    ax.errorbar(
        sub["eps_max_bank"],
        sub["final_pr_auc_mean"],
        yerr=sub["final_pr_auc_std"],
        marker="o",
        capsize=4,
        linewidth=1.8,
        label="FedAvg-MLP + Opacus DP-SGD (max per-bank ε, δ=1e-5)",
    )
    ref = summary_df[summary_df["noise_multiplier"].isna()]
    if len(ref) == 1:
        ax.axhline(
            float(ref["final_pr_auc_mean"].iloc[0]),
            linestyle="--",
            color="#2ca02c",
            label=f"Non-DP FedAvg-MLP (ε=∞): {float(ref['final_pr_auc_mean'].iloc[0]):.4f}",
        )
    ax.set_xscale("log")
    ax.set_xlabel("Record-Level Epsilon ε (worst bank, δ=1e-5, composed over T=20 rounds)")
    ax.set_ylabel("Pooled Val PR-AUC (Final Round 20)")
    ax.set_title("Phase 2 P6 (Optional): Record-Level Opacus DP-SGD on BaselineMLP Only")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_p6_opacus_mlp(save_outputs: bool = True) -> dict[str, Any]:
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    fed_proc_dir = proc_dir / "v1_fed"
    fed_art_dir = resolve_path(cfg["paths"]["artifacts_dir"]) / "v1_fed"
    fed_rep_dir = resolve_path(cfg["paths"]["reports_dir"]) / "fed"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Opacus FedAvg-MLP running on device={device} (T={FIXED_ROUNDS}, max_grad_norm={MAX_GRAD_NORM}, delta={DELTA})", flush=True)

    meta = pd.read_parquet(proc_dir / "meta.parquet")
    feat_info = json.loads((fed_art_dir / "features.json").read_text(encoding="utf-8"))
    vocab_info = json.loads((fed_art_dir / "vocab.json").read_text(encoding="utf-8"))
    vocab_sizes = [vocab_info["vocab_sizes"][c] for c in feat_info["cat_features"]]
    num_features = len(feat_info["num_features"])

    # Validate BaselineMLP compatibility with Opacus once up front.
    test_mlp = BaselineMLP(num_features=num_features, vocab_sizes=vocab_sizes, d_model=D_MODEL, n_blocks=N_LAYERS, dropout=DROPOUT)
    errs = ModuleValidator.validate(test_mlp, strict=False)
    print(f"Opacus ModuleValidator.validate(BaselineMLP) issues: {errs}", flush=True)
    assert len(errs) == 0, f"BaselineMLP failed Opacus validation: {errs}"

    splits = meta["split"].to_numpy(dtype=str)
    tr_mask = splits == "train"
    va_idx = np.flatnonzero(splits == "val")
    X_num = np.load(fed_proc_dir / "X_num.npy")
    X_cat = np.load(fed_proc_dir / "X_cat.npy")
    y = np.load(fed_proc_dir / "y.npy")
    bank_ids = meta["bank_id"].to_numpy(dtype=np.int8)

    bank_data = []
    tot_pos, tot_neg = 0, 0
    for bid in range(NUM_BANKS):
        sel = tr_mask & (bank_ids == bid)
        by = y[sel]
        tot_pos += int(by.sum())
        tot_neg += int(len(by) - int(by.sum()))
        bank_data.append(
            {
                "bank_id": bid,
                "n": int(sel.sum()),
                "x_num": torch.from_numpy(np.ascontiguousarray(X_num[sel], dtype=np.float32)).to(device),
                "x_cat": torch.from_numpy(np.ascontiguousarray(X_cat[sel], dtype=np.int64)).to(device),
                "y_t": torch.from_numpy(np.ascontiguousarray(by, dtype=np.float32)).to(device),
            }
        )
    global_pw = float(math.sqrt(tot_neg / max(tot_pos, 1)))
    va_x_num = torch.from_numpy(np.ascontiguousarray(X_num[va_idx], dtype=np.float32)).to(device)
    va_x_cat = torch.from_numpy(np.ascontiguousarray(X_cat[va_idx], dtype=np.int64)).to(device)
    va_y_np = y[va_idx]

    runs: list[dict[str, Any]] = []
    settings: list[float | None] = [None] + list(NOISE_MULTIPLIERS)

    for nm in settings:
        label = "FedAvg-MLP_nonDP" if nm is None else f"FedAvg-MLP_Opacus_nm{nm}"
        print(f"\n=== {label} ===", flush=True)
        for seed in SEEDS:
            _set_seed(seed)
            t0 = time.perf_counter()
            global_model = BaselineMLP(
                num_features=num_features,
                vocab_sizes=vocab_sizes,
                d_model=D_MODEL,
                n_blocks=N_LAYERS,
                dropout=DROPOUT,
            ).to(device)
            global_state = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()}
            accountants = [RDPAccountant() if nm is not None else None for _ in range(NUM_BANKS)]

            for rnd in range(1, FIXED_ROUNDS + 1):
                c_states = []
                c_weights = []
                for bd, acc in zip(bank_data, accountants):
                    r_seed = seed * 10000 + rnd * 100 + bd["bank_id"]
                    st = _client_train_mlp_round(
                        global_state=global_state,
                        x_num=bd["x_num"],
                        x_cat=bd["x_cat"],
                        y_t=bd["y_t"],
                        vocab_sizes=vocab_sizes,
                        num_features=num_features,
                        global_pos_weight=global_pw,
                        noise_multiplier=nm,
                        accountant=acc,
                        seed=r_seed,
                        device=device,
                    )
                    c_states.append(st)
                    c_weights.append(float(bd["n"]))
                global_state = fedavg_aggregate(c_states, c_weights)

            global_model.load_state_dict({k: v.to(device) for k, v in global_state.items()})
            m = _eval_mlp(global_model, va_x_num, va_x_cat, va_y_np)
            elapsed = time.perf_counter() - t0

            if nm is None:
                eps_banks = [math.inf] * NUM_BANKS
            else:
                eps_banks = [float(acc.get_epsilon(delta=DELTA)) for acc in accountants if acc is not None]

            row: dict[str, Any] = {
                "method": label,
                "noise_multiplier": np.nan if nm is None else float(nm),
                "rounds": FIXED_ROUNDS,
                "max_grad_norm": MAX_GRAD_NORM,
                "delta": DELTA,
                "seed": seed,
                "final_pr_auc": float(m["pr_auc"]),
                "final_roc_auc": float(m["roc_auc"]),
                "final_rec1fpr": float(m["recall_at_1pct_fpr"]),
                "eps_min_bank": float(min(eps_banks)),
                "eps_mean_bank": float(np.mean(eps_banks)),
                "eps_max_bank": float(max(eps_banks)),
                "elapsed_sec": float(elapsed),
            }
            for b in range(NUM_BANKS):
                row[f"eps_bank_{b}"] = eps_banks[b]
            runs.append(row)
            print(
                f"  [{label} s={seed}] PR={m['pr_auc']:.4f} ROC={m['roc_auc']:.4f} "
                f"Rec@1%={m['recall_at_1pct_fpr']:.4f} eps_max={max(eps_banks):.3f} time={elapsed:.1f}s",
                flush=True,
            )

    runs_df = pd.DataFrame(runs)
    summary_df = (
        runs_df.groupby(["method", "noise_multiplier"], dropna=False, sort=False)
        .agg(
            final_pr_auc_mean=("final_pr_auc", "mean"),
            final_pr_auc_std=("final_pr_auc", "std"),
            final_roc_auc_mean=("final_roc_auc", "mean"),
            final_rec1fpr_mean=("final_rec1fpr", "mean"),
            eps_min_bank=("eps_min_bank", "mean"),
            eps_mean_bank=("eps_mean_bank", "mean"),
            eps_max_bank=("eps_max_bank", "mean"),
        )
        .reset_index()
    )

    if save_outputs:
        fed_rep_dir.mkdir(parents=True, exist_ok=True)
        runs_df.to_csv(fed_rep_dir / "p6_opacus_mlp_runs.csv", index=False)
        summary_df.to_csv(fed_rep_dir / "p6_opacus_mlp_summary.csv", index=False)
        _plot_opacus_curve(summary_df, fed_rep_dir / "p6_opacus_mlp_curve.png")
        (fed_rep_dir / "p6_opacus_mlp_summary.json").write_text(
            json.dumps(
                {
                    "mechanism": "record-level Opacus DP-SGD (per-sample clip + Poisson sampling)",
                    "model": "BaselineMLP only (NOT CausalGAT)",
                    "scope_statement": (
                        "This record-level DP-SGD protects individual transactions within each bank. "
                        "It is NOT applied to CausalGAT because neighbor sampling creates cross-record "
                        "dependencies that break the per-record privacy assumption."
                    ),
                    "fixed_rounds": FIXED_ROUNDS,
                    "batch_size": BATCH_SIZE,
                    "max_grad_norm": MAX_GRAD_NORM,
                    "delta": DELTA,
                    "summary": summary_df.to_dict(orient="records"),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    print("\n=== P6 Optional Opacus Record-Level DP-SGD Summary (BaselineMLP) ===")
    print(summary_df.to_string(index=False))
    return {"summary": summary_df.to_dict(orient="records")}


if __name__ == "__main__":
    run_p6_opacus_mlp(save_outputs=True)
