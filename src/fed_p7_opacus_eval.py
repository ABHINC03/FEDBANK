"""Phase 2 P7 final test evaluation for record-level Opacus FedAvg-MLP (BaselineMLP only).

Why this module exists:
- Evaluates the pre-registered Opacus record-level DP-SGD settings on BaselineMLP
  (non-DP, noise_multiplier=1.0, noise_multiplier=2.0; fixed T=20 rounds, no
  early stopping, delta=1e-5, 3 seeds) inside isolated `.venv-opacus`.
- Trains on `train` only, checks that `val` PR-AUC reproduces P6 before reading
  `test`, fits F1 and 1% FPR decision thresholds strictly on `val` per
  checkpoint and seed, and evaluates `test` exactly once.
- Never applied to CausalGAT because neighbor sampling breaks Opacus's
  per-record privacy assumption.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from opacus.accountants import RDPAccountant
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from src.fed_dp_mlp_opacus import (
    BATCH_SIZE,
    D_MODEL,
    DELTA,
    DROPOUT,
    FIXED_ROUNDS,
    MAX_GRAD_NORM,
    N_LAYERS,
    NUM_BANKS,
    SEEDS,
    _client_train_mlp_round,
    _set_seed,
    fedavg_aggregate,
)
from src.io import load_config, resolve_path
from src.metrics import (
    best_f1_threshold,
    evaluate_binary_predictions,
    threshold_at_fpr,
)
from src.model import BaselineMLP


P7_OPACUS_SETTINGS: tuple[float | None, ...] = (None, 1.0, 2.0)
P6_VAL_REF = {
    "FedAvg-MLP_nonDP": 0.518085,
    "FedAvg-MLP_Opacus_nm1.0": 0.421668,
    "FedAvg-MLP_Opacus_nm2.0": 0.389036,
}


@torch.no_grad()
def _predict_mlp(
    model: BaselineMLP,
    x_num: torch.Tensor,
    x_cat: torch.Tensor,
    batch_size: int = 4096,
) -> np.ndarray:
    model.eval()
    probs = []
    for start in range(0, len(x_num), batch_size):
        logits = model(x_num[start : start + batch_size], x_cat[start : start + batch_size])
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(probs)


def _eval_with_val_thrs(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thr_f1: float,
    thr_1fpr: float,
) -> dict[str, float]:
    base = evaluate_binary_predictions(y_true, y_prob)
    pred_f1 = (y_prob >= thr_f1).astype(np.int8)
    pred_1fpr = (y_prob >= thr_1fpr).astype(np.int8)
    neg_mask = y_true == 0
    pos_mask = y_true == 1
    return {
        **base,
        "f1_at_val_thr": float(f1_score(y_true, pred_f1, zero_division=0)),
        "bal_acc_at_val_thr": float(balanced_accuracy_score(y_true, pred_f1)),
        "acc_at_val_thr": float(accuracy_score(y_true, pred_f1)),
        "fpr_at_val_1fpr_thr": float(pred_1fpr[neg_mask].mean()) if neg_mask.any() else 0.0,
        "tpr_at_val_1fpr_thr": float(pred_1fpr[pos_mask].mean()) if pos_mask.any() else 0.0,
    }


def run_p7_opacus_eval() -> None:
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    fed_proc_dir = proc_dir / "v1_fed"
    fed_art_dir = resolve_path(cfg["paths"]["artifacts_dir"]) / "v1_fed"
    ckpt_dir = resolve_path(cfg["paths"]["artifacts_dir"]) / "checkpoints" / "p7"
    fed_rep_dir = resolve_path(cfg["paths"]["reports_dir"]) / "fed"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    fed_rep_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"P7 Opacus FedAvg-MLP on device={device} (T={FIXED_ROUNDS}, max_grad_norm={MAX_GRAD_NORM}, delta={DELTA})", flush=True)

    meta = pd.read_parquet(proc_dir / "meta.parquet")
    feat_info = json.loads((fed_art_dir / "features.json").read_text(encoding="utf-8"))
    vocab_info = json.loads((fed_art_dir / "vocab.json").read_text(encoding="utf-8"))
    vocab_sizes = [vocab_info["vocab_sizes"][c] for c in feat_info["cat_features"]]
    num_features = len(feat_info["num_features"])

    splits = meta["split"].to_numpy(dtype=str)
    tr_mask = splits == "train"
    va_idx = np.flatnonzero(splits == "val")
    te_idx = np.flatnonzero(splits == "test")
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

    # Phase A: train & validate all 9 runs BEFORE reading test!
    trained: list[dict[str, Any]] = []
    for nm in P7_OPACUS_SETTINGS:
        label = "FedAvg-MLP_nonDP" if nm is None else f"FedAvg-MLP_Opacus_nm{nm}"
        print(f"\n=== [Phase A: train+val] {label} ===", flush=True)
        val_prs = []
        for seed in SEEDS:
            ckpt_path = ckpt_dir / f"opacus_{label}_s{seed}.pt"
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

            torch.save(global_state, ckpt_path)
            global_model.load_state_dict({k: v.to(device) for k, v in global_state.items()})
            p_va = _predict_mlp(global_model, va_x_num, va_x_cat)
            m_va = evaluate_binary_predictions(va_y_np, p_va)
            thr_f1 = best_f1_threshold(va_y_np, p_va)
            thr_1fpr = threshold_at_fpr(va_y_np, p_va, 0.01)
            eps_banks = (
                [math.inf] * NUM_BANKS
                if nm is None
                else [float(acc.get_epsilon(delta=DELTA)) for acc in accountants if acc is not None]
            )
            val_prs.append(m_va["pr_auc"])
            trained.append(
                {
                    "label": label,
                    "nm": nm,
                    "seed": seed,
                    "ckpt_path": ckpt_path,
                    "val_m": m_va,
                    "thr_f1": thr_f1,
                    "thr_1fpr": thr_1fpr,
                    "eps_min": float(min(eps_banks)),
                    "eps_mean": float(np.mean(eps_banks)),
                    "eps_max": float(max(eps_banks)),
                    "elapsed_sec": float(time.perf_counter() - t0),
                }
            )
            print(
                f"  [{label} s={seed}] val_PR={m_va['pr_auc']:.4f} eps_max={max(eps_banks):.3f} "
                f"thr_f1={thr_f1:.4f} thr_1fpr={thr_1fpr:.4f} time={time.perf_counter() - t0:.1f}s",
                flush=True,
            )
        mean_val = float(np.mean(val_prs))
        ref_val = P6_VAL_REF[label]
        print(f"  Val repro check {label}: got={mean_val:.4f} vs P6={ref_val:.4f} (diff={mean_val - ref_val:+.4f})", flush=True)

    # Phase B: single-pass test evaluation using frozen val thresholds.
    print("\n=== [Phase B: single-pass TEST] Opacus FedAvg-MLP ===", flush=True)
    te_x_num = torch.from_numpy(np.ascontiguousarray(X_num[te_idx], dtype=np.float32)).to(device)
    te_x_cat = torch.from_numpy(np.ascontiguousarray(X_cat[te_idx], dtype=np.int64)).to(device)
    te_y_np = y[te_idx]

    rows: list[dict[str, Any]] = []
    for item in trained:
        model = BaselineMLP(
            num_features=num_features,
            vocab_sizes=vocab_sizes,
            d_model=D_MODEL,
            n_blocks=N_LAYERS,
            dropout=DROPOUT,
        ).to(device)
        model.load_state_dict(torch.load(item["ckpt_path"], map_location=device, weights_only=True))
        p_te = _predict_mlp(model, te_x_num, te_x_cat)
        m_te = _eval_with_val_thrs(te_y_np, p_te, item["thr_f1"], item["thr_1fpr"])
        rows.append(
            {
                "method": item["label"],
                "noise_multiplier": np.nan if item["nm"] is None else float(item["nm"]),
                "rounds": FIXED_ROUNDS,
                "delta": DELTA,
                "seed": item["seed"],
                "eps_min_bank": item["eps_min"],
                "eps_mean_bank": item["eps_mean"],
                "eps_max_bank": item["eps_max"],
                "val_pr_auc": item["val_m"]["pr_auc"],
                "val_roc_auc": item["val_m"]["roc_auc"],
                "val_rec1fpr": item["val_m"]["recall_at_1pct_fpr"],
                "val_thr_f1": item["thr_f1"],
                "val_thr_1fpr": item["thr_1fpr"],
                "test_pr_auc": m_te["pr_auc"],
                "test_roc_auc": m_te["roc_auc"],
                "test_rec1fpr": m_te["recall_at_1pct_fpr"],
                "test_f1_at_val_thr": m_te["f1_at_val_thr"],
                "test_bal_acc_at_val_thr": m_te["bal_acc_at_val_thr"],
                "test_acc_at_val_thr": m_te["acc_at_val_thr"],
                "test_fpr_at_val_1fpr_thr": m_te["fpr_at_val_1fpr_thr"],
                "test_tpr_at_val_1fpr_thr": m_te["tpr_at_val_1fpr_thr"],
                "elapsed_sec": item["elapsed_sec"],
            }
        )

    runs_df = pd.DataFrame(rows)
    summary_df = (
        runs_df.groupby(["method", "noise_multiplier"], dropna=False, sort=False)
        .agg(
            eps_min_bank=("eps_min_bank", "mean"),
            eps_mean_bank=("eps_mean_bank", "mean"),
            eps_max_bank=("eps_max_bank", "mean"),
            val_pr_mean=("val_pr_auc", "mean"),
            val_pr_std=("val_pr_auc", "std"),
            test_pr_mean=("test_pr_auc", "mean"),
            test_pr_std=("test_pr_auc", "std"),
            test_roc_mean=("test_roc_auc", "mean"),
            test_roc_std=("test_roc_auc", "std"),
            test_rec1_mean=("test_rec1fpr", "mean"),
            test_rec1_std=("test_rec1fpr", "std"),
            test_f1_mean=("test_f1_at_val_thr", "mean"),
            test_acc_mean=("test_acc_at_val_thr", "mean"),
        )
        .reset_index()
    )
    runs_df.to_csv(fed_rep_dir / "p7_opacus_mlp_runs.csv", index=False)
    summary_df.to_csv(fed_rep_dir / "p7_opacus_mlp_summary.csv", index=False)
    print("\n=== P7 Opacus FedAvg-MLP Final Test Summary ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    run_p7_opacus_eval()
