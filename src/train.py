"""Training, sanity checks, pos_weight ablation, and 3-model comparison (LightGBM, MLP, GAT) on val.

Why this module exists:
- Implements Section 11's disciplined training protocol: AdamW (lr=1e-3, wd=1e-4),
  mixed precision on CUDA, gradient clipping (1.0), early stopping on val PR-AUC
  (patience=8), and loss computed strictly on train nodes.
- Verifies sanity first (2,000-node overfit and shuffled-label random baseline)
  before running `pos_weight` ablation (`1`, `sqrt(neg/pos)`, `neg/pos`) and the
  3-seed LightGBM vs MLP vs GAT comparison on frozen dataset `v1`.
- Never touches `test` or `monitor` splits during M5 model selection.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, f1_score

from src.io import load_config, resolve_path
from src.metrics import best_f1_threshold, evaluate_binary_predictions, threshold_at_fpr
from src.model import BaselineMLP, CausalGAT
from src.sampler import CausalNeighborSampler


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _compute_all_val_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Compute primary ranking metrics plus val-thresholded F1, balanced accuracy, and accuracy."""
    base = evaluate_binary_predictions(y_true, y_prob)
    thr_05 = 0.5
    thr_f1 = best_f1_threshold(y_true, y_prob)
    pred_05 = (y_prob >= thr_05).astype(np.int8)
    pred_f1 = (y_prob >= thr_f1).astype(np.int8)
    return {
        **base,
        "val_best_f1_thr": float(thr_f1),
        "val_f1_at_best_thr": float(f1_score(y_true, pred_f1, zero_division=0)),
        "val_bal_acc_at_best_thr": float(balanced_accuracy_score(y_true, pred_f1)),
        "val_acc_at_best_thr": float(accuracy_score(y_true, pred_f1)),
        "val_acc_at_05": float(accuracy_score(y_true, pred_05)),
        "val_bal_acc_at_05": float(balanced_accuracy_score(y_true, pred_05)),
    }


def load_v1_train_val_tensors(
    device: torch.device,
) -> dict[str, Any]:
    """Load frozen v1 arrays and causal graph restricted to [:max_val_idx + 1]."""
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    art_dir = resolve_path(cfg["paths"]["artifacts_dir"])

    meta = pd.read_parquet(proc_dir / "meta.parquet")
    X_num = np.load(proc_dir / "X_num.npy")
    X_cat = np.load(proc_dir / "X_cat.npy")
    y = np.load(proc_dir / "y.npy")
    graph = np.load(proc_dir / "graph_v1.npz")

    feat_info = json.loads((art_dir / "features.json").read_text(encoding="utf-8"))
    vocab_info = json.loads((art_dir / "vocab.json").read_text(encoding="utf-8"))
    vocab_sizes = [vocab_info["vocab_sizes"][c] for c in feat_info["cat_features"]]

    tr_idx = np.flatnonzero((meta["split"] == "train").to_numpy())
    va_idx = np.flatnonzero((meta["split"] == "val").to_numpy())
    n_tv = int(va_idx.max()) + 1

    # Val nodes may read features (never labels) of earlier nodes up to n_tv.
    return {
        "x_num": torch.from_numpy(np.ascontiguousarray(X_num[:n_tv], dtype=np.float32)).to(device),
        "x_cat": torch.from_numpy(np.ascontiguousarray(X_cat[:n_tv], dtype=np.int64)).to(device),
        "y_all_np": y[:n_tv],
        "y_tr_t": torch.from_numpy(np.ascontiguousarray(y[tr_idx], dtype=np.float32)).to(device),
        "y_tr_np": y[tr_idx],
        "y_va_np": y[va_idx],
        "tr_idx_np": tr_idx,
        "va_idx_np": va_idx,
        "tr_idx_t": torch.from_numpy(tr_idx).to(device),
        "va_idx_t": torch.from_numpy(va_idx).to(device),
        "nbr": torch.from_numpy(np.ascontiguousarray(graph["nbr"][:n_tv], dtype=np.int64)).to(device),
        "etype": torch.from_numpy(np.ascontiguousarray(graph["etype"][:n_tv], dtype=np.int64)).to(device),
        "mask": torch.from_numpy(np.ascontiguousarray(graph["mask"][:n_tv], dtype=bool)).to(device),
        "log_dt": torch.from_numpy(np.ascontiguousarray(graph["log_dt"][:n_tv], dtype=np.float32)).to(device),
        "vocab_sizes": vocab_sizes,
        "num_features": int(X_num.shape[1]),
        "num_names": feat_info["num_features"],
        "cat_names": feat_info["cat_features"],
        "X_num_np": X_num[:n_tv],
        "X_cat_np": X_cat[:n_tv],
    }


@torch.no_grad()
def predict_gat(
    model: CausalGAT,
    sampler: CausalNeighborSampler,
    x_num: torch.Tensor,
    x_cat: torch.Tensor,
    node_indices: torch.Tensor,
    batch_size: int = 2048,
    use_amp: bool = True,
) -> np.ndarray:
    """Evaluate GAT logits over target `node_indices` and return probabilities."""
    model.eval()
    probs = []
    device_type = x_num.device.type
    for start in range(0, len(node_indices), batch_size):
        b_nodes = node_indices[start : start + batch_size]
        in_nodes, blocks = sampler.sample_blocks(b_nodes)
        with torch.amp.autocast(device_type, enabled=use_amp and device_type == "cuda"):
            logits = model(x_num[in_nodes], x_cat[in_nodes], blocks)
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(probs)


def train_gat_run(
    data: dict[str, Any],
    seed: int = 42,
    pos_weight: float = 1.0,
    max_epochs: int = 50,
    patience: int = 8,
    batch_size: int = 1024,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    train_nodes_override: torch.Tensor | None = None,
    y_train_override: torch.Tensor | None = None,
    eval_split: str = "val",
    save_ckpt_path: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train 3-layer CausalGAT with OOM batch fallback, gradient/VRAM logging, and val early stop."""
    _set_seed(seed)
    device = data["x_num"].device
    use_amp = device.type == "cuda"

    tr_nodes = data["tr_idx_t"] if train_nodes_override is None else train_nodes_override
    y_tr_t = data["y_tr_t"] if y_train_override is None else y_train_override
    va_nodes = tr_nodes if eval_split == "train_override" else data["va_idx_t"]
    y_eval_np = y_tr_t.cpu().numpy().astype(np.int8) if eval_split == "train_override" else data["y_va_np"]

    sampler = CausalNeighborSampler(
        data["nbr"], data["etype"], data["mask"], data["log_dt"], fanouts=(10, 5, 3)
    )

    cur_batch_size = batch_size
    while True:
        try:
            _set_seed(seed)
            model = CausalGAT(
                num_features=data["num_features"],
                vocab_sizes=data["vocab_sizes"],
                d_model=128,
                n_layers=3,
                n_heads=4,
                n_etypes=5,
                dropout=0.3,
            ).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
            pw_tensor = torch.tensor([pos_weight], dtype=torch.float32, device=device)
            criterion = nn.BCEWithLogitsLoss(pos_weight=pw_tensor)
            gen = torch.Generator(device=device).manual_seed(seed)

            best_pr = -1.0
            best_epoch = 0
            best_metrics: dict[str, float] = {}
            best_probs: np.ndarray | None = None
            best_state = None
            no_improve = 0
            history: list[dict[str, Any]] = []

            for epoch in range(1, max_epochs + 1):
                if use_amp:
                    torch.cuda.reset_peak_memory_stats(device)
                model.train()
                perm = torch.randperm(len(tr_nodes), generator=gen, device=device)
                total_loss = 0.0
                n_seen = 0
                grad_norms: list[float] = []

                for start in range(0, len(tr_nodes), cur_batch_size):
                    idx = perm[start : start + cur_batch_size]
                    b_nodes = tr_nodes[idx]
                    in_nodes, blocks = sampler.sample_blocks(b_nodes)

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        logits = model(data["x_num"][in_nodes], data["x_cat"][in_nodes], blocks)
                        loss = criterion(logits, y_tr_t[idx])

                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                    grad_norms.append(gnorm)
                    scaler.step(optimizer)
                    scaler.update()

                    bs = len(b_nodes)
                    total_loss += float(loss.item()) * bs
                    n_seen += bs

                train_loss = total_loss / max(n_seen, 1)
                eval_probs = predict_gat(
                    model, sampler, data["x_num"], data["x_cat"], va_nodes, batch_size=max(cur_batch_size, 1024), use_amp=use_amp
                )
                m = _compute_all_val_metrics(y_eval_np, eval_probs)
                gpu_mb = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if use_amp else 0.0

                row = {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "pr_auc": m["pr_auc"],
                    "roc_auc": m["roc_auc"],
                    "rec1fpr": m["recall_at_1pct_fpr"],
                    "val_f1": m["val_f1_at_best_thr"],
                    "val_bal_acc": m["val_bal_acc_at_best_thr"],
                    "val_acc": m["val_acc_at_best_thr"],
                    "grad_norm_mean": float(np.mean(grad_norms)),
                    "grad_norm_max": float(np.max(grad_norms)),
                    "gpu_mem_mb": gpu_mb,
                }
                history.append(row)

                if verbose and (epoch <= 3 or epoch % 5 == 0 or m["pr_auc"] > best_pr):
                    print(
                        f"  [GAT s={seed} pw={pos_weight:.2f} ep={epoch:02d}] "
                        f"loss={train_loss:.4f} PR={m['pr_auc']:.4f} ROC={m['roc_auc']:.4f} "
                        f"Rec@1%={m['recall_at_1pct_fpr']:.4f} Acc={m['val_acc_at_best_thr']:.4f} "
                        f"BalAcc={m['val_bal_acc_at_best_thr']:.4f} gnorm={row['grad_norm_mean']:.2f} vram={gpu_mb:.0f}MB",
                        flush=True,
                    )

                if m["pr_auc"] > best_pr + 1e-5:
                    best_pr = m["pr_auc"]
                    best_epoch = epoch
                    best_metrics = m
                    best_probs = eval_probs
                    best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        break

            if save_ckpt_path is not None and best_state is not None:
                save_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(best_state, save_ckpt_path)

            return {
                "best_epoch": best_epoch,
                "best_metrics": best_metrics,
                "best_probs": best_probs,
                "history": history,
                "batch_size_used": cur_batch_size,
            }
        except torch.cuda.OutOfMemoryError:
            if use_amp:
                torch.cuda.empty_cache()
            if cur_batch_size <= 256:
                raise
            cur_batch_size //= 2
            print(f"CUDA OOM encountered; lowering GAT batch_size to {cur_batch_size}", flush=True)


def train_mlp_run(
    data: dict[str, Any],
    seed: int = 42,
    pos_weight: float = 1.0,
    max_epochs: int = 50,
    patience: int = 8,
    batch_size: int = 1024,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    save_ckpt_path: Path | None = None,
) -> dict[str, Any]:
    """Train matched-capacity BaselineMLP on frozen v1 with identical training loop."""
    _set_seed(seed)
    device = data["x_num"].device
    use_amp = device.type == "cuda"

    model = BaselineMLP(
        num_features=data["num_features"],
        vocab_sizes=data["vocab_sizes"],
        d_model=128,
        n_blocks=3,
        dropout=0.3,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    pw_tensor = torch.tensor([pos_weight], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw_tensor)
    gen = torch.Generator(device=device).manual_seed(seed)

    tr_nodes = data["tr_idx_t"]
    va_nodes = data["va_idx_t"]
    y_tr_t = data["y_tr_t"]
    y_va_np = data["y_va_np"]

    best_pr = -1.0
    best_epoch = 0
    best_metrics: dict[str, float] = {}
    best_probs: np.ndarray | None = None
    best_state = None
    no_improve = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, max_epochs + 1):
        if use_amp:
            torch.cuda.reset_peak_memory_stats(device)
        model.train()
        perm = torch.randperm(len(tr_nodes), generator=gen, device=device)
        total_loss = 0.0
        n_seen = 0
        grad_norms: list[float] = []

        for start in range(0, len(tr_nodes), batch_size):
            idx = perm[start : start + batch_size]
            b_nodes = tr_nodes[idx]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(data["x_num"][b_nodes], data["x_cat"][b_nodes])
                loss = criterion(logits, y_tr_t[idx])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            grad_norms.append(gnorm)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item()) * len(b_nodes)
            n_seen += len(b_nodes)

        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
            va_probs_list = []
            for start in range(0, len(va_nodes), 4096):
                b_nodes = va_nodes[start : start + 4096]
                logits = model(data["x_num"][b_nodes], data["x_cat"][b_nodes])
                va_probs_list.append(torch.sigmoid(logits.float()).cpu().numpy())
            va_probs = np.concatenate(va_probs_list)

        m = _compute_all_val_metrics(y_va_np, va_probs)
        gpu_mb = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if use_amp else 0.0
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / max(n_seen, 1),
                "pr_auc": m["pr_auc"],
                "roc_auc": m["roc_auc"],
                "rec1fpr": m["recall_at_1pct_fpr"],
                "val_f1": m["val_f1_at_best_thr"],
                "val_bal_acc": m["val_bal_acc_at_best_thr"],
                "val_acc": m["val_acc_at_best_thr"],
                "grad_norm_mean": float(np.mean(grad_norms)),
                "grad_norm_max": float(np.max(grad_norms)),
                "gpu_mem_mb": gpu_mb,
            }
        )

        if m["pr_auc"] > best_pr + 1e-5:
            best_pr = m["pr_auc"]
            best_epoch = epoch
            best_metrics = m
            best_probs = va_probs
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if save_ckpt_path is not None and best_state is not None:
        save_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, save_ckpt_path)

    return {
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "best_probs": best_probs,
        "history": history,
    }


def train_lgbm_run(
    data: dict[str, Any],
    seed: int = 42,
    save_model_path: Path | None = None,
) -> dict[str, Any]:
    """Train LightGBM on frozen v1 with val PR-AUC early stopping."""
    tr_idx = data["tr_idx_np"]
    va_idx = data["va_idx_np"]

    X_tr = np.ascontiguousarray(
        np.hstack([data["X_num_np"][tr_idx], data["X_cat_np"][tr_idx].astype(np.float32)])
    )
    X_va = np.ascontiguousarray(
        np.hstack([data["X_num_np"][va_idx], data["X_cat_np"][va_idx].astype(np.float32)])
    )
    cat_idx = list(range(data["num_features"], data["num_features"] + len(data["cat_names"])))

    model = lgb.LGBMClassifier(
        n_estimators=1500,
        learning_rate=0.03,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=8,
        verbose=-1,
    )
    model.fit(
        X_tr,
        data["y_tr_np"],
        eval_set=[(X_va, data["y_va_np"])],
        eval_metric="average_precision",
        categorical_feature=cat_idx,
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    probs = model.predict_proba(X_va, num_threads=8)[:, 1]
    if save_model_path is not None:
        save_model_path.parent.mkdir(parents=True, exist_ok=True)
        model.booster_.save_model(str(save_model_path))

    return {
        "best_epoch": int(model.best_iteration_ or 1500),
        "best_metrics": _compute_all_val_metrics(data["y_va_np"], probs),
        "best_probs": probs,
    }


def run_sanity_checks(data: dict[str, Any], seed: int = 42) -> dict[str, Any]:
    """Run Section 11 sanity checks: 2,000-node overfit and shuffled-label random baseline."""
    print("\n=== Sanity Check 1: Overfit 2,000 train nodes ===", flush=True)
    rng = np.random.default_rng(seed)
    tr_idx = data["tr_idx_np"]
    pos_idx = tr_idx[data["y_tr_np"] == 1]
    neg_idx = tr_idx[data["y_tr_np"] == 0]
    # Sample 2,000 train nodes preserving class presence for sharp memorization check.
    n_pos_sub = min(200, len(pos_idx))
    sub_idx = np.sort(
        np.concatenate(
            [
                rng.choice(pos_idx, size=n_pos_sub, replace=False),
                rng.choice(neg_idx, size=2000 - n_pos_sub, replace=False),
            ]
        )
    )
    device = data["x_num"].device
    sub_nodes_t = torch.from_numpy(sub_idx).to(device)
    sub_y_t = torch.from_numpy(data["y_all_np"][sub_idx].astype(np.float32)).to(device)

    overfit_res = train_gat_run(
        data,
        seed=seed,
        pos_weight=1.0,
        max_epochs=85,
        patience=85,
        batch_size=256,
        lr=1e-3,
        weight_decay=0.0,
        train_nodes_override=sub_nodes_t,
        y_train_override=sub_y_t,
        eval_split="train_override",
        verbose=False,
    )
    ov_m = overfit_res["best_metrics"]
    ov_loss = overfit_res["history"][-1]["train_loss"]
    print(
        f"Overfit 2,000 nodes -> final_loss={ov_loss:.4f}, best_PR-AUC={ov_m['pr_auc']:.4f}, "
        f"ROC-AUC={ov_m['roc_auc']:.4f}, Acc={ov_m['val_acc_at_best_thr']:.4f}",
        flush=True,
    )

    print("\n=== Sanity Check 2: Shuffled train labels -> val PR-AUC near fraud rate ===", flush=True)
    shuf_y = rng.permutation(data["y_tr_np"]).astype(np.float32)
    shuf_y_t = torch.from_numpy(shuf_y).to(device)
    shuf_res = train_gat_run(
        data,
        seed=seed,
        pos_weight=1.0,
        max_epochs=8,
        patience=8,
        batch_size=1024,
        lr=1e-3,
        weight_decay=1e-4,
        y_train_override=shuf_y_t,
        eval_split="val",
        verbose=False,
    )
    shuf_last = shuf_res["history"][-1]
    val_fraud_rate = float(data["y_va_np"].mean())
    print(
        f"Shuffled labels (ep 8) -> val PR-AUC={shuf_last['pr_auc']:.4f} (val fraud rate={val_fraud_rate:.4f}), "
        f"ROC-AUC={shuf_last['roc_auc']:.4f}, Rec@1%FPR={shuf_last['rec1fpr']:.4f}",
        flush=True,
    )

    assert ov_m["pr_auc"] > 0.90, f"2,000-node overfit failed: PR-AUC={ov_m['pr_auc']:.4f}"
    assert shuf_last["pr_auc"] < val_fraud_rate + 0.05, (
        f"Shuffled-label check suspicious: PR-AUC={shuf_last['pr_auc']:.4f} vs rate={val_fraud_rate:.4f}"
    )
    return {
        "overfit_2000": {"final_loss": ov_loss, **ov_m},
        "shuffled_labels": {"val_fraud_rate": val_fraud_rate, **shuf_last},
    }


def run_m5_pipeline() -> dict[str, Any]:
    """Execute sanity checks, pos_weight ablation, and 3-seed LightGBM vs MLP vs GAT comparison on val."""
    cfg = load_config()
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    art_dir = resolve_path(cfg["paths"]["artifacts_dir"])
    ckpt_dir = art_dir / "checkpoints"
    reports_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running M5 on device: {device}", flush=True)
    data = load_v1_train_val_tensors(device)

    sanity = run_sanity_checks(data, seed=42)

    # Compare pos_weight = 1, sqrt(neg/pos), neg/pos on val (seed=42).
    n_pos = int((data["y_tr_np"] == 1).sum())
    n_neg = int((data["y_tr_np"] == 0).sum())
    ratio = n_neg / max(n_pos, 1)
    sqrt_ratio = float(np.sqrt(ratio))
    pw_candidates = [
        ("pw_1", 1.0),
        ("pw_sqrt", sqrt_ratio),
        ("pw_full", float(ratio)),
    ]

    print(f"\n=== pos_weight ablation on val (neg={n_neg:,}, pos={n_pos:,}, sqrt={sqrt_ratio:.2f}, full={ratio:.2f}) ===", flush=True)
    pw_rows = []
    for label, pw in pw_candidates:
        res = train_gat_run(data, seed=42, pos_weight=pw, max_epochs=35, patience=8, batch_size=1024)
        m = res["best_metrics"]
        pw_rows.append({"label": label, "pos_weight": pw, "best_epoch": res["best_epoch"], **m})
        print(
            f"[{label} pw={pw:.3f}] best_ep={res['best_epoch']} | PR-AUC={m['pr_auc']:.4f} "
            f"ROC-AUC={m['roc_auc']:.4f} Rec@1%FPR={m['recall_at_1pct_fpr']:.4f} "
            f"F1={m['val_f1_at_best_thr']:.4f} BalAcc={m['val_bal_acc_at_best_thr']:.4f} Acc={m['val_acc_at_best_thr']:.4f}",
            flush=True,
        )
    pw_df = pd.DataFrame(pw_rows)
    pw_df.to_csv(reports_dir / "m5_pos_weight_ablation.csv", index=False)
    best_pw_row = pw_df.sort_values("pr_auc", ascending=False).iloc[0]
    best_pw = float(best_pw_row["pos_weight"])
    print(f"Selected pos_weight={best_pw:.4f} ({best_pw_row['label']})", flush=True)

    # 3-seed comparison on the exact same frozen v1 data: LightGBM vs MLP vs GAT.
    seeds = (42, 43, 44)
    all_runs: list[dict[str, Any]] = []
    histories: list[dict[str, Any]] = []
    val_preds: dict[str, np.ndarray] = {}

    print("\n=== 3-seed comparison on val (LightGBM, BaselineMLP, CausalGAT) ===", flush=True)
    for s in seeds:
        t0 = time.time()
        lgb_res = train_lgbm_run(data, seed=s, save_model_path=ckpt_dir / f"lgbm_seed{s}.txt")
        m_lgb = lgb_res["best_metrics"]
        val_preds[f"lgbm_seed{s}"] = lgb_res["best_probs"]
        all_runs.append({"model": "LightGBM", "seed": s, "best_epoch": lgb_res["best_epoch"], "time_s": time.time() - t0, **m_lgb})
        print(
            f"[LightGBM s={s}] iters={lgb_res['best_epoch']} | PR={m_lgb['pr_auc']:.4f} ROC={m_lgb['roc_auc']:.4f} "
            f"Rec@1%={m_lgb['recall_at_1pct_fpr']:.4f} F1={m_lgb['val_f1_at_best_thr']:.4f} "
            f"BalAcc={m_lgb['val_bal_acc_at_best_thr']:.4f} Acc={m_lgb['val_acc_at_best_thr']:.4f}",
            flush=True,
        )

        t0 = time.time()
        mlp_res = train_mlp_run(
            data, seed=s, pos_weight=best_pw, max_epochs=45, patience=8, batch_size=1024,
            save_ckpt_path=ckpt_dir / f"mlp_seed{s}.pt",
        )
        m_mlp = mlp_res["best_metrics"]
        val_preds[f"mlp_seed{s}"] = mlp_res["best_probs"]
        all_runs.append({"model": "MLP", "seed": s, "best_epoch": mlp_res["best_epoch"], "time_s": time.time() - t0, **m_mlp})
        for h in mlp_res["history"]:
            histories.append({"model": "MLP", "seed": s, **h})
        print(
            f"[MLP      s={s}] ep={mlp_res['best_epoch']:02d} | PR={m_mlp['pr_auc']:.4f} ROC={m_mlp['roc_auc']:.4f} "
            f"Rec@1%={m_mlp['recall_at_1pct_fpr']:.4f} F1={m_mlp['val_f1_at_best_thr']:.4f} "
            f"BalAcc={m_mlp['val_bal_acc_at_best_thr']:.4f} Acc={m_mlp['val_acc_at_best_thr']:.4f}",
            flush=True,
        )

        t0 = time.time()
        gat_res = train_gat_run(
            data, seed=s, pos_weight=best_pw, max_epochs=45, patience=8, batch_size=1024,
            save_ckpt_path=ckpt_dir / f"gat_seed{s}.pt", verbose=True,
        )
        m_gat = gat_res["best_metrics"]
        val_preds[f"gat_seed{s}"] = gat_res["best_probs"]
        all_runs.append({"model": "CausalGAT", "seed": s, "best_epoch": gat_res["best_epoch"], "time_s": time.time() - t0, **m_gat})
        for h in gat_res["history"]:
            histories.append({"model": "CausalGAT", "seed": s, **h})

    runs_df = pd.DataFrame(all_runs)
    hist_df = pd.DataFrame(histories)
    runs_df.to_csv(reports_dir / "m5_per_seed_runs.csv", index=False)
    hist_df.to_csv(reports_dir / "m5_training_histories.csv", index=False)
    np.savez(resolve_path(cfg["paths"]["interim_dir"]) / "m5_val_preds.npz", **val_preds)

    summary_rows = []
    metric_cols = [
        "pr_auc", "roc_auc", "recall_at_1pct_fpr",
        "val_f1_at_best_thr", "val_bal_acc_at_best_thr", "val_acc_at_best_thr", "val_acc_at_05",
    ]
    for model_name in ["LightGBM", "MLP", "CausalGAT"]:
        sub = runs_df[runs_df["model"] == model_name]
        entry: dict[str, Any] = {"model": model_name}
        for col in metric_cols:
            entry[f"{col}_mean"] = float(sub[col].mean())
            entry[f"{col}_std"] = float(sub[col].std(ddof=1))
        summary_rows.append(entry)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(reports_dir / "m5_model_comparison.csv", index=False)

    with (art_dir / "m5_summary.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "sanity": sanity,
                "best_pos_weight": best_pw,
                "best_pos_weight_label": str(best_pw_row["label"]),
                "summary": summary_rows,
            },
            f,
            indent=2,
        )

    print("\n=== M5 3-Seed Validation Summary ===", flush=True)
    print(
        summary_df[
            ["model", "pr_auc_mean", "pr_auc_std", "roc_auc_mean", "recall_at_1pct_fpr_mean",
             "val_f1_at_best_thr_mean", "val_bal_acc_at_best_thr_mean", "val_acc_at_best_thr_mean"]
        ].to_string(index=False),
        flush=True,
    )
    return {"sanity": sanity, "pw_df": pw_df, "runs_df": runs_df, "summary_df": summary_df}


def _eval_with_frozen_val_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thr_f1: float,
    thr_1fpr: float,
) -> dict[str, float]:
    """Score probabilities using fixed thresholds previously chosen on val."""
    base = evaluate_binary_predictions(y_true, y_prob)
    pred_f1 = (y_prob >= thr_f1).astype(np.int8)
    pred_1fpr = (y_prob >= thr_1fpr).astype(np.int8)
    neg_mask = y_true == 0
    pos_mask = y_true == 1
    fpr_at_thr = float(pred_1fpr[neg_mask].mean()) if neg_mask.any() else 0.0
    tpr_at_thr = float(pred_1fpr[pos_mask].mean()) if pos_mask.any() else 0.0
    return {
        **base,
        "f1_at_val_thr": float(f1_score(y_true, pred_f1, zero_division=0)),
        "bal_acc_at_val_thr": float(balanced_accuracy_score(y_true, pred_f1)),
        "acc_at_val_thr": float(accuracy_score(y_true, pred_f1)),
        "fpr_at_val_1fpr_thr": fpr_at_thr,
        "tpr_at_val_1fpr_thr": tpr_at_thr,
    }


def run_m6_final_eval() -> dict[str, Any]:
    """Run test ONCE and evaluate all 50 monitor drift windows using M5 checkpoints and val thresholds."""
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    art_dir = resolve_path(cfg["paths"]["artifacts_dir"])
    ckpt_dir = art_dir / "checkpoints"
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    interim_dir = resolve_path(cfg["paths"]["interim_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    meta = pd.read_parquet(proc_dir / "meta.parquet")
    X_num = np.load(proc_dir / "X_num.npy")
    X_cat = np.load(proc_dir / "X_cat.npy")
    y = np.load(proc_dir / "y.npy")
    graph = np.load(proc_dir / "graph_v1.npz")
    val_preds = np.load(interim_dir / "m5_val_preds.npz")

    feat_info = json.loads((art_dir / "features.json").read_text(encoding="utf-8"))
    vocab_info = json.loads((art_dir / "vocab.json").read_text(encoding="utf-8"))
    vocab_sizes = [vocab_info["vocab_sizes"][c] for c in feat_info["cat_features"]]

    va_idx = np.flatnonzero((meta["split"] == "val").to_numpy())
    te_idx = np.flatnonzero((meta["split"] == "test").to_numpy())
    mon_win_mask = (meta["window_id"].to_numpy() >= 0)
    eval_nodes = np.concatenate([te_idx, np.flatnonzero(mon_win_mask)])
    y_va = y[va_idx]
    y_te = y[te_idx]

    # Full-graph feature/neighbor tensors on GPU (val/test/monitor read earlier features only, never labels).
    x_num_t = torch.from_numpy(np.ascontiguousarray(X_num, dtype=np.float32)).to(device)
    x_cat_t = torch.from_numpy(np.ascontiguousarray(X_cat, dtype=np.int64)).to(device)
    nbr_t = torch.from_numpy(np.ascontiguousarray(graph["nbr"], dtype=np.int64)).to(device)
    etype_t = torch.from_numpy(np.ascontiguousarray(graph["etype"], dtype=np.int64)).to(device)
    mask_t = torch.from_numpy(np.ascontiguousarray(graph["mask"], dtype=bool)).to(device)
    log_dt_t = torch.from_numpy(np.ascontiguousarray(graph["log_dt"], dtype=np.float32)).to(device)
    sampler = CausalNeighborSampler(nbr_t, etype_t, mask_t, log_dt_t, fanouts=(10, 5, 3))

    eval_nodes_t = torch.from_numpy(eval_nodes).to(device)
    X_eval_lgb = np.ascontiguousarray(
        np.hstack([X_num[eval_nodes], X_cat[eval_nodes].astype(np.float32)])
    )

    seeds = (42, 43, 44)
    model_eval_probs: dict[str, dict[int, np.ndarray]] = {"LightGBM": {}, "MLP": {}, "CausalGAT": {}}
    per_seed_test_rows: list[dict[str, Any]] = []

    n_te = len(te_idx)
    for s in seeds:
        # 1. LightGBM
        booster = lgb.Booster(model_file=str(ckpt_dir / f"lgbm_seed{s}.txt"))
        p_lgb_eval = booster.predict(X_eval_lgb, num_threads=8)
        model_eval_probs["LightGBM"][s] = p_lgb_eval
        thr_f1 = best_f1_threshold(y_va, val_preds[f"lgbm_seed{s}"])
        thr_1fpr = threshold_at_fpr(y_va, val_preds[f"lgbm_seed{s}"], 0.01)
        m_te = _eval_with_frozen_val_thresholds(y_te, p_lgb_eval[:n_te], thr_f1, thr_1fpr)
        per_seed_test_rows.append({"model": "LightGBM", "seed": s, "val_thr_f1": thr_f1, "val_thr_1fpr": thr_1fpr, **m_te})

        # 2. MLP
        mlp = BaselineMLP(X_num.shape[1], vocab_sizes, d_model=128, n_blocks=3, dropout=0.3).to(device)
        mlp.load_state_dict(torch.load(ckpt_dir / f"mlp_seed{s}.pt", map_location=device, weights_only=True))
        mlp.eval()
        p_mlp_list = []
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
            for start in range(0, len(eval_nodes_t), 4096):
                b = eval_nodes_t[start : start + 4096]
                p_mlp_list.append(torch.sigmoid(mlp(x_num_t[b], x_cat_t[b]).float()).cpu().numpy())
        p_mlp_eval = np.concatenate(p_mlp_list)
        model_eval_probs["MLP"][s] = p_mlp_eval
        thr_f1 = best_f1_threshold(y_va, val_preds[f"mlp_seed{s}"])
        thr_1fpr = threshold_at_fpr(y_va, val_preds[f"mlp_seed{s}"], 0.01)
        m_te = _eval_with_frozen_val_thresholds(y_te, p_mlp_eval[:n_te], thr_f1, thr_1fpr)
        per_seed_test_rows.append({"model": "MLP", "seed": s, "val_thr_f1": thr_f1, "val_thr_1fpr": thr_1fpr, **m_te})

        # 3. CausalGAT
        gat = CausalGAT(X_num.shape[1], vocab_sizes, d_model=128, n_layers=3, n_heads=4, n_etypes=5, dropout=0.3).to(device)
        gat.load_state_dict(torch.load(ckpt_dir / f"gat_seed{s}.pt", map_location=device, weights_only=True))
        p_gat_eval = predict_gat(gat, sampler, x_num_t, x_cat_t, eval_nodes_t, batch_size=2048, use_amp=use_amp)
        model_eval_probs["CausalGAT"][s] = p_gat_eval
        thr_f1 = best_f1_threshold(y_va, val_preds[f"gat_seed{s}"])
        thr_1fpr = threshold_at_fpr(y_va, val_preds[f"gat_seed{s}"], 0.01)
        m_te = _eval_with_frozen_val_thresholds(y_te, p_gat_eval[:n_te], thr_f1, thr_1fpr)
        per_seed_test_rows.append({"model": "CausalGAT", "seed": s, "val_thr_f1": thr_f1, "val_thr_1fpr": thr_1fpr, **m_te})

    per_seed_df = pd.DataFrame(per_seed_test_rows)
    per_seed_df.to_csv(reports_dir / "m6_test_per_seed.csv", index=False)

    # Aggregate 3-seed mean +/- std on test AND evaluate 3-seed ensembles on test + 50 monitor windows.
    summary_test_rows: list[dict[str, Any]] = []
    ens_probs_eval: dict[str, np.ndarray] = {}
    ens_thrs: dict[str, tuple[float, float]] = {}

    val_prefix = {"LightGBM": "lgbm", "MLP": "mlp", "CausalGAT": "gat"}
    metric_cols = ["pr_auc", "roc_auc", "recall_at_1pct_fpr", "f1_at_val_thr", "bal_acc_at_val_thr", "acc_at_val_thr"]

    for model_name in ["LightGBM", "MLP", "CausalGAT"]:
        sub = per_seed_df[per_seed_df["model"] == model_name]
        entry: dict[str, Any] = {"model": model_name}
        for col in metric_cols:
            entry[f"{col}_mean"] = float(sub[col].mean())
            entry[f"{col}_std"] = float(sub[col].std(ddof=1))

        p_val_ens = np.mean([val_preds[f"{val_prefix[model_name]}_seed{s}"] for s in seeds], axis=0)
        p_eval_ens = np.mean([model_eval_probs[model_name][s] for s in seeds], axis=0)
        thr_f1_ens = best_f1_threshold(y_va, p_val_ens)
        thr_1fpr_ens = threshold_at_fpr(y_va, p_val_ens, 0.01)
        ens_probs_eval[model_name] = p_eval_ens
        ens_thrs[model_name] = (thr_f1_ens, thr_1fpr_ens)

        m_ens = _eval_with_frozen_val_thresholds(y_te, p_eval_ens[:n_te], thr_f1_ens, thr_1fpr_ens)
        entry["ens_pr_auc"] = m_ens["pr_auc"]
        entry["ens_roc_auc"] = m_ens["roc_auc"]
        entry["ens_rec1fpr"] = m_ens["recall_at_1pct_fpr"]
        entry["ens_acc_at_val_thr"] = m_ens["acc_at_val_thr"]
        summary_test_rows.append(entry)

    test_summary_df = pd.DataFrame(summary_test_rows)
    test_summary_df.to_csv(reports_dir / "m6_test_results.csv", index=False)

    print("\n=== M6 Single-Pass Test Results (58,500 rows, val-frozen thresholds) ===", flush=True)
    print(
        test_summary_df[
            ["model", "pr_auc_mean", "pr_auc_std", "roc_auc_mean", "recall_at_1pct_fpr_mean",
             "f1_at_val_thr_mean", "bal_acc_at_val_thr_mean", "acc_at_val_thr_mean", "ens_pr_auc"]
        ].to_string(index=False),
        flush=True,
    )

    # Evaluate the 50 monitor drift windows (window_id 0..49, 3,000 rows each).
    mon_meta = meta.loc[mon_win_mask].reset_index(drop=True)
    y_mon = y[mon_win_mask]
    win_ids = mon_meta["window_id"].to_numpy()
    dts_mon = mon_meta["TransactionDT"].to_numpy()

    drift_rows: list[dict[str, Any]] = []
    for w in range(50):
        w_mask = win_ids == w
        yw = y_mon[w_mask]
        for model_name in ["LightGBM", "MLP", "CausalGAT"]:
            pw = ens_probs_eval[model_name][n_te:][w_mask]
            thr_f1_ens, thr_1fpr_ens = ens_thrs[model_name]
            mw = _eval_with_frozen_val_thresholds(yw, pw, thr_f1_ens, thr_1fpr_ens)
            drift_rows.append(
                {
                    "window_id": w,
                    "model": model_name,
                    "n_rows": int(w_mask.sum()),
                    "n_fraud": int(yw.sum()),
                    "fraud_rate": float(yw.mean()),
                    "dt_min": int(dts_mon[w_mask].min()),
                    "dt_max": int(dts_mon[w_mask].max()),
                    **mw,
                }
            )

    drift_df = pd.DataFrame(drift_rows)
    drift_df.to_csv(reports_dir / "m6_drift_windows.csv", index=False)

    # Plot 50-window drift curve (PR-AUC, ROC-AUC, Recall@1%FPR, Accuracy).
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
    colors = {"LightGBM": "#2f855a", "MLP": "#dd6b20", "CausalGAT": "#2b6cb0"}
    panels = [
        ("pr_auc", "Monitor Window PR-AUC (Primary)"),
        ("roc_auc", "Monitor Window ROC-AUC"),
        ("recall_at_1pct_fpr", "Monitor Window Recall @ 1% FPR"),
        ("acc_at_val_thr", "Monitor Window Accuracy (val threshold)"),
    ]
    for ax, (col, title) in zip(axes.flat, panels):
        for model_name in ["LightGBM", "MLP", "CausalGAT"]:
            sub = drift_df[drift_df["model"] == model_name]
            ax.plot(sub["window_id"], sub[col], label=model_name, color=colors[model_name], linewidth=1.8)
        ax.set_title(title)
        ax.set_ylabel(col)
        ax.grid(alpha=0.25)
    axes[1, 0].set_xlabel("Monitor Window ID (3,000 rows each, chronological)")
    axes[1, 1].set_xlabel("Monitor Window ID (3,000 rows each, chronological)")
    axes[0, 0].legend()
    plt.tight_layout()
    plt.savefig(reports_dir / "m6_drift_curve.png", dpi=150)
    plt.close(fig)

    drift_summary = (
        drift_df.groupby("model")[["pr_auc", "roc_auc", "recall_at_1pct_fpr", "acc_at_val_thr"]]
        .agg(["mean", "min", "max"])
    )
    print("\n=== Monitor 50-Window Drift Summary (3-seed ensembles) ===", flush=True)
    print(drift_summary.to_string(), flush=True)

    with (art_dir / "m6_summary.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "test_summary": summary_test_rows,
                "drift_means": {
                    m: {
                        col: float(drift_df.loc[drift_df["model"] == m, col].mean())
                        for col in ["pr_auc", "roc_auc", "recall_at_1pct_fpr", "bal_acc_at_val_thr", "acc_at_val_thr"]
                    }
                    for m in ["LightGBM", "MLP", "CausalGAT"]
                },
            },
            f,
            indent=2,
        )

    return {"test_summary": test_summary_df, "drift_df": drift_df}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FEDBANK M5 training or M6 final evaluation")
    parser.add_argument("--stage", choices=["m5", "m6"], default="m5")
    args = parser.parse_args()
    if args.stage == "m5":
        run_m5_pipeline()
    else:
        run_m6_final_eval()
