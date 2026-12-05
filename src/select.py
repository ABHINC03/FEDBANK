"""Train-only V-column blockwise correlation pruning, time-ordered LightGBM ranking, and time-consistency screening.

Why this module exists:
- Groups V columns by exact train missingness pattern and prunes pairs with
  |r| >= 0.95 inside each group, avoiding redundant features without exceeding
  16 GB RAM.
- Ranks features strictly inside `train` using expanding time-ordered folds and
  permutation importance scored by PR-AUC (never touching val, test, or monitor).
- Flags time-inconsistent features (single-feature AUC < 0.50 from first 60% to
  last 20% of train) as removal candidates for the M3 K-sweep gate.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score

from src.encode import apply_encoders, fit_encoders
from src.features import (
    compute_bank_id,
    compute_engineered_features,
    fit_clean_spec,
    apply_clean_spec,
)
from src.io import check_system_ram, load_config, resolve_path
from src.metrics import evaluate_binary_predictions
from src.transform import apply_numeric_transforms, fit_numeric_transforms


@dataclass
class VPruningResult:
    """Summary of train-only V-column missing-pattern grouping and correlation pruning."""

    kept_v_cols: list[str] = field(default_factory=list)
    dropped_v_cols: list[str] = field(default_factory=list)
    n_groups: int = 0
    group_sizes: list[int] = field(default_factory=list)


def prune_v_columns(
    train_df: pd.DataFrame,
    corr_threshold: float = 0.95,
    block_size: int = 50,
) -> VPruningResult:
    """Group V* columns by train missingness pattern and prune |r| >= corr_threshold within each group."""
    v_cols = [c for c in train_df.columns if c.startswith("V") and c[1:].isdigit()]
    if not v_cols:
        return VPruningResult()

    groups: dict[bytes, list[str]] = {}
    for col in v_cols:
        na_mask = train_df[col].isna().to_numpy(dtype=np.uint8)
        digest = hashlib.sha256(na_mask.tobytes()).digest()
        groups.setdefault(digest, []).append(col)

    kept_all: list[str] = []
    dropped_all: list[str] = []
    group_sizes: list[int] = []

    for _, cols in groups.items():
        group_sizes.append(len(cols))
        if len(cols) == 1:
            kept_all.append(cols[0])
            continue

        # All columns in the group share the exact same non-null train rows.
        valid_mask = train_df[cols[0]].notna().to_numpy()
        sub = train_df.loc[valid_mask, cols].to_numpy(dtype=np.float64)
        if len(sub) < 2:
            kept_all.append(cols[0])
            dropped_all.extend(cols[1:])
            continue

        means = np.mean(sub, axis=0)
        stds = np.std(sub, axis=0)
        non_const = stds > 1e-12
        active_indices = [i for i, ok in enumerate(non_const) if ok]
        for i, ok in enumerate(non_const):
            if not ok:
                dropped_all.append(cols[i])

        if not active_indices:
            continue

        sub_norm = (sub[:, active_indices] - means[active_indices]) / stds[active_indices]
        active_cols = [cols[i] for i in active_indices]
        n_rows = sub_norm.shape[0]
        m = len(active_cols)

        # Greedy deterministic pruning processed in blocks of columns to cap memory.
        keep_flags = np.ones(m, dtype=bool)
        for start in range(0, m, block_size):
            end = min(start + block_size, m)
            block_corr = (sub_norm[:, start:end].T @ sub_norm[:, start:m]) / n_rows
            for local_i in range(end - start):
                gi = start + local_i
                if not keep_flags[gi]:
                    continue
                for gj in range(gi + 1, m):
                    if not keep_flags[gj]:
                        continue
                    if abs(float(block_corr[local_i, gj - start])) >= corr_threshold:
                        keep_flags[gj] = False

        for idx, col in enumerate(active_cols):
            if keep_flags[idx]:
                kept_all.append(col)
            else:
                dropped_all.append(col)

    return VPruningResult(
        kept_v_cols=kept_all,
        dropped_v_cols=dropped_all,
        n_groups=len(groups),
        group_sizes=group_sizes,
    )


def _assemble_lgbm_array(
    X_num: np.ndarray,
    num_names: list[str],
    X_cat: np.ndarray,
    cat_names: list[str],
) -> tuple[np.ndarray, list[str], list[int]]:
    """Build contiguous float32 matrix and categorical column indices for fast LightGBM calls."""
    X_all = np.hstack([X_num.astype(np.float32, copy=False), X_cat.astype(np.float32, copy=False)])
    all_names = list(num_names) + list(cat_names)
    cat_indices = list(range(len(num_names), len(all_names)))
    return np.ascontiguousarray(X_all), all_names, cat_indices


def rank_features_time_ordered(
    X_num_train: np.ndarray,
    num_names: list[str],
    X_cat_train: np.ndarray,
    cat_names: list[str],
    y_train: np.ndarray,
    seed: int = 42,
    n_repeats: int = 3,
) -> pd.DataFrame:
    """Rank all features using 3 expanding time-ordered folds inside train only.

    Permutation importance is evaluated on each fold's future holdout using PR-AUC.
    """
    n = len(y_train)
    assert len(X_num_train) == n and len(X_cat_train) == n

    X_all, all_cols, cat_indices = _assemble_lgbm_array(X_num_train, num_names, X_cat_train, cat_names)
    cat_set = set(cat_names)

    # Expanding chronological folds strictly within train (never touches val/test/monitor).
    fold_bounds = [
        (0, int(0.50 * n), int(0.50 * n), int(0.66 * n)),
        (0, int(0.66 * n), int(0.66 * n), int(0.83 * n)),
        (0, int(0.83 * n), int(0.83 * n), n),
    ]

    rng = np.random.default_rng(seed)
    importance_sum = np.zeros(len(all_cols), dtype=np.float64)
    fold_base_prauc: list[float] = []

    for fold_idx, (tr_s, tr_e, va_s, va_e) in enumerate(fold_bounds):
        X_tr = X_all[tr_s:tr_e]
        y_tr = y_train[tr_s:tr_e]
        X_va = X_all[va_s:va_e].copy()
        y_va = y_train[va_s:va_e]

        model = lgb.LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed + fold_idx,
            n_jobs=8,
            verbose=-1,
        )
        model.fit(X_tr, y_tr, categorical_feature=cat_indices)
        booster = model.booster_

        base_pred = booster.predict(X_va, num_threads=8)
        base_score = float(average_precision_score(y_va, base_pred))
        fold_base_prauc.append(base_score)

        # Features never used in any tree split have exact 0 permutation drop.
        split_counts = booster.feature_importance(importance_type="split")
        active_cols = np.flatnonzero(split_counts > 0)
        print(
            f"  [rank fold {fold_idx + 1}/3] base_prauc={base_score:.4f}, active_features={len(active_cols)}/{len(all_cols)}",
            flush=True,
        )

        # Evaluate PR-AUC drop when permuting each active column on the later time fold.
        for j in active_cols:
            orig_col = X_va[:, j].copy()
            drops = []
            for _ in range(n_repeats):
                perm_idx = rng.permutation(len(X_va))
                X_va[:, j] = orig_col[perm_idx]
                perm_pred = booster.predict(X_va, num_threads=8)
                drops.append(base_score - float(average_precision_score(y_va, perm_pred)))
            X_va[:, j] = orig_col
            importance_sum[j] += float(np.mean(drops))

    mean_imp = importance_sum / len(fold_bounds)
    out = pd.DataFrame(
        {
            "feature": all_cols,
            "kind": ["categorical" if c in cat_set else "numeric" for c in all_cols],
            "perm_prauc_drop": mean_imp,
            "mean_fold_prauc": float(np.mean(fold_base_prauc)),
        }
    ).sort_values(["perm_prauc_drop", "feature"], ascending=[False, True]).reset_index(drop=True)
    return out


def time_consistency_screen(
    X_num_train: np.ndarray,
    num_names: list[str],
    X_cat_train: np.ndarray,
    cat_names: list[str],
    y_train: np.ndarray,
    seed: int = 42,
) -> pd.DataFrame:
    """Fit single-feature shallow trees on first 60% of train and score ROC-AUC on last 20%.

    Features with ROC-AUC < 0.50 are flagged as candidates for removal.
    """
    n = len(y_train)
    cut_fit = int(0.60 * n)
    cut_eval = int(0.80 * n)

    X_all, all_cols, _ = _assemble_lgbm_array(X_num_train, num_names, X_cat_train, cat_names)
    cat_set = set(cat_names)
    y_fit = y_train[:cut_fit]
    y_eval = y_train[cut_eval:]

    rows: list[dict[str, Any]] = []
    for j, col in enumerate(all_cols):
        X_f_fit = X_all[:cut_fit, j : j + 1]
        X_f_eval = X_all[cut_eval:, j : j + 1]
        model = lgb.LGBMClassifier(
            n_estimators=40,
            max_depth=3,
            num_leaves=7,
            learning_rate=0.05,
            random_state=seed,
            n_jobs=4,
            verbose=-1,
        )
        cats = [0] if col in cat_set else "auto"
        model.fit(X_f_fit, y_fit, categorical_feature=cats)
        preds = model.booster_.predict(X_f_eval, num_threads=4)
        auc = float(roc_auc_score(y_eval, preds))
        rows.append(
            {
                "feature": col,
                "single_feat_auc_last20": auc,
                "flag_auc_below_050": bool(auc < 0.50),
            }
        )
    return pd.DataFrame(rows)


def run_m2_pipeline(save_outputs: bool = True) -> dict[str, Any]:
    """Run M2 feature engineering, train-only cleaning/encoding/transforms, V-pruning, and train ranking."""
    cfg = load_config()
    seed = int(cfg["seed"])
    check_system_ram(float(cfg["runtime"]["low_ram_threshold_gb"]))

    interim_path = resolve_path(cfg["paths"]["interim_dir"]) / "merged_split.parquet"
    df = pd.read_parquet(interim_path)

    # 1. Causal engineered features + entity uid + bank_id.
    print("Step 1/5: Computing causal engineered features...", flush=True)
    df_eng, uid_series = compute_engineered_features(df)
    bank_id_series = compute_bank_id(df_eng)

    train_mask = (df_eng["split"] == "train").to_numpy()
    clean_spec = fit_clean_spec(df_eng.loc[train_mask])
    df_clean = apply_clean_spec(df_eng, clean_spec)

    # 2. Train-only categorical encoding.
    print("Step 2/5: Fitting & applying train-only categorical encoders...", flush=True)
    enc_artifacts = fit_encoders(df_clean.loc[train_mask])
    df_enc, X_cat, cat_names = apply_encoders(df_clean, enc_artifacts)

    # 3. Train-only blockwise V-column pruning.
    print("Step 3/5: Blockwise V-column correlation pruning...", flush=True)
    v_res = prune_v_columns(
        df_enc.loc[train_mask],
        corr_threshold=float(cfg["features"]["corr_threshold"]),
        block_size=int(cfg["runtime"]["v_block_size"]),
    )
    if v_res.dropped_v_cols:
        df_pruned = df_enc.drop(columns=v_res.dropped_v_cols)
    else:
        df_pruned = df_enc

    # 4. Train-only numeric transforms (missing pattern flags, median fill, log1p, standard scale, +/-5 clip).
    print("Step 4/5: Fitting & applying train-only numeric transforms...", flush=True)
    num_artifacts = fit_numeric_transforms(
        df_pruned.loc[train_mask],
        skew_threshold=float(cfg["features"]["skew_threshold"]),
        z_clip=float(cfg["features"]["z_clip"]),
        seed=seed,
    )
    X_num, num_names = apply_numeric_transforms(df_pruned, num_artifacts)

    y = df_pruned["isFraud"].to_numpy(dtype=np.int8)

    # 5. Train-only LightGBM time-ordered ranking + 60%/20% time-consistency screen.
    print("Step 5/5: Running train-only time-ordered ranking & consistency screen...", flush=True)
    ranking_df = rank_features_time_ordered(
        X_num[train_mask],
        num_names,
        X_cat[train_mask],
        cat_names,
        y[train_mask],
        seed=seed,
        n_repeats=2,
    )
    consistency_df = time_consistency_screen(
        X_num[train_mask],
        num_names,
        X_cat[train_mask],
        cat_names,
        y[train_mask],
        seed=seed,
    )
    full_rank_df = ranking_df.merge(consistency_df, on="feature", how="left")

    print(
        f"M2 summary: clean dropped={len(clean_spec['dropped_constant_cols'])} const + "
        f"{len(clean_spec['dropped_duplicate_cols'])} dup | "
        f"V-prune: {len(v_res.kept_v_cols)} kept, {len(v_res.dropped_v_cols)} dropped across {v_res.n_groups} groups | "
        f"X_num={X_num.shape}, X_cat={X_cat.shape} (vocab_sizes={len(enc_artifacts.vocab_sizes)})",
        flush=True,
    )
    print(f"Train-only time-consistency flags (AUC < 0.50): {int(full_rank_df['flag_auc_below_050'].sum())} / {len(full_rank_df)}", flush=True)
    print("\nTop 15 ranked features (train-only time-ordered LightGBM PR-AUC drop):", flush=True)
    print(full_rank_df.head(15).to_string(index=False), flush=True)

    if save_outputs:
        reports_dir = resolve_path(cfg["paths"]["reports_dir"])
        reports_dir.mkdir(parents=True, exist_ok=True)
        rank_path = reports_dir / "feature_ranking.csv"
        full_rank_df.to_csv(rank_path, index=False)

        interim_dir = resolve_path(cfg["paths"]["interim_dir"])
        np.savez(
            interim_dir / "m2_transformed.npz",
            X_num=X_num,
            X_cat=X_cat,
            y=y,
            num_names=np.array(num_names, dtype=object),
            cat_names=np.array(cat_names, dtype=object),
        )
        meta_df = pd.DataFrame(
            {
                "TransactionID": df_pruned["TransactionID"].to_numpy(dtype=np.int64),
                "TransactionDT": df_pruned["TransactionDT"].to_numpy(dtype=np.int64),
                "split": df_pruned["split"].astype(str),
                "window_id": df_pruned["window_id"].to_numpy(dtype=np.int32),
                "uid": uid_series.astype(str),
                "bank_id": bank_id_series.to_numpy(dtype=np.int8),
            }
        )
        meta_df.to_parquet(interim_dir / "m2_meta.parquet", index=False)

        artifacts_dir = resolve_path(cfg["paths"]["artifacts_dir"])
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        with (artifacts_dir / "m2_vocab_preview.json").open("w", encoding="utf-8") as f:
            json.dump(enc_artifacts.to_dict(), f, indent=2)
        with (artifacts_dir / "m2_transforms_preview.json").open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "clean_spec": clean_spec,
                    "v_pruning": {
                        "kept_v_cols": v_res.kept_v_cols,
                        "dropped_v_cols": v_res.dropped_v_cols,
                        "n_groups": v_res.n_groups,
                    },
                    "numeric_transforms": num_artifacts.to_json_dict(),
                },
                f,
                indent=2,
            )
        print(f"Saved M2 outputs to {rank_path} and {interim_dir}")

    return {
        "X_num": X_num,
        "X_cat": X_cat,
        "y": y,
        "num_names": num_names,
        "cat_names": cat_names,
        "clean_spec": clean_spec,
        "enc_artifacts": enc_artifacts,
        "v_res": v_res,
        "num_artifacts": num_artifacts,
        "ranking_df": full_rank_df,
    }


class SmallMLPJudge(nn.Module):
    """Lightweight tabular MLP with categorical embeddings and LayerNorm for dataset proof."""

    def __init__(
        self,
        num_features: int,
        vocab_sizes: list[int],
        hidden_dims: tuple[int, int] = (256, 128),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList()
        emb_total_dim = 0
        for vs in vocab_sizes:
            dim = min(16, max(4, (vs + 1) // 2))
            self.embeddings.append(nn.Embedding(vs, dim))
            emb_total_dim += dim

        in_dim = num_features + emb_total_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dims[0]),
            nn.LayerNorm(hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.LayerNorm(hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[1], 1),
        )

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        parts = []
        if x_num.shape[1] > 0:
            parts.append(x_num)
        for j, emb in enumerate(self.embeddings):
            parts.append(emb(x_cat[:, j]))
        x = torch.cat(parts, dim=1)
        return self.net(x).squeeze(-1)


def train_eval_lgbm(
    X_num_tr: np.ndarray,
    X_cat_tr: np.ndarray,
    y_tr: np.ndarray,
    X_num_va: np.ndarray,
    X_cat_va: np.ndarray,
    y_va: np.ndarray,
    num_names: list[str],
    cat_names: list[str],
    seed: int = 42,
) -> dict[str, float]:
    """Train cheap LightGBM judge on train and evaluate on val."""
    X_tr, _, cat_idx = _assemble_lgbm_array(X_num_tr, num_names, X_cat_tr, cat_names)
    X_va, _, _ = _assemble_lgbm_array(X_num_va, num_names, X_cat_va, cat_names)
    model = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=8,
        verbose=-1,
    )
    model.fit(X_tr, y_tr, categorical_feature=cat_idx)
    probs = model.booster_.predict(X_va, num_threads=8)
    return evaluate_binary_predictions(y_va, probs)


def train_eval_mlp(
    X_num_tr: np.ndarray,
    X_cat_tr: np.ndarray,
    y_tr: np.ndarray,
    X_num_va: np.ndarray,
    X_cat_va: np.ndarray,
    y_va: np.ndarray,
    vocab_sizes: list[int],
    seed: int = 42,
    epochs: int = 20,
    batch_size: int = 2048,
    patience: int = 5,
) -> dict[str, float]:
    """Train cheap PyTorch MLP judge with embeddings on GPU/CPU and evaluate best val PR-AUC."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SmallMLPJudge(num_features=X_num_tr.shape[1], vocab_sizes=vocab_sizes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    x_num_tr_t = torch.from_numpy(np.ascontiguousarray(X_num_tr, dtype=np.float32)).to(device)
    x_cat_tr_t = torch.from_numpy(np.ascontiguousarray(X_cat_tr, dtype=np.int64)).to(device)
    y_tr_t = torch.from_numpy(np.ascontiguousarray(y_tr, dtype=np.float32)).to(device)

    x_num_va_t = torch.from_numpy(np.ascontiguousarray(X_num_va, dtype=np.float32)).to(device)
    x_cat_va_t = torch.from_numpy(np.ascontiguousarray(X_cat_va, dtype=np.int64)).to(device)

    best_pr_auc = -1.0
    best_metrics: dict[str, float] = {}
    no_improve = 0
    n_tr = len(y_tr)
    gen = torch.Generator(device=device).manual_seed(seed)

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, generator=gen, device=device)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = model(x_num_tr_t[idx], x_cat_tr_t[idx])
            loss = criterion(logits, y_tr_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            va_probs_list = []
            for start in range(0, len(y_va), 8192):
                logits = model(x_num_va_t[start : start + 8192], x_cat_va_t[start : start + 8192])
                va_probs_list.append(torch.sigmoid(logits).cpu().numpy())
            va_probs = np.concatenate(va_probs_list)

        metrics = evaluate_binary_predictions(y_va, va_probs)
        if metrics["pr_auc"] > best_pr_auc + 1e-5:
            best_pr_auc = metrics["pr_auc"]
            best_metrics = metrics
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    return best_metrics


def run_judge_3seeds(
    name: str,
    X_num_tr: np.ndarray,
    X_cat_tr: np.ndarray,
    y_tr: np.ndarray,
    X_num_va: np.ndarray,
    X_cat_va: np.ndarray,
    y_va: np.ndarray,
    num_names: list[str],
    cat_names: list[str],
    vocab_sizes: list[int],
    seeds: tuple[int, ...] = (42, 43, 44),
) -> dict[str, Any]:
    """Run LightGBM and SmallMLP across 3 seeds and return mean +/- std validation metrics."""
    lgb_runs = [
        train_eval_lgbm(X_num_tr, X_cat_tr, y_tr, X_num_va, X_cat_va, y_va, num_names, cat_names, seed=s)
        for s in seeds
    ]
    mlp_runs = [
        train_eval_mlp(X_num_tr, X_cat_tr, y_tr, X_num_va, X_cat_va, y_va, vocab_sizes, seed=s)
        for s in seeds
    ]

    def _agg(runs: list[dict[str, float]], key: str) -> tuple[float, float]:
        vals = [r[key] for r in runs]
        return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

    lgb_pr_m, lgb_pr_s = _agg(lgb_runs, "pr_auc")
    lgb_roc_m, lgb_roc_s = _agg(lgb_runs, "roc_auc")
    lgb_rec_m, lgb_rec_s = _agg(lgb_runs, "recall_at_1pct_fpr")

    mlp_pr_m, mlp_pr_s = _agg(mlp_runs, "pr_auc")
    mlp_roc_m, mlp_roc_s = _agg(mlp_runs, "roc_auc")
    mlp_rec_m, mlp_rec_s = _agg(mlp_runs, "recall_at_1pct_fpr")

    row = {
        "id": name,
        "n_num": int(X_num_tr.shape[1]),
        "n_cat": int(X_cat_tr.shape[1]),
        "n_total": int(X_num_tr.shape[1] + X_cat_tr.shape[1]),
        "lgb_pr_auc_mean": lgb_pr_m,
        "lgb_pr_auc_std": lgb_pr_s,
        "lgb_roc_auc_mean": lgb_roc_m,
        "lgb_roc_auc_std": lgb_roc_s,
        "lgb_rec1fpr_mean": lgb_rec_m,
        "lgb_rec1fpr_std": lgb_rec_s,
        "mlp_pr_auc_mean": mlp_pr_m,
        "mlp_pr_auc_std": mlp_pr_s,
        "mlp_roc_auc_mean": mlp_roc_m,
        "mlp_roc_auc_std": mlp_roc_s,
        "mlp_rec1fpr_mean": mlp_rec_m,
        "mlp_rec1fpr_std": mlp_rec_s,
    }
    print(
        f"[{name}] feats={row['n_total']} ({row['n_num']}num+{row['n_cat']}cat) | "
        f"LGB PR-AUC={lgb_pr_m:.4f}+/-{lgb_pr_s:.4f} ROC={lgb_roc_m:.4f} Rec@1%={lgb_rec_m:.4f} | "
        f"MLP PR-AUC={mlp_pr_m:.4f}+/-{mlp_pr_s:.4f} ROC={mlp_roc_m:.4f} Rec@1%={mlp_rec_m:.4f}",
        flush=True,
    )
    return row


def export_v1_dataset(
    X_num: np.ndarray,
    X_cat: np.ndarray,
    y: np.ndarray,
    num_names: list[str],
    cat_names: list[str],
    meta_df: pd.DataFrame,
    clean_unscaled_df: pd.DataFrame,
    transforms_dict: dict[str, Any],
    vocab_dict: dict[str, Any],
    recipe_summary: dict[str, Any],
) -> dict[str, str]:
    """Freeze and export dataset v1 tensors, metadata, unscaled table, and hashed artifacts."""
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    art_dir = resolve_path(cfg["paths"]["artifacts_dir"])
    proc_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    X_num_f32 = np.ascontiguousarray(X_num, dtype=np.float32)
    X_cat_i32 = np.ascontiguousarray(X_cat, dtype=np.int32)
    y_i8 = np.ascontiguousarray(y, dtype=np.int8)

    np.save(proc_dir / "X_num.npy", X_num_f32)
    np.save(proc_dir / "X_cat.npy", X_cat_i32)
    np.save(proc_dir / "y.npy", y_i8)
    meta_df.to_parquet(proc_dir / "meta.parquet", index=False)
    clean_unscaled_df.to_parquet(proc_dir / "clean_unscaled.parquet", index=False)

    cfg_path = resolve_path("config.yaml")
    config_hash = hashlib.sha256(cfg_path.read_bytes()).hexdigest()

    data_hasher = hashlib.sha256()
    data_hasher.update(X_num_f32.tobytes())
    data_hasher.update(X_cat_i32.tobytes())
    data_hasher.update(y_i8.tobytes())
    data_hash = data_hasher.hexdigest()

    meta_hashes = {
        "version": "v1",
        "config_sha256": config_hash,
        "data_sha256": data_hash,
    }

    with (art_dir / "transforms.json").open("w", encoding="utf-8") as f:
        json.dump({**meta_hashes, **transforms_dict}, f, indent=2)
    with (art_dir / "vocab.json").open("w", encoding="utf-8") as f:
        json.dump({**meta_hashes, **vocab_dict}, f, indent=2)
    with (art_dir / "features.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                **meta_hashes,
                "num_features": num_names,
                "cat_features": cat_names,
                "n_rows": int(len(y_i8)),
                "n_num": int(X_num_f32.shape[1]),
                "n_cat": int(X_cat_i32.shape[1]),
                "recipe": recipe_summary,
            },
            f,
            indent=2,
        )

    return {"config_sha256": config_hash, "data_sha256": data_hash}


if __name__ == "__main__":
    run_m2_pipeline(save_outputs=True)
