"""Numeric transforms fitted strictly on the train split.

Why this module exists:
- Deduplicates missing-value flags by exact train missingness pattern so V-column
  blocks share one indicator instead of flooding the model with redundant flags.
- Replaces the old pipeline's broken 1%/99% winsorize + IQR RobustScaler with
  train-median fill, skewness-gated log1p (for non-negative columns with skew > 2),
  train mean/std standardization, and +/-5 clipping (leaving binary flags unscaled).
- Never collapses sparse columns: any optional quantile clip that would yield
  zero variance or equal bounds is automatically skipped.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer

from src.features import ENGINEERED_BINARY_FLAGS, META_AND_TARGET_COLS


@dataclass
class NumericTransformArtifacts:
    """Train-fitted parameters for missing patterns, imputation, log1p, and scaling."""

    continuous_cols: list[str] = field(default_factory=list)
    binary_flag_cols: list[str] = field(default_factory=list)
    missing_patterns: dict[str, list[str]] = field(default_factory=dict)
    medians: dict[str, float] = field(default_factory=dict)
    quantile_bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    log1p_cols: list[str] = field(default_factory=list)
    means: dict[str, float] = field(default_factory=dict)
    stds: dict[str, float] = field(default_factory=dict)
    dropped_collapsed_cols: list[str] = field(default_factory=list)
    scaler_type: str = "standard"
    z_clip: float | None = 5.0
    apply_scaling: bool = True
    impute_method: str = "median"
    knn_ref_cols: list[str] = field(default_factory=list)
    knn_imputer: Any = field(default=None, repr=False)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "continuous_cols": self.continuous_cols,
            "binary_flag_cols": self.binary_flag_cols,
            "missing_patterns": self.missing_patterns,
            "medians": self.medians,
            "quantile_bounds": {k: [float(v[0]), float(v[1])] for k, v in self.quantile_bounds.items()},
            "log1p_cols": self.log1p_cols,
            "means": self.means,
            "stds": self.stds,
            "dropped_collapsed_cols": self.dropped_collapsed_cols,
            "scaler_type": self.scaler_type,
            "z_clip": self.z_clip,
            "impute_method": self.impute_method,
        }


def fit_numeric_transforms(
    train_df: pd.DataFrame,
    skew_threshold: float = 2.0,
    z_clip: float | None = 5.0,
    quantile_clip: tuple[float, float] | None = None,
    scaler_type: str = "standard",
    impute_method: str = "median",
    seed: int = 42,
    knn_ref_rows: int = 5000,
    add_missing_indicators: bool = True,
    apply_skew_log1p: bool = True,
    apply_scaling: bool = True,
) -> NumericTransformArtifacts:
    """Fit all numeric preprocessing parameters on train_df only."""
    binary_flags = [c for c in ENGINEERED_BINARY_FLAGS if c in train_df.columns]
    binary_set = set(binary_flags)

    continuous_cols = [
        c for c in train_df.columns
        if c not in META_AND_TARGET_COLS
        and c not in binary_set
        and pd.api.types.is_numeric_dtype(train_df[c])
    ]

    # 1. Group columns by identical missingness pattern on train.
    missing_patterns: dict[str, list[str]] = {}
    if add_missing_indicators:
        pattern_groups: dict[bytes, list[str]] = {}
        for col in continuous_cols:
            na_mask = train_df[col].isna().to_numpy(dtype=np.uint8)
            if not na_mask.any():
                continue
            digest = hashlib.sha256(na_mask.tobytes()).digest()
            pattern_groups.setdefault(digest, []).append(col)
        for idx, (_, cols) in enumerate(pattern_groups.items()):
            missing_patterns[f"miss_pat_{idx:03d}"] = cols

    # 2. Imputation stats (median always computed as fallback / baseline).
    medians: dict[str, float] = {}
    filled_train: dict[str, np.ndarray] = {}
    for col in continuous_cols:
        arr = train_df[col].to_numpy(dtype=np.float64)
        med = float(np.nanmedian(arr)) if not np.isnan(arr).all() else 0.0
        medians[col] = med
        filled = arr.copy()
        na_idx = np.isnan(filled)
        if na_idx.any():
            filled[na_idx] = med
        filled_train[col] = filled

    knn_imputer = None
    if impute_method == "knn" and continuous_cols:
        rng = np.random.default_rng(seed)
        n_tr = len(train_df)
        sample_idx = np.sort(rng.choice(n_tr, size=min(knn_ref_rows, n_tr), replace=False))
        ref_mat = train_df.iloc[sample_idx][continuous_cols].to_numpy(dtype=np.float32)
        knn_imputer = KNNImputer(n_neighbors=5)
        knn_imputer.fit(ref_mat)
        # Keep training distribution consistent with KNN-filled values when fitting scaler.
        for j, col in enumerate(continuous_cols):
            col_arr = train_df[col].to_numpy(dtype=np.float64)
            if np.isnan(col_arr).any():
                # Transform in chunks to bound memory on 16 GB Windows systems.
                raw_mat = train_df[continuous_cols].to_numpy(dtype=np.float32)
                imputed_chunks = []
                for start in range(0, len(raw_mat), 50000):
                    imputed_chunks.append(knn_imputer.transform(raw_mat[start : start + 50000]))
                full_imputed = np.vstack(imputed_chunks)
                for k, c_name in enumerate(continuous_cols):
                    filled_train[c_name] = full_imputed[:, k].astype(np.float64)
                break

    # 3. Optional quantile clipping (skipped wherever bounds coincide or variance collapses).
    quantile_bounds: dict[str, tuple[float, float]] = {}
    if quantile_clip is not None:
        q_lo, q_hi = quantile_clip
        for col in continuous_cols:
            arr = filled_train[col]
            lo = float(np.quantile(arr, q_lo))
            hi = float(np.quantile(arr, q_hi))
            if hi > lo:
                clipped = np.clip(arr, lo, hi)
                if float(np.std(clipped)) > 1e-8:
                    quantile_bounds[col] = (lo, hi)
                    filled_train[col] = clipped

    # 4. Log1p on non-negative skewed columns (train skew > skew_threshold).
    log1p_cols: list[str] = []
    if apply_skew_log1p:
        for col in continuous_cols:
            arr = filled_train[col]
            if float(np.min(arr)) >= 0.0:
                skew_val = float(pd.Series(arr).skew())
                if np.isfinite(skew_val) and skew_val > skew_threshold:
                    log1p_cols.append(col)
                    filled_train[col] = np.log1p(arr)

    # 5. Scale (StandardScaler by default; RobustScaler available for X2 ablation).
    means: dict[str, float] = {}
    stds: dict[str, float] = {}
    kept_continuous: list[str] = []
    dropped_collapsed: list[str] = []

    for col in continuous_cols:
        arr = filled_train[col]
        if not apply_scaling:
            means[col] = 0.0
            stds[col] = 1.0
            kept_continuous.append(col)
            continue

        if scaler_type == "robust":
            center = float(np.median(arr))
            q75, q25 = np.percentile(arr, [75.0, 25.0])
            scale = float(q75 - q25)
            if scale < 1e-8:
                scale = float(np.std(arr))
        else:
            center = float(np.mean(arr))
            scale = float(np.std(arr))

        if not np.isfinite(scale) or scale < 1e-8:
            dropped_collapsed.append(col)
            continue

        means[col] = center
        stds[col] = scale
        kept_continuous.append(col)

    effective_z_clip = z_clip if apply_scaling else None
    return NumericTransformArtifacts(
        continuous_cols=kept_continuous,
        binary_flag_cols=binary_flags,
        missing_patterns=missing_patterns,
        medians=medians,
        quantile_bounds=quantile_bounds,
        log1p_cols=log1p_cols,
        means=means,
        stds=stds,
        dropped_collapsed_cols=dropped_collapsed,
        scaler_type=scaler_type,
        z_clip=effective_z_clip,
        apply_scaling=apply_scaling,
        impute_method=impute_method,
        knn_ref_cols=list(continuous_cols),
        knn_imputer=knn_imputer,
    )


def apply_numeric_transforms(
    df: pd.DataFrame,
    artifacts: NumericTransformArtifacts,
) -> tuple[np.ndarray, list[str]]:
    """Apply train-fitted numeric transforms; returns (X_num_float32, feature_names)."""
    n = len(df)
    cont_cols = artifacts.continuous_cols
    flag_cols = artifacts.binary_flag_cols
    miss_cols = list(artifacts.missing_patterns.keys())
    feature_names = cont_cols + flag_cols + miss_cols
    out = np.empty((n, len(feature_names)), dtype=np.float32)

    # 1. Compute missing-pattern indicators before imputation.
    offset_miss = len(cont_cols) + len(flag_cols)
    for k, pat_name in enumerate(miss_cols):
        rep_cols = [c for c in artifacts.missing_patterns[pat_name] if c in df.columns]
        if rep_cols:
            # Using the first representative column (or any across the pattern) preserves exact group flags.
            ind = df[rep_cols].isna().any(axis=1).to_numpy(dtype=np.float32)
        else:
            ind = np.zeros(n, dtype=np.float32)
        out[:, offset_miss + k] = ind

    # 2. Impute continuous columns.
    knn_matrix = None
    if artifacts.impute_method == "knn" and artifacts.knn_imputer is not None:
        raw_mat = df[artifacts.knn_ref_cols].to_numpy(dtype=np.float32)
        chunks = []
        for start in range(0, n, 50000):
            chunks.append(artifacts.knn_imputer.transform(raw_mat[start : start + 50000]))
        knn_matrix = np.vstack(chunks)
        knn_col_pos = {c: idx for idx, c in enumerate(artifacts.knn_ref_cols)}

    log1p_set = set(artifacts.log1p_cols)
    for j, col in enumerate(cont_cols):
        if knn_matrix is not None:
            arr = knn_matrix[:, knn_col_pos[col]].astype(np.float64)
        else:
            arr = df[col].to_numpy(dtype=np.float64).copy()
            na_mask = np.isnan(arr)
            if na_mask.any():
                arr[na_mask] = artifacts.medians[col]

        if col in artifacts.quantile_bounds:
            lo, hi = artifacts.quantile_bounds[col]
            arr = np.clip(arr, lo, hi)

        if col in log1p_set:
            arr = np.log1p(np.maximum(arr, 0.0))

        center = artifacts.means[col]
        scale = artifacts.stds[col]
        arr = (arr - center) / scale
        if artifacts.apply_scaling and artifacts.z_clip is not None:
            arr = np.clip(arr, -artifacts.z_clip, artifacts.z_clip)
        out[:, j] = arr.astype(np.float32)

    # 3. Copy binary flags untouched (no scaling or clipping).
    offset_flag = len(cont_cols)
    for j, col in enumerate(flag_cols):
        arr = df[col].to_numpy(dtype=np.float32)
        out[:, offset_flag + j] = np.nan_to_num(arr, nan=0.0)

    return out, feature_names
