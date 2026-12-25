"""Federated preprocessing statistics (v1-fed) aggregated across banks without pooling raw rows.

Why this module exists:
- Phase 1's `v1` preprocessing fitted medians, skewness/log1p flags, means, stds,
  missing patterns, and categorical vocabularies on pooled train data, which no
  individual bank possesses in a federated setting.
- Implements a multi-round federated summary protocol across `bank_id` partitions
  (train rows only, never touching labels or val/test/monitor splits):
  * Exact via additive totals: categorical value counts / frequencies, missingness
    pattern unions (per-bank SHA-256 digests), first-three-moment skewness (for
    log1p gating via Chan/Pebay parallel combination), and post-log1p mean/std.
  * Approximate: imputation medians via weighted median of local bank medians.
- Always saves outputs separately as `v1-fed` so frozen `v1` and `graph_v1` remain
  untouched. Feature selection/cleaning list is reused from `v1` (explicitly
  documented as a pooled-selection simulation simplification).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.encode import (
    HIGH_CARD_COLS,
    LOW_CARD_COLS,
    EncoderArtifacts,
    _series_to_canonical_keys,
    apply_encoders,
)
from src.features import (
    ENGINEERED_BINARY_FLAGS,
    META_AND_TARGET_COLS,
    apply_clean_spec,
    compute_engineered_features,
)
from src.io import load_config, resolve_path
from src.metrics import evaluate_binary_predictions
from src.transform import NumericTransformArtifacts, apply_numeric_transforms


@dataclass
class MomentSummary:
    """Count, mean, centered M2/M3 moments, and minimum for parallel exact aggregation."""

    n: int
    mean: float
    m2: float
    m3: float
    min_val: float


def compute_moment_summary(arr: np.ndarray) -> MomentSummary:
    """Compute float64 count, mean, M2, M3, and min for a 1D non-null numeric array."""
    x = np.asarray(arr, dtype=np.float64)
    n = int(x.size)
    if n == 0:
        return MomentSummary(n=0, mean=0.0, m2=0.0, m3=0.0, min_val=math.inf)
    mean = float(np.mean(x))
    diff = x - mean
    diff2 = diff * diff
    m2 = float(np.sum(diff2))
    m3 = float(np.sum(diff2 * diff))
    return MomentSummary(n=n, mean=mean, m2=m2, m3=m3, min_val=float(np.min(x)))


def combine_moment_summaries(summaries: list[MomentSummary]) -> MomentSummary:
    """Combine partition moment summaries exactly using Pebay's parallel formula."""
    acc = MomentSummary(n=0, mean=0.0, m2=0.0, m3=0.0, min_val=math.inf)
    for b in summaries:
        if b.n == 0:
            continue
        if acc.n == 0:
            acc = MomentSummary(n=b.n, mean=b.mean, m2=b.m2, m3=b.m3, min_val=b.min_val)
            continue
        n_a = float(acc.n)
        n_b = float(b.n)
        n_ab = n_a + n_b
        delta = b.mean - acc.mean
        delta2 = delta * delta
        delta3 = delta2 * delta

        mean_ab = acc.mean + delta * (n_b / n_ab)
        m2_ab = acc.m2 + b.m2 + delta2 * (n_a * n_b / n_ab)
        m3_ab = (
            acc.m3
            + b.m3
            + delta3 * (n_a * n_b * (n_a - n_b) / (n_ab * n_ab))
            + 3.0 * delta * (n_a * b.m2 - n_b * acc.m2) / n_ab
        )
        acc = MomentSummary(
            n=acc.n + b.n,
            mean=float(mean_ab),
            m2=float(m2_ab),
            m3=float(m3_ab),
            min_val=min(acc.min_val, b.min_val),
        )
    return acc


def sample_skew_from_moments(ms: MomentSummary) -> float:
    """Compute unbiased adjusted Fisher-Pearson skewness matching pandas Series.skew()."""
    if ms.n < 3 or ms.m2 <= 0.0:
        return math.nan
    n = float(ms.n)
    m2_pop = ms.m2 / n
    m3_pop = ms.m3 / n
    if m2_pop <= 0.0:
        return math.nan
    g1 = m3_pop / (m2_pop ** 1.5)
    return float((math.sqrt(n * (n - 1.0)) / (n - 2.0)) * g1)


def pop_std_from_moments(ms: MomentSummary) -> float:
    """Compute population standard deviation (ddof=0) matching numpy.std default."""
    if ms.n == 0 or ms.m2 <= 0.0:
        return 0.0
    return float(math.sqrt(ms.m2 / float(ms.n)))


def weighted_median(local_medians_and_counts: list[tuple[float, int]]) -> float:
    """Compute approximate global median as the weighted median of bank-local medians."""
    valid = [(float(m), int(c)) for m, c in local_medians_and_counts if c > 0 and math.isfinite(m)]
    if not valid:
        return 0.0
    valid.sort(key=lambda pair: pair[0])
    total = sum(c for _, c in valid)
    cum = 0
    for med, cnt in valid:
        cum += cnt
        if cum * 2 >= total:
            return med
    return valid[-1][0]


@dataclass
class BankCatSummary:
    """Local categorical value counts from one bank's train partition."""

    high_card_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    low_card_counts: dict[str, dict[str, int]] = field(default_factory=dict)


@dataclass
class BankNumericRound1Summary:
    """Local non-null medians and per-column missingness-pattern digests."""

    local_medians: dict[str, tuple[float, int]] = field(default_factory=dict)
    missing_digests: dict[str, tuple[str, bool]] = field(default_factory=dict)


def compute_bank_cat_summary(
    bank_train_df: pd.DataFrame,
    high_card_cols: list[str],
    low_card_cols: list[str],
) -> BankCatSummary:
    """Compute local non-null value counts for categorical columns on one bank's train rows."""
    hc_counts: dict[str, dict[str, int]] = {}
    for col in high_card_cols:
        keys = _series_to_canonical_keys(bank_train_df[col]).dropna()
        vc = keys.value_counts()
        hc_counts[col] = {str(k): int(v) for k, v in vc.items()}

    lc_counts: dict[str, dict[str, int]] = {}
    for col in low_card_cols:
        keys = _series_to_canonical_keys(bank_train_df[col]).dropna()
        vc = keys.value_counts()
        lc_counts[col] = {str(k): int(v) for k, v in vc.items()}

    return BankCatSummary(high_card_counts=hc_counts, low_card_counts=lc_counts)


def combine_cat_summaries(
    summaries: list[BankCatSummary],
    high_card_cols: list[str],
    low_card_cols: list[str],
) -> tuple[EncoderArtifacts, dict[str, dict[str, int]], dict[str, dict[str, int]]]:
    """Sum bank categorical counts into exact global freq_maps and vocabularies."""
    total_hc: dict[str, dict[str, int]] = {}
    freq_maps: dict[str, dict[str, float]] = {}
    for col in high_card_cols:
        counts: dict[str, int] = {}
        for s in summaries:
            for k, v in s.high_card_counts.get(col, {}).items():
                counts[k] = counts.get(k, 0) + int(v)
        ordered = dict(sorted(counts.items(), key=lambda kv: kv[0]))
        total_hc[col] = ordered
        freq_maps[col] = {k: float(np.log1p(v)) for k, v in ordered.items()}

    total_lc: dict[str, dict[str, int]] = {}
    vocabs: dict[str, dict[str, int]] = {}
    vocab_sizes: dict[str, int] = {}
    for col in low_card_cols:
        counts = {}
        for s in summaries:
            for k, v in s.low_card_counts.get(col, {}).items():
                counts[k] = counts.get(k, 0) + int(v)
        ordered_tokens = [k for k, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
        total_lc[col] = {tok: counts[tok] for tok in ordered_tokens}
        # Reserve 0 = missing, 1 = unseen, 2.. = global train vocabulary union.
        vocabs[col] = {tok: idx + 2 for idx, tok in enumerate(ordered_tokens)}
        vocab_sizes[col] = len(ordered_tokens) + 2

    enc = EncoderArtifacts(
        high_card_cols=list(high_card_cols),
        low_card_cols=list(low_card_cols),
        freq_maps=freq_maps,
        vocabs=vocabs,
        vocab_sizes=vocab_sizes,
    )
    return enc, total_hc, total_lc


def compute_bank_numeric_round1(
    bank_enc_df: pd.DataFrame,
    continuous_cols: list[str],
) -> BankNumericRound1Summary:
    """Compute local medians (with valid counts) and missingness SHA-256 digests."""
    local_medians: dict[str, tuple[float, int]] = {}
    missing_digests: dict[str, tuple[str, bool]] = {}
    for col in continuous_cols:
        arr = bank_enc_df[col].to_numpy(dtype=np.float64)
        na_mask = np.isnan(arr)
        has_na = bool(na_mask.any())
        digest = hashlib.sha256(na_mask.astype(np.uint8).tobytes()).hexdigest()
        missing_digests[col] = (digest, has_na)

        valid = arr[~na_mask]
        if valid.size == 0:
            local_medians[col] = (math.nan, 0)
        else:
            local_medians[col] = (float(np.median(valid)), int(valid.size))

    return BankNumericRound1Summary(
        local_medians=local_medians,
        missing_digests=missing_digests,
    )


def combine_numeric_round1(
    bank_summaries: list[BankNumericRound1Summary],
    continuous_cols: list[str],
    add_missing_indicators: bool = True,
) -> tuple[dict[str, float], dict[str, list[str]]]:
    """Combine local medians (weighted median) and missingness patterns (exact union)."""
    medians: dict[str, float] = {}
    for col in continuous_cols:
        pairs = [s.local_medians[col] for s in bank_summaries]
        medians[col] = weighted_median(pairs)

    missing_patterns: dict[str, list[str]] = {}
    if add_missing_indicators:
        groups: dict[tuple[str, ...], list[str]] = {}
        for col in continuous_cols:
            any_na = any(s.missing_digests[col][1] for s in bank_summaries)
            if not any_na:
                continue
            key = tuple(s.missing_digests[col][0] for s in bank_summaries)
            groups.setdefault(key, []).append(col)
        for idx, (_, cols) in enumerate(groups.items()):
            missing_patterns[f"miss_pat_{idx:03d}"] = cols

    return medians, missing_patterns


def _fill_local_continuous(
    bank_enc_df: pd.DataFrame,
    continuous_cols: list[str],
    medians: dict[str, float],
    log1p_set: set[str] | None = None,
) -> dict[str, np.ndarray]:
    """Fill NaNs using global medians and optionally apply log1p to selected columns."""
    out: dict[str, np.ndarray] = {}
    for col in continuous_cols:
        arr = bank_enc_df[col].to_numpy(dtype=np.float64).copy()
        na_mask = np.isnan(arr)
        if na_mask.any():
            arr[na_mask] = medians[col]
        if log1p_set and col in log1p_set:
            arr = np.log1p(np.maximum(arr, 0.0))
        out[col] = arr
    return out


def compute_bank_moments(
    bank_enc_df: pd.DataFrame,
    continuous_cols: list[str],
    medians: dict[str, float],
    log1p_cols: list[str] | None = None,
) -> dict[str, MomentSummary]:
    """Compute per-column MomentSummary on one bank's globally imputed train rows."""
    filled = _fill_local_continuous(
        bank_enc_df,
        continuous_cols,
        medians=medians,
        log1p_set=set(log1p_cols) if log1p_cols else None,
    )
    return {col: compute_moment_summary(filled[col]) for col in continuous_cols}


def fit_federated_preprocessing(
    bank_train_dfs: list[pd.DataFrame],
    skew_threshold: float = 2.0,
    z_clip: float | None = 5.0,
    add_missing_indicators: bool = True,
    apply_skew_log1p: bool = True,
    apply_scaling: bool = True,
    override_medians: dict[str, float] | None = None,
) -> tuple[EncoderArtifacts, NumericTransformArtifacts, dict[str, Any]]:
    """Run multi-round federated preprocessing across bank train DataFrames (no pooling).

    Note: `bank_train_dfs` must already share the exact same pre-selection columns
    (matching pooled `clean_spec` and `v_pruning` when reproducing `v1-fed`).
    `isFraud` and non-train splits are never read.
    """
    assert len(bank_train_dfs) >= 1, "Need at least one bank partition"
    ref_cols = list(bank_train_dfs[0].columns)
    for b_idx, bdf in enumerate(bank_train_dfs):
        assert list(bdf.columns) == ref_cols, f"Bank {b_idx} column list/order mismatch"

    hc_cols = [c for c in HIGH_CARD_COLS if c in ref_cols]
    lc_cols = [c for c in LOW_CARD_COLS if c in ref_cols]

    # Round 1a: exact global categorical value counts / frequencies / vocabs.
    cat_summaries = [compute_bank_cat_summary(bdf, hc_cols, lc_cols) for bdf in bank_train_dfs]
    enc_art, total_hc_counts, total_lc_counts = combine_cat_summaries(cat_summaries, hc_cols, lc_cols)

    # Each bank applies global freq_maps locally (never bank-local frequencies).
    bank_enc_dfs = [apply_encoders(bdf, enc_art)[0] for bdf in bank_train_dfs]

    binary_flags = [c for c in ENGINEERED_BINARY_FLAGS if c in bank_enc_dfs[0].columns]
    binary_set = set(binary_flags)
    continuous_cols = [
        c
        for c in bank_enc_dfs[0].columns
        if c not in META_AND_TARGET_COLS
        and c not in binary_set
        and pd.api.types.is_numeric_dtype(bank_enc_dfs[0][c])
    ]

    # Round 1b: approximate medians (weighted median) + exact missing-pattern union.
    r1_summaries = [compute_bank_numeric_round1(bedf, continuous_cols) for bedf in bank_enc_dfs]
    fed_medians, missing_patterns = combine_numeric_round1(
        r1_summaries, continuous_cols, add_missing_indicators=add_missing_indicators
    )
    active_medians = override_medians if override_medians is not None else fed_medians

    # Round 2: exact combined skewness via first three moments -> log1p gating.
    r2_per_bank = [
        compute_bank_moments(bedf, continuous_cols, medians=active_medians, log1p_cols=None)
        for bedf in bank_enc_dfs
    ]
    skews: dict[str, float] = {}
    mins_raw: dict[str, float] = {}
    log1p_cols: list[str] = []
    for col in continuous_cols:
        combined = combine_moment_summaries([bm[col] for bm in r2_per_bank])
        skew_val = sample_skew_from_moments(combined)
        skews[col] = skew_val
        mins_raw[col] = combined.min_val
        if apply_skew_log1p and combined.min_val >= 0.0 and np.isfinite(skew_val) and skew_val > skew_threshold:
            log1p_cols.append(col)

    # Round 3: exact combined mean and population std (ddof=0) after log1p.
    r3_per_bank = [
        compute_bank_moments(bedf, continuous_cols, medians=active_medians, log1p_cols=log1p_cols)
        for bedf in bank_enc_dfs
    ]
    means: dict[str, float] = {}
    stds: dict[str, float] = {}
    kept_continuous: list[str] = []
    dropped_collapsed: list[str] = []
    for col in continuous_cols:
        if not apply_scaling:
            means[col] = 0.0
            stds[col] = 1.0
            kept_continuous.append(col)
            continue
        combined = combine_moment_summaries([bm[col] for bm in r3_per_bank])
        scale = pop_std_from_moments(combined)
        if not np.isfinite(scale) or scale < 1e-8:
            dropped_collapsed.append(col)
            continue
        means[col] = combined.mean
        stds[col] = scale
        kept_continuous.append(col)

    num_art = NumericTransformArtifacts(
        continuous_cols=kept_continuous,
        binary_flag_cols=binary_flags,
        missing_patterns=missing_patterns,
        medians=active_medians,
        quantile_bounds={},
        log1p_cols=log1p_cols,
        means=means,
        stds=stds,
        dropped_collapsed_cols=dropped_collapsed,
        scaler_type="standard",
        z_clip=z_clip if apply_scaling else None,
        apply_scaling=apply_scaling,
        impute_method="median",
        knn_ref_cols=list(continuous_cols),
        knn_imputer=None,
    )
    stats_report = {
        "n_banks": len(bank_train_dfs),
        "bank_train_rows": [int(len(bdf)) for bdf in bank_train_dfs],
        "skews": skews,
        "mins_raw": mins_raw,
        "total_high_card_counts": total_hc_counts,
        "total_low_card_counts": total_lc_counts,
        "fed_medians": fed_medians,
    }
    return enc_art, num_art, stats_report


def apply_federated_transforms_per_bank(
    df: pd.DataFrame,
    bank_ids: np.ndarray,
    enc_art: EncoderArtifacts,
    num_art: NumericTransformArtifacts,
    num_feature_order: list[str],
    cat_feature_order: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Transform each bank's rows locally using the combined global parameters.

    Returns `(X_num_float32, X_cat_int32)` aligned to `df` row order and sliced
    to the exact `num_feature_order` and `cat_feature_order` of `v1`.
    """
    n = len(df)
    X_num_out = np.empty((n, len(num_feature_order)), dtype=np.float32)
    X_cat_out = np.empty((n, len(cat_feature_order)), dtype=np.int32)

    for bid in sorted(np.unique(bank_ids).tolist()):
        idx = np.flatnonzero(bank_ids == bid)
        df_b = df.iloc[idx]
        df_enc_b, X_cat_b, cat_names_b = apply_encoders(df_b, enc_art)
        X_num_b, num_names_b = apply_numeric_transforms(df_enc_b, num_art)

        num_pos = {name: j for j, name in enumerate(num_names_b)}
        cat_pos = {name: j for j, name in enumerate(cat_names_b)}
        num_idx = [num_pos[name] for name in num_feature_order]
        cat_idx = [cat_pos[name] for name in cat_feature_order]

        X_num_out[idx] = X_num_b[:, num_idx]
        X_cat_out[idx] = X_cat_b[:, cat_idx]

    return X_num_out, X_cat_out


def _compare_fed_vs_pooled_params(
    fed_enc: EncoderArtifacts,
    fed_num: NumericTransformArtifacts,
    fed_report: dict[str, Any],
    pooled_vocab_json: dict[str, Any],
    pooled_trans_json: dict[str, Any],
    exact_med_num: NumericTransformArtifacts,
    exact_med_report: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Quantify exact parameter differences between v1-fed and pooled v1."""
    p_nt = pooled_trans_json["numeric_transforms"]
    cont_cols = p_nt["continuous_cols"]
    pooled_log1p = set(p_nt["log1p_cols"])
    fed_log1p = set(fed_num.log1p_cols)
    exact_med_log1p = set(exact_med_num.log1p_cols)

    # Categorical freq_maps & vocab exact diffs.
    max_freq_diff = 0.0
    vocab_mismatches = 0
    for col, p_map in pooled_vocab_json["freq_maps"].items():
        f_map = fed_enc.freq_maps.get(col, {})
        if set(p_map.keys()) != set(f_map.keys()):
            max_freq_diff = math.inf
        else:
            for k, v in p_map.items():
                max_freq_diff = max(max_freq_diff, abs(float(v) - float(f_map[k])))
    for col, p_voc in pooled_vocab_json["vocabs"].items():
        if p_voc != fed_enc.vocabs.get(col, {}):
            vocab_mismatches += 1

    # Missing pattern exact union check.
    pooled_pats = {tuple(sorted(v)) for v in p_nt["missing_patterns"].values()}
    fed_pats = {tuple(sorted(v)) for v in fed_num.missing_patterns.values()}
    miss_pat_exact = pooled_pats == fed_pats and p_nt["missing_patterns"] == fed_num.missing_patterns

    rows = []
    for col in cont_cols:
        p_med = float(p_nt["medians"][col])
        f_med = float(fed_num.medians[col])
        p_mean = float(p_nt["means"][col])
        f_mean = float(fed_num.means[col])
        p_std = float(p_nt["stds"][col])
        f_std = float(fed_num.stds[col])
        e_mean = float(exact_med_num.means[col])
        e_std = float(exact_med_num.stds[col])
        med_abs_diff = abs(f_med - p_med)
        med_rel_diff = med_abs_diff / max(abs(p_med), 1.0)
        rows.append(
            {
                "col": col,
                "pooled_median": p_med,
                "fed_median": f_med,
                "median_abs_diff": med_abs_diff,
                "median_rel_diff": med_rel_diff,
                "pooled_mean": p_mean,
                "fed_mean": f_mean,
                "mean_abs_diff": abs(f_mean - p_mean),
                "pooled_std": p_std,
                "fed_std": f_std,
                "std_abs_diff": abs(f_std - p_std),
                "exact_med_mean_abs_diff": abs(e_mean - p_mean),
                "exact_med_std_abs_diff": abs(e_std - p_std),
                "pooled_log1p": col in pooled_log1p,
                "fed_log1p": col in fed_log1p,
                "exact_med_log1p": col in exact_med_log1p,
                "log1p_match": (col in pooled_log1p) == (col in fed_log1p),
                "fed_skew": float(fed_report["skews"].get(col, math.nan)),
                "exact_med_skew": float(exact_med_report["skews"].get(col, math.nan)),
            }
        )

    diff_df = pd.DataFrame(rows)
    worst_med = diff_df.loc[diff_df["median_abs_diff"].idxmax()]
    worst_mean = diff_df.loc[diff_df["mean_abs_diff"].idxmax()]
    worst_std = diff_df.loc[diff_df["std_abs_diff"].idxmax()]

    summary = {
        "exact_freq_map_max_abs_diff": float(max_freq_diff),
        "vocab_mismatches": int(vocab_mismatches),
        "missing_patterns_exact_match": bool(miss_pat_exact),
        "missing_patterns_count": int(len(fed_num.missing_patterns)),
        "exact_with_pooled_medians": {
            "max_mean_abs_diff": float(diff_df["exact_med_mean_abs_diff"].max()),
            "max_std_abs_diff": float(diff_df["exact_med_std_abs_diff"].max()),
            "log1p_symmetric_diff": sorted(list(pooled_log1p ^ exact_med_log1p)),
        },
        "v1_fed_vs_v1_approx_medians": {
            "max_median_abs_diff": float(worst_med["median_abs_diff"]),
            "max_median_abs_diff_col": str(worst_med["col"]),
            "max_median_rel_diff": float(diff_df["median_rel_diff"].max()),
            "n_medians_changed": int((diff_df["median_abs_diff"] > 1e-12).sum()),
            "max_mean_abs_diff": float(worst_mean["mean_abs_diff"]),
            "max_mean_abs_diff_col": str(worst_mean["col"]),
            "max_std_abs_diff": float(worst_std["std_abs_diff"]),
            "max_std_abs_diff_col": str(worst_std["col"]),
            "log1p_only_in_pooled": sorted(list(pooled_log1p - fed_log1p)),
            "log1p_only_in_fed": sorted(list(fed_log1p - pooled_log1p)),
            "n_log1p_pooled": int(len(pooled_log1p)),
            "n_log1p_fed": int(len(fed_log1p)),
        },
    }
    return diff_df, summary


def _run_lgbm_val_3seeds(
    label: str,
    X_num: np.ndarray,
    X_cat: np.ndarray,
    y: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    seeds: tuple[int, ...] = (42, 43, 44),
) -> list[dict[str, Any]]:
    """Run M5-identical LightGBM (train -> val) across 3 seeds."""
    X_tr = np.ascontiguousarray(np.hstack([X_num[tr_idx], X_cat[tr_idx].astype(np.float32)]))
    X_va = np.ascontiguousarray(np.hstack([X_num[va_idx], X_cat[va_idx].astype(np.float32)]))
    y_tr = y[tr_idx]
    y_va = y[va_idx]
    n_num = int(X_num.shape[1])
    cat_idx = list(range(n_num, n_num + int(X_cat.shape[1])))

    runs: list[dict[str, Any]] = []
    for seed in seeds:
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
            y_tr,
            eval_set=[(X_va, y_va)],
            eval_metric="average_precision",
            categorical_feature=cat_idx,
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )
        probs = model.predict_proba(X_va, num_threads=8)[:, 1]
        metrics = evaluate_binary_predictions(y_va, probs)
        runs.append(
            {
                "dataset": label,
                "seed": seed,
                "best_iter": int(model.best_iteration_ or 1500),
                "pr_auc": float(metrics["pr_auc"]),
                "roc_auc": float(metrics["roc_auc"]),
                "recall_at_1pct_fpr": float(metrics["recall_at_1pct_fpr"]),
            }
        )
    return runs


def run_p0_federated_preprocessing(save_outputs: bool = True) -> dict[str, Any]:
    """Execute P0: build v1-fed from bank summaries, verify vs v1, and compare LightGBM on val."""
    cfg = load_config()
    interim_dir = resolve_path(cfg["paths"]["interim_dir"])
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    art_dir = resolve_path(cfg["paths"]["artifacts_dir"])
    fed_proc_dir = proc_dir / "v1_fed"
    fed_art_dir = art_dir / "v1_fed"
    fed_rep_dir = resolve_path(cfg["paths"]["reports_dir"]) / "fed"

    pooled_feat = json.loads((art_dir / "features.json").read_text(encoding="utf-8"))
    pooled_trans = json.loads((art_dir / "transforms.json").read_text(encoding="utf-8"))
    pooled_vocab = json.loads((art_dir / "vocab.json").read_text(encoding="utf-8"))

    meta = pd.read_parquet(proc_dir / "meta.parquet")
    df_raw = pd.read_parquet(interim_dir / "merged_split.parquet")
    assert meta["TransactionID"].equals(df_raw["TransactionID"]), "meta and merged_split misaligned"

    print("P0 step 1/4: Computing causal engineered features and applying v1 pooled feature list...", flush=True)
    df_eng, _ = compute_engineered_features(df_raw)
    df_clean = apply_clean_spec(df_eng, pooled_trans["clean_spec"])
    dropped_v = pooled_trans["v_pruning"]["dropped_v_cols"]
    if dropped_v:
        df_clean = df_clean.drop(columns=dropped_v)

    tr_mask = (meta["split"] == "train").to_numpy()
    bank_ids = meta["bank_id"].to_numpy(dtype=np.int8)
    unique_banks = sorted(np.unique(bank_ids).tolist())
    bank_train_dfs = [df_clean.loc[tr_mask & (bank_ids == bid)] for bid in unique_banks]

    print(f"P0 step 2/4: Running federated preprocessing across {len(unique_banks)} banks (train rows: {[len(b) for b in bank_train_dfs]})...", flush=True)
    fed_enc, fed_num, fed_report = fit_federated_preprocessing(
        bank_train_dfs,
        skew_threshold=float(cfg["features"]["skew_threshold"]),
        z_clip=float(cfg["features"]["z_clip"]),
    )
    # Control check: same federated moment protocol given pooled medians (verifies exactness of non-median stats).
    _, exact_med_num, exact_med_report = fit_federated_preprocessing(
        bank_train_dfs,
        skew_threshold=float(cfg["features"]["skew_threshold"]),
        z_clip=float(cfg["features"]["z_clip"]),
        override_medians={k: float(v) for k, v in pooled_trans["numeric_transforms"]["medians"].items()},
    )

    diff_df, diff_summary = _compare_fed_vs_pooled_params(
        fed_enc, fed_num, fed_report, pooled_vocab, pooled_trans, exact_med_num, exact_med_report
    )

    print("P0 step 3/4: Transforming each bank locally using combined global v1-fed parameters...", flush=True)
    num_order = list(pooled_feat["num_features"])
    cat_order = list(pooled_feat["cat_features"])
    X_num_fed, X_cat_fed = apply_federated_transforms_per_bank(
        df_clean, bank_ids, fed_enc, fed_num, num_order, cat_order
    )
    y_v1 = np.load(proc_dir / "y.npy")
    X_num_v1 = np.load(proc_dir / "X_num.npy")
    X_cat_v1 = np.load(proc_dir / "X_cat.npy")

    assert np.isfinite(X_num_fed).all(), "Found NaN/inf in X_num_fed"
    assert X_num_fed.shape == X_num_v1.shape
    assert X_cat_fed.shape == X_cat_v1.shape
    cat_exact_equal = bool(np.array_equal(X_cat_fed, X_cat_v1))
    num_max_abs_diff = float(np.max(np.abs(X_num_fed - X_num_v1)))
    num_mean_abs_diff = float(np.mean(np.abs(X_num_fed - X_num_v1)))

    data_hasher = hashlib.sha256()
    data_hasher.update(np.ascontiguousarray(X_num_fed, dtype=np.float32).tobytes())
    data_hasher.update(np.ascontiguousarray(X_cat_fed, dtype=np.int32).tobytes())
    data_hasher.update(np.ascontiguousarray(y_v1, dtype=np.int8).tobytes())
    fed_data_hash = data_hasher.hexdigest()
    config_hash = hashlib.sha256(resolve_path("config.yaml").read_bytes()).hexdigest()

    print("P0 step 4/4: Comparing LightGBM (train -> val, seeds 42/43/44) on v1 vs v1-fed...", flush=True)
    tr_idx = np.flatnonzero((meta["split"] == "train").to_numpy())
    va_idx = np.flatnonzero((meta["split"] == "val").to_numpy())
    runs_v1 = _run_lgbm_val_3seeds("v1", X_num_v1, X_cat_v1, y_v1, tr_idx, va_idx)
    runs_fed = _run_lgbm_val_3seeds("v1-fed", X_num_fed, X_cat_fed, y_v1, tr_idx, va_idx)
    lgbm_df = pd.DataFrame(runs_v1 + runs_fed)

    agg_summary = {}
    for ds_name in ["v1", "v1-fed"]:
        sub = lgbm_df[lgbm_df["dataset"] == ds_name]
        agg_summary[ds_name] = {
            "pr_auc_mean": float(sub["pr_auc"].mean()),
            "pr_auc_std": float(sub["pr_auc"].std(ddof=1)),
            "roc_auc_mean": float(sub["roc_auc"].mean()),
            "roc_auc_std": float(sub["roc_auc"].std(ddof=1)),
            "recall_at_1pct_fpr_mean": float(sub["recall_at_1pct_fpr"].mean()),
            "recall_at_1pct_fpr_std": float(sub["recall_at_1pct_fpr"].std(ddof=1)),
        }

    p0_summary = {
        "version": "v1-fed",
        "config_sha256": config_hash,
        "v1_data_sha256": pooled_feat["data_sha256"],
        "v1_fed_data_sha256": fed_data_hash,
        "n_banks": len(unique_banks),
        "bank_train_rows": fed_report["bank_train_rows"],
        "X_cat_exact_equal_to_v1": cat_exact_equal,
        "X_num_max_abs_diff": num_max_abs_diff,
        "X_num_mean_abs_diff": num_mean_abs_diff,
        "param_diff_summary": diff_summary,
        "lgbm_val_comparison": agg_summary,
        "simplifications": [
            "Feature selection (D5_K100 column list & order), constant/duplicate cleaning, and V-column correlation pruning were reused from pooled v1.",
            "Banks are simulated by deterministic hashlib hash of card1 (bank_id 0..4) on IEEE-CIS data.",
            "Imputation medians are approximated via weighted median of bank-local medians.",
        ],
    }

    if save_outputs:
        fed_proc_dir.mkdir(parents=True, exist_ok=True)
        fed_art_dir.mkdir(parents=True, exist_ok=True)
        fed_rep_dir.mkdir(parents=True, exist_ok=True)

        np.save(fed_proc_dir / "X_num.npy", np.ascontiguousarray(X_num_fed, dtype=np.float32))
        np.save(fed_proc_dir / "X_cat.npy", np.ascontiguousarray(X_cat_fed, dtype=np.int32))
        np.save(fed_proc_dir / "y.npy", np.ascontiguousarray(y_v1, dtype=np.int8))

        meta_hashes = {
            "version": "v1-fed",
            "config_sha256": config_hash,
            "data_sha256": fed_data_hash,
            "v1_data_sha256": pooled_feat["data_sha256"],
        }
        (fed_art_dir / "features.json").write_text(
            json.dumps(
                {
                    **meta_hashes,
                    "num_features": num_order,
                    "cat_features": cat_order,
                    "n_rows": int(len(y_v1)),
                    "n_num": int(len(num_order)),
                    "n_cat": int(len(cat_order)),
                    "simplifications": p0_summary["simplifications"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (fed_art_dir / "vocab.json").write_text(
            json.dumps({**meta_hashes, **fed_enc.to_dict()}, indent=2),
            encoding="utf-8",
        )
        (fed_art_dir / "transforms.json").write_text(
            json.dumps(
                {
                    **meta_hashes,
                    "clean_spec": pooled_trans["clean_spec"],
                    "v_pruning": pooled_trans["v_pruning"],
                    "numeric_transforms": fed_num.to_json_dict(),
                    "param_diff_summary": diff_summary,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        diff_df.to_csv(fed_rep_dir / "p0_fed_vs_pooled_diff.csv", index=False)
        lgbm_df.to_csv(fed_rep_dir / "p0_lgbm_comparison.csv", index=False)
        (fed_rep_dir / "p0_summary.json").write_text(
            json.dumps(p0_summary, indent=2),
            encoding="utf-8",
        )

    print("\n=== P0 Federated Preprocessing Summary (v1-fed) ===")
    print(json.dumps(p0_summary, indent=2))
    print("\nPer-seed LightGBM (train -> val):")
    print(lgbm_df.to_string(index=False))
    return p0_summary


if __name__ == "__main__":
    run_p0_federated_preprocessing(save_outputs=True)
