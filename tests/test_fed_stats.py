"""Phase 2 P0 federated preprocessing tests (v1-fed vs pooled v1).

Why this test module exists:
- Verifies that additive federated summaries (counts, vocabularies, frequencies,
  missingness-pattern union, parallel moments for skewness/log1p, mean, and std)
  match pooled `v1` values within 1e-6 when using the same imputation medians.
- Verifies approximate weighted-median imputation against pooled median within a
  stated tolerance, and confirms single-bank exactness.
- Proves label independence (shuffling `isFraud` leaves every federated statistic
  identical) and verifies per-bank transformed matrices match `v1` columns/order
  using global combined parameters rather than bank-local scaling.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.encode import apply_encoders, fit_encoders
from src.fed_stats import (
    apply_federated_transforms_per_bank,
    combine_moment_summaries,
    compute_moment_summary,
    fit_federated_preprocessing,
    pop_std_from_moments,
    sample_skew_from_moments,
    weighted_median,
)
from src.transform import apply_numeric_transforms, fit_numeric_transforms


def _make_synthetic_federated_df(seed: int = 42, n: int = 600) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    bank_ids = rng.integers(0, 5, size=n, dtype=np.int8)
    # Mix skewed non-negative, signed, sparse-with-NaN, and exact duplicate missingness columns.
    na_a = rng.random(n) < 0.20
    na_b = rng.random(n) < 0.30
    amt = rng.lognormal(mean=4.0, sigma=1.4, size=n).astype(np.float32)
    amt[na_a] = np.nan
    v1 = rng.exponential(scale=3.0, size=n).astype(np.float32)
    v1[na_b] = np.nan
    v2 = (rng.exponential(scale=1.5, size=n) + 1.0).astype(np.float32)
    v2[na_b] = np.nan  # identical missingness pattern to v1
    signed = rng.normal(loc=-2.0, scale=5.0, size=n).astype(np.float32)
    dense_clean = rng.normal(loc=10.0, scale=2.5, size=n).astype(np.float32)

    df = pd.DataFrame(
        {
            "TransactionID": np.arange(1, n + 1, dtype=np.int64),
            "TransactionDT": np.arange(1, n + 1, dtype=np.int64) * 60,
            "isFraud": rng.integers(0, 2, size=n, dtype=np.int8),
            "split": pd.Series(["train"] * n, dtype="string"),
            "window_id": np.full(n, -1, dtype=np.int32),
            "bank_id": bank_ids,
            "TransactionAmt": amt,
            "V1": v1,
            "V2": v2,
            "signed_col": signed,
            "dense_clean": dense_clean,
            "amt_is_round": rng.integers(0, 2, size=n).astype(np.float32),
            "card1": rng.choice([100.0, 200.0, 300.0, 400.0, np.nan], size=n, p=[0.3, 0.25, 0.2, 0.15, 0.1]).astype(np.float32),
            "P_emaildomain": pd.Series(rng.choice(["gmail.com", "yahoo.com", "outlook.com", None], size=n), dtype="string"),
            "M4": pd.Series(rng.choice(["M0", "M1", "M2", None], size=n), dtype="string"),
            "ProductCD": pd.Series(rng.choice(["W", "C", "H", "R"], size=n), dtype="string"),
        }
    )
    return df, bank_ids


def test_parallel_moments_exact_vs_pooled() -> None:
    """Pebay parallel moment combination must match pooled mean, std, and pandas skew within 1e-10."""
    rng = np.random.default_rng(123)
    full = np.concatenate([rng.lognormal(3.0, 1.8, 2500), np.array([1e6, 0.0, 5e5])])
    chunks = np.array_split(full, 5)
    combined = combine_moment_summaries([compute_moment_summary(c) for c in chunks])

    assert combined.n == len(full)
    assert abs(combined.mean - float(np.mean(full))) < 1e-8
    assert abs(pop_std_from_moments(combined) - float(np.std(full))) < 1e-8
    assert abs(sample_skew_from_moments(combined) - float(pd.Series(full).skew())) < 1e-10
    assert combined.min_val == float(np.min(full))


def test_federated_stats_exact_vs_pooled_and_approx_median() -> None:
    """Combined mean/std/counts/vocabs/missing patterns match pooled v1 within 1e-6; median within tolerance."""
    df, bank_ids = _make_synthetic_federated_df(seed=42, n=600)
    bank_dfs = [df.loc[bank_ids == b] for b in range(5)]

    # Pooled reference (exact same sequence as v1).
    p_enc = fit_encoders(df)
    df_p_enc, X_cat_p, cat_names_p = apply_encoders(df, p_enc)
    p_num = fit_numeric_transforms(df_p_enc, skew_threshold=2.0, z_clip=5.0)
    X_num_p, num_names_p = apply_numeric_transforms(df_p_enc, p_num)

    # Federated with pooled medians: checks exactness of all additive/moment components (< 1e-6).
    f_enc_exact, f_num_exact, f_rep_exact = fit_federated_preprocessing(
        bank_dfs, skew_threshold=2.0, z_clip=5.0, override_medians=p_num.medians
    )
    assert f_enc_exact.vocab_sizes == p_enc.vocab_sizes
    assert f_enc_exact.vocabs == p_enc.vocabs
    for col, p_map in p_enc.freq_maps.items():
        assert set(f_enc_exact.freq_maps[col].keys()) == set(p_map.keys())
        for k, v in p_map.items():
            assert abs(f_enc_exact.freq_maps[col][k] - v) < 1e-6

    assert f_num_exact.missing_patterns == p_num.missing_patterns
    assert f_num_exact.log1p_cols == p_num.log1p_cols
    assert f_num_exact.continuous_cols == p_num.continuous_cols
    for col in p_num.continuous_cols:
        assert abs(f_num_exact.means[col] - p_num.means[col]) < 1e-6
        assert abs(f_num_exact.stds[col] - p_num.stds[col]) < 1e-6

    # Check exact equality of per-bank transformed matrices vs pooled when medians match.
    X_num_fe, X_cat_fe = apply_federated_transforms_per_bank(
        df, bank_ids, f_enc_exact, f_num_exact, num_names_p, cat_names_p
    )
    assert np.array_equal(X_cat_fe, X_cat_p)
    assert np.allclose(X_num_fe, X_num_p, atol=1e-6, rtol=0.0)

    # Federated with approximate weighted median of local medians.
    f_enc_approx, f_num_approx, _ = fit_federated_preprocessing(bank_dfs, skew_threshold=2.0, z_clip=5.0)
    assert f_enc_approx.vocabs == p_enc.vocabs
    assert f_num_approx.missing_patterns == p_num.missing_patterns
    for col in p_num.continuous_cols:
        p_med = p_num.medians[col]
        f_med = f_num_approx.medians[col]
        p_std_raw = float(np.nanstd(df_p_enc[col].to_numpy(dtype=np.float64)))
        # Stated tolerance for weighted median of 5 bank medians: <= 0.25 * raw std.
        assert abs(f_med - p_med) <= 0.25 * max(p_std_raw, 1.0), (
            f"Median tolerance exceeded on {col}: fed={f_med}, pooled={p_med}, raw_std={p_std_raw}"
        )

    # Single-bank edge case: weighted median equals exact pooled median.
    assert weighted_median([(3.5, 100)]) == 3.5
    _, f_num_1bank, _ = fit_federated_preprocessing([df], skew_threshold=2.0, z_clip=5.0)
    for col in p_num.continuous_cols:
        assert abs(f_num_1bank.medians[col] - p_num.medians[col]) < 1e-6


def test_federated_stats_label_independence() -> None:
    """Shuffling isFraud must leave every federated statistic and output bit-for-bit identical."""
    df_a, bank_ids = _make_synthetic_federated_df(seed=42, n=600)
    df_b = df_a.copy()
    rng = np.random.default_rng(999)
    df_b["isFraud"] = rng.permutation(df_b["isFraud"].to_numpy())

    enc_a, num_a, rep_a = fit_federated_preprocessing([df_a.loc[bank_ids == b] for b in range(5)])
    enc_b, num_b, rep_b = fit_federated_preprocessing([df_b.loc[bank_ids == b] for b in range(5)])

    assert enc_a.to_dict() == enc_b.to_dict()
    assert num_a.to_json_dict() == num_b.to_json_dict()
    assert rep_a["fed_medians"] == rep_b["fed_medians"]
    assert rep_a["total_high_card_counts"] == rep_b["total_high_card_counts"]
    assert rep_a["total_low_card_counts"] == rep_b["total_low_card_counts"]
    for col in rep_a["skews"]:
        assert np.isclose(rep_a["skews"][col], rep_b["skews"][col], atol=0.0, rtol=0.0, equal_nan=True)


def test_each_bank_transformed_with_combined_params_and_v1_order() -> None:
    """Each bank uses combined global params (not local scaling) and keeps exact column list/order."""
    df, bank_ids = _make_synthetic_federated_df(seed=7, n=500)
    # Give bank 0 an extreme shift so bank-local scaling would differ wildly from global scaling.
    df.loc[bank_ids == 0, "dense_clean"] = df.loc[bank_ids == 0, "dense_clean"] + 100.0
    bank_dfs = [df.loc[bank_ids == b] for b in range(5)]

    enc, num, _ = fit_federated_preprocessing(bank_dfs)
    num_order = ["dense_clean", "TransactionAmt", "amt_is_round", "card1_freq"]
    cat_order = ["M4", "ProductCD"]

    X_num_all, X_cat_all = apply_federated_transforms_per_bank(df, bank_ids, enc, num, num_order, cat_order)
    assert X_num_all.shape == (len(df), len(num_order))
    assert X_cat_all.shape == (len(df), len(cat_order))

    # Transforming bank 0 alone with combined global artifacts must match its slice, NOT have mean 0 locally.
    idx0 = np.flatnonzero(bank_ids == 0)
    X_num_0, X_cat_0 = apply_federated_transforms_per_bank(
        df.iloc[idx0], np.zeros(len(idx0), dtype=np.int8), enc, num, num_order, cat_order
    )
    assert np.array_equal(X_num_0, X_num_all[idx0])
    assert np.array_equal(X_cat_0, X_cat_all[idx0])
    # Shifted bank 0 must NOT be re-centered to 0 (proves global combined scaling was applied).
    assert abs(float(np.mean(X_num_0[:, 0]))) > 1.0


def test_real_v1_fed_artifacts_and_exactness() -> None:
    """Verify exported v1-fed artifacts and p0_summary.json exactness against frozen v1."""
    v1_dir = Path("data/processed")
    fed_dir = v1_dir / "v1_fed"
    art_fed = Path("artifacts/v1_fed")
    rep_path = Path("reports/fed/p0_summary.json")
    needed = [
        v1_dir / "X_num.npy",
        v1_dir / "X_cat.npy",
        v1_dir / "y.npy",
        fed_dir / "X_num.npy",
        fed_dir / "X_cat.npy",
        fed_dir / "y.npy",
        art_fed / "features.json",
        art_fed / "transforms.json",
        art_fed / "vocab.json",
        Path("artifacts/features.json"),
        rep_path,
    ]
    if not all(p.exists() for p in needed):
        pytest.skip("v1-fed artifacts not yet exported (run python -m src.fed_stats)")

    feat_v1 = json.loads(Path("artifacts/features.json").read_text(encoding="utf-8"))
    feat_fed = json.loads((art_fed / "features.json").read_text(encoding="utf-8"))
    summary = json.loads(rep_path.read_text(encoding="utf-8"))

    assert feat_fed["version"] == "v1-fed"
    assert feat_fed["num_features"] == feat_v1["num_features"]
    assert feat_fed["cat_features"] == feat_v1["cat_features"]
    assert feat_fed["v1_data_sha256"] == feat_v1["data_sha256"]

    X_num_fed = np.load(fed_dir / "X_num.npy")
    X_cat_fed = np.load(fed_dir / "X_cat.npy")
    X_num_v1 = np.load(v1_dir / "X_num.npy")
    X_cat_v1 = np.load(v1_dir / "X_cat.npy")

    assert X_num_fed.shape == X_num_v1.shape == (590540, 88)
    assert X_cat_fed.shape == X_cat_v1.shape == (590540, 12)
    assert np.isfinite(X_num_fed).all()
    assert np.array_equal(X_cat_fed, X_cat_v1)

    pds = summary["param_diff_summary"]
    assert pds["exact_freq_map_max_abs_diff"] < 1e-6
    assert pds["vocab_mismatches"] == 0
    assert pds["missing_patterns_exact_match"] is True
    assert pds["exact_with_pooled_medians"]["max_mean_abs_diff"] < 1e-6
    assert pds["exact_with_pooled_medians"]["max_std_abs_diff"] < 1e-6
    assert pds["exact_with_pooled_medians"]["log1p_symmetric_diff"] == []
