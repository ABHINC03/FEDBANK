"""Section 6 integrity and information preservation tests.

Why this test module exists:
- Enforces zero NaN/inf, zero collapsed/constant columns, exact split-meta alignment,
  valid embedding index bounds, and exact retention of train cardinalities (notably M4).
- Guards against regressions to the old pipeline's 1%/99% winsorize collapse bug.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.encode import apply_encoders, fit_encoders
from src.features import META_AND_TARGET_COLS, compute_bank_id
from src.transform import apply_numeric_transforms, fit_numeric_transforms


def test_m4_cardinality_and_no_winsor_collapse_synthetic() -> None:
    """M4 must keep M0/M1/M2 (+ reserved 0,1) and sparse columns must never collapse under quantile clip."""
    n = 1000
    rng = np.random.default_rng(42)
    # 99.5% zeros and 0.5% non-zeros -> 1/99% clip would collapse, 0.1/99.9% guard must skip collapse.
    sparse_vals = np.zeros(n, dtype=np.float32)
    sparse_vals[:5] = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    m4_vals = np.array(["M0", "M1", "M2", None] * (n // 4), dtype=object)

    df = pd.DataFrame(
        {
            "TransactionID": np.arange(n, dtype=np.int64),
            "TransactionDT": np.arange(n, dtype=np.int64),
            "isFraud": np.zeros(n, dtype=np.int8),
            "M4": pd.Series(m4_vals, dtype="string"),
            "sparse_col": sparse_vals,
        }
    )

    enc = fit_encoders(df)
    assert enc.vocab_sizes["M4"] == 5  # 0=missing, 1=unseen, 2..4 = M0, M1, M2
    assert set(enc.vocabs["M4"].keys()) == {"M0", "M1", "M2"}

    df_enc, X_cat, cat_names = apply_encoders(df, enc)
    assert cat_names == ["M4"]
    assert int((X_cat[:, 0] == 0).sum()) == n // 4
    assert int((X_cat[:, 0] == 1).sum()) == 0
    assert set(np.unique(X_cat[:, 0]).tolist()) == {0, 2, 3, 4}

    num_art = fit_numeric_transforms(df_enc, quantile_clip=(0.01, 0.99))
    assert "sparse_col" not in num_art.quantile_bounds  # collapse prevented
    X_num, num_names = apply_numeric_transforms(df_enc, num_art)
    assert num_names == ["sparse_col"]
    assert float(np.std(X_num[:, 0])) > 0.0


def test_bank_id_is_deterministic_hashlib() -> None:
    """bank_id must be deterministic across calls and restricted to {0..4}."""
    df = pd.DataFrame(
        {
            "TransactionID": np.array([10, 20, 30, 40], dtype=np.int64),
            "card1": np.array([13926.0, 2755.0, np.nan, 13926.0], dtype=np.float32),
        }
    )
    b1 = compute_bank_id(df, num_banks=5)
    b2 = compute_bank_id(df, num_banks=5)
    assert b1.equals(b2)
    assert b1.iloc[0] == b1.iloc[3]  # same card1 -> same bank
    assert set(b1.unique().tolist()).issubset({0, 1, 2, 3, 4})


def test_real_m2_outputs_integrity_and_information() -> None:
    """Run all Section 6 integrity & information checks on the full M2 real-dataset outputs."""
    npz_path = Path("data/interim/m2_transformed.npz")
    meta_path = Path("data/interim/m2_meta.parquet")
    vocab_path = Path("artifacts/m2_vocab_preview.json")
    raw_split_path = Path("data/interim/merged_split.parquet")

    if not (npz_path.exists() and meta_path.exists() and vocab_path.exists() and raw_split_path.exists()):
        pytest.skip("Real M2 interim artifacts not yet generated")

    data = np.load(npz_path, allow_pickle=True)
    X_num = data["X_num"]
    X_cat = data["X_cat"]
    y = data["y"]
    num_names = list(data["num_names"])
    cat_names = list(data["cat_names"])

    meta = pd.read_parquet(meta_path)
    with vocab_path.open("r", encoding="utf-8") as f:
        vocab_info = json.load(f)

    # Integrity: row counts & meta alignment
    assert len(meta) == 590540
    assert X_num.shape == (590540, len(num_names))
    assert X_cat.shape == (590540, len(cat_names))
    assert y.shape == (590540,)
    assert X_num.dtype == np.float32
    assert X_cat.dtype == np.int32
    assert meta["TransactionID"].is_unique
    assert meta["TransactionDT"].is_monotonic_increasing

    # Integrity: no NaN or +/-inf anywhere
    assert np.isfinite(X_num).all(), "Found NaN or inf in X_num"
    assert not np.isnan(X_cat).any(), "Found NaN in X_cat"

    # Integrity: forbidden metadata/target/uid columns never appear in features
    assert not (set(num_names) & META_AND_TARGET_COLS)
    assert not (set(cat_names) & META_AND_TARGET_COLS)
    assert len(num_names) == len(set(num_names))
    assert len(cat_names) == len(set(cat_names))

    # Integrity & Information: no constant or collapsed numeric column on train
    tr_mask = (meta["split"] == "train").to_numpy()
    stds = np.std(X_num[tr_mask], axis=0)
    collapsed = [num_names[j] for j, s in enumerate(stds) if s <= 1e-7]
    assert not collapsed, f"Collapsed/constant numeric columns on train: {collapsed}"

    # Integrity: embedding indices within [0, vocab_size - 1]
    vocab_sizes = vocab_info["vocab_sizes"]
    for j, col in enumerate(cat_names):
        col_vals = X_cat[:, j]
        assert int(col_vals.min()) >= 0, f"{col} has negative index"
        assert int(col_vals.max()) < vocab_sizes[col], f"{col} exceeds vocab_size {vocab_sizes[col]}"

    # Information: each categorical keeps its exact train cardinality + 2 reserved tokens (0=missing, 1=unseen)
    raw_train = pd.read_parquet(raw_split_path, columns=["split"] + cat_names)
    raw_train = raw_train[raw_train["split"] == "train"]
    for col in cat_names:
        expected_vocab_size = int(raw_train[col].dropna().nunique()) + 2
        assert vocab_sizes[col] == expected_vocab_size, (
            f"{col}: expected vocab_size {expected_vocab_size}, got {vocab_sizes[col]}"
        )

    # Specifically verify M4 was not dropped/collapsed (M0/M1/M2 + 2 reserved = 5)
    assert "M4" in cat_names
    assert vocab_sizes["M4"] == 5
    m4_idx = cat_names.index("M4")
    # Every train M0/M1/M2 row must map to {2, 3, 4}, never 1 (unseen)
    assert int((X_cat[tr_mask, m4_idx] == 1).sum()) == 0
    assert set(np.unique(X_cat[tr_mask, m4_idx]).tolist()) == {0, 2, 3, 4}


def test_frozen_v1_export_integrity() -> None:
    """Verify frozen Section 8 v1 files under data/processed/ and artifacts/."""
    proc_dir = Path("data/processed")
    art_dir = Path("artifacts")
    required_proc = ["X_num.npy", "X_cat.npy", "y.npy", "meta.parquet", "clean_unscaled.parquet"]
    required_art = ["transforms.json", "vocab.json", "features.json"]

    for fname in required_proc:
        if not (proc_dir / fname).exists():
            pytest.skip(f"{proc_dir / fname} not yet exported")
    for fname in required_art:
        if not (art_dir / fname).exists():
            pytest.skip(f"{art_dir / fname} not yet exported")

    X_num = np.load(proc_dir / "X_num.npy")
    X_cat = np.load(proc_dir / "X_cat.npy")
    y = np.load(proc_dir / "y.npy")
    meta = pd.read_parquet(proc_dir / "meta.parquet")
    clean_unscaled = pd.read_parquet(proc_dir / "clean_unscaled.parquet")

    feat_info = json.loads((art_dir / "features.json").read_text(encoding="utf-8"))
    vocab_info = json.loads((art_dir / "vocab.json").read_text(encoding="utf-8"))
    trans_info = json.loads((art_dir / "transforms.json").read_text(encoding="utf-8"))

    assert feat_info["version"] == "v1"
    assert feat_info["data_sha256"] == vocab_info["data_sha256"] == trans_info["data_sha256"]
    assert feat_info["config_sha256"] == vocab_info["config_sha256"] == trans_info["config_sha256"]

    assert X_num.dtype == np.float32
    assert X_cat.dtype == np.int32
    assert y.dtype == np.int8
    assert X_num.shape == (590540, feat_info["n_num"])
    assert X_cat.shape == (590540, feat_info["n_cat"])
    assert y.shape == (590540,)
    assert np.isfinite(X_num).all()
    assert list(meta.columns) == ["TransactionID", "TransactionDT", "split", "window_id", "uid", "bank_id"]
    assert len(meta) == 590540
    assert len(clean_unscaled) == 590540
    assert set(meta["bank_id"].unique().tolist()) == {0, 1, 2, 3, 4}
    assert meta["TransactionID"].equals(clean_unscaled["TransactionID"])
    assert meta["TransactionDT"].is_monotonic_increasing

    tr_mask = (meta["split"] == "train").to_numpy()
    assert (np.std(X_num[tr_mask], axis=0) > 1e-7).all()
    for j, col in enumerate(feat_info["cat_features"]):
        vs = vocab_info["vocab_sizes"][col]
        assert int(X_cat[:, j].min()) >= 0
        assert int(X_cat[:, j].max()) < vs


def test_z_clip_not_applied_when_scaling_disabled() -> None:
    """When apply_scaling=False, default z_clip=5.0 must NOT clip raw unscaled values."""
    df = pd.DataFrame(
        {
            "TransactionID": np.array([1, 2, 3, 4], dtype=np.int64),
            "TransactionDT": np.array([10, 20, 30, 40], dtype=np.int64),
            "isFraud": np.array([0, 0, 1, 0], dtype=np.int8),
            "TransactionAmt": np.array([2.0, 100.0, 1000.0, -50.0], dtype=np.float32),
        }
    )
    art = fit_numeric_transforms(
        df,
        add_missing_indicators=False,
        apply_skew_log1p=False,
        apply_scaling=False,
    )
    assert art.z_clip is None
    X_num, _ = apply_numeric_transforms(df, art)
    assert np.allclose(X_num[:, 0], np.array([2.0, 100.0, 1000.0, -50.0], dtype=np.float32))


