"""Section 6 leakage tests: train-only fitting and label independence.

Why this test module exists:
- Proves that val/test/monitor rows (even with extreme outliers or unseen categories)
  cannot change any learned cleaning, encoding, V-pruning, or numeric transform parameter.
- Proves that shuffling `isFraud` produces bit-for-bit identical features and encodings.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.encode import apply_encoders, fit_encoders
from src.features import (
    META_AND_TARGET_COLS,
    apply_clean_spec,
    compute_engineered_features,
    fit_clean_spec,
)
from src.select import prune_v_columns
from src.transform import apply_numeric_transforms, fit_numeric_transforms


def _make_synthetic_dataset(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_train, n_val, n_test, n_mon = 120, 40, 40, 40
    n = n_train + n_val + n_test + n_mon
    splits = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test + ["monitor"] * n_mon

    dts = np.cumsum(rng.integers(10, 500, size=n)) + 86400
    tx_ids = np.arange(1000, 1000 + n, dtype=np.int64)
    is_fraud = rng.integers(0, 2, size=n, dtype=np.int8)

    df = pd.DataFrame(
        {
            "TransactionID": tx_ids,
            "TransactionDT": dts.astype(np.int64),
            "isFraud": is_fraud,
            "TransactionAmt": rng.lognormal(mean=4.0, sigma=1.2, size=n).astype(np.float32),
            "ProductCD": pd.Series(rng.choice(["W", "C", "H"], size=n), dtype="string"),
            "card1": rng.choice([1001.0, 1002.0, 1003.0, np.nan], size=n, p=[0.4, 0.3, 0.2, 0.1]).astype(np.float32),
            "card2": rng.choice([200.0, 201.0, np.nan], size=n).astype(np.float32),
            "card3": np.full(n, 150.0, dtype=np.float32),
            "card4": pd.Series(rng.choice(["visa", "mastercard", None], size=n), dtype="string"),
            "card5": rng.choice([226.0, 166.0, np.nan], size=n).astype(np.float32),
            "card6": pd.Series(rng.choice(["debit", "credit"], size=n), dtype="string"),
            "addr1": rng.choice([315.0, 325.0, np.nan], size=n, p=[0.5, 0.4, 0.1]).astype(np.float32),
            "addr2": np.full(n, 87.0, dtype=np.float32),
            "P_emaildomain": pd.Series(rng.choice(["gmail.com", "yahoo.com", None], size=n), dtype="string"),
            "R_emaildomain": pd.Series(rng.choice(["gmail.com", None], size=n), dtype="string"),
            "D1": rng.choice([0.0, 1.0, 5.0, np.nan], size=n).astype(np.float32),
            "M4": pd.Series(rng.choice(["M0", "M1", "M2", None], size=n), dtype="string"),
            "DeviceType": pd.Series(rng.choice(["desktop", "mobile", None], size=n), dtype="string"),
            "DeviceInfo": pd.Series(rng.choice(["Windows", "iOS Device", None], size=n), dtype="string"),
            "id_13": rng.choice([52.0, 49.0, np.nan], size=n).astype(np.float32),
            "id_01": rng.choice([-5.0, 0.0, -10.0, np.nan], size=n).astype(np.float32),
            "V1": np.where(np.arange(n) % 3 == 0, np.nan, rng.normal(0.0, 1.0, size=n)).astype(np.float32),
            "V2": np.nan,  # filled below as near-duplicate of V1
            "V3": rng.normal(5.0, 2.0, size=n).astype(np.float32),
            "V107": np.ones(n, dtype=np.float32),  # constant on train
            "split": pd.Series(splits, dtype="string"),
            "window_id": np.full(n, -1, dtype=np.int32),
        }
    )
    df["V2"] = (df["V1"] * 2.0 + 0.01).astype(np.float32)
    return df


def _fit_pipeline_params(df: pd.DataFrame) -> dict:
    df_eng, _ = compute_engineered_features(df)
    tr_mask = (df_eng["split"] == "train").to_numpy()

    clean_spec = fit_clean_spec(df_eng.loc[tr_mask])
    df_clean = apply_clean_spec(df_eng, clean_spec)

    enc = fit_encoders(df_clean.loc[tr_mask])
    df_enc, X_cat, cat_names = apply_encoders(df_clean, enc)

    v_res = prune_v_columns(df_enc.loc[tr_mask], corr_threshold=0.95, block_size=2)
    df_pruned = df_enc.drop(columns=v_res.dropped_v_cols) if v_res.dropped_v_cols else df_enc

    num_art = fit_numeric_transforms(df_pruned.loc[tr_mask])
    X_num, num_names = apply_numeric_transforms(df_pruned, num_art)

    return {
        "clean_spec": clean_spec,
        "enc": enc.to_dict(),
        "v_kept": v_res.kept_v_cols,
        "v_dropped": v_res.dropped_v_cols,
        "num_art": num_art.to_json_dict(),
        "X_num": X_num,
        "X_cat": X_cat,
        "num_names": num_names,
        "cat_names": cat_names,
    }


def test_train_only_fit_ignores_val_test_monitor() -> None:
    """Refitting with val/test/monitor removed or corrupted must yield identical parameters."""
    df_full = _make_synthetic_dataset(seed=42)
    params_full = _fit_pipeline_params(df_full)

    # Variant A: val/test/monitor completely removed before fitting.
    df_train_only = df_full[df_full["split"] == "train"].copy().reset_index(drop=True)
    params_train_only = _fit_pipeline_params(df_train_only)

    # Variant B: val/test/monitor corrupted with extreme spikes, unseen strings, and V107 changed.
    df_corrupt = df_full.copy()
    non_tr = df_corrupt["split"] != "train"
    df_corrupt.loc[non_tr, "TransactionAmt"] = 1e9
    df_corrupt.loc[non_tr, "M4"] = "BRAND_NEW_TOKEN"
    df_corrupt.loc[non_tr, "V107"] = 999.0
    df_corrupt.loc[non_tr, "V2"] = -999.0
    params_corrupt = _fit_pipeline_params(df_corrupt)

    for variant_name, other in [("train_only", params_train_only), ("corrupt_eval", params_corrupt)]:
        assert params_full["clean_spec"] == other["clean_spec"], f"clean_spec differed in {variant_name}"
        assert params_full["enc"] == other["enc"], f"enc differed in {variant_name}"
        assert params_full["v_kept"] == other["v_kept"], f"v_kept differed in {variant_name}"
        assert params_full["v_dropped"] == other["v_dropped"], f"v_dropped differed in {variant_name}"
        assert params_full["num_art"] == other["num_art"], f"num_art differed in {variant_name}"

    # Also verify train rows' transformed matrices match bit-for-bit between full and train-only.
    n_tr = int((df_full["split"] == "train").sum())
    assert np.array_equal(params_full["X_num"][:n_tr], params_train_only["X_num"])
    assert np.array_equal(params_full["X_cat"][:n_tr], params_train_only["X_cat"])


def test_label_independence_shuffle_isfraud() -> None:
    """Shuffling isFraud must leave engineered features, encodings, transforms, and V-pruning identical."""
    df_a = _make_synthetic_dataset(seed=42)
    df_b = df_a.copy()
    rng = np.random.default_rng(999)
    df_b["isFraud"] = rng.permutation(df_b["isFraud"].to_numpy())

    res_a = _fit_pipeline_params(df_a)
    res_b = _fit_pipeline_params(df_b)

    assert res_a["num_names"] == res_b["num_names"]
    assert res_a["cat_names"] == res_b["cat_names"]
    assert res_a["clean_spec"] == res_b["clean_spec"]
    assert res_a["enc"] == res_b["enc"]
    assert res_a["v_kept"] == res_b["v_kept"]
    assert res_a["num_art"] == res_b["num_art"]
    assert np.array_equal(res_a["X_num"], res_b["X_num"])
    assert np.array_equal(res_a["X_cat"], res_b["X_cat"])

    forbidden = META_AND_TARGET_COLS
    assert not (set(res_a["num_names"]) & forbidden)
    assert not (set(res_a["cat_names"]) & forbidden)
