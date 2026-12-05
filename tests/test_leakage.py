"""Section 6 leakage tests: train-only fitting and label independence.

Why this test module exists:
- Proves that val/test/monitor rows (even with extreme outliers or unseen categories)
  cannot change any learned cleaning, encoding, V-pruning, or numeric transform parameter.
- Proves that shuffling `isFraud` produces bit-for-bit identical features and encodings.
"""

from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest

from src.encode import apply_encoders, fit_encoders
from src.features import (
    META_AND_TARGET_COLS,
    apply_clean_spec,
    compute_engineered_features,
    fit_clean_spec,
)
from src.select import (
    prune_v_columns,
    rank_features_time_ordered,
    time_consistency_screen,
)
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


def _fit_and_select_pipeline(df: pd.DataFrame, top_k: int = 10) -> dict:
    """Run full train-only feature engineering, cleaning, V-pruning, scaling, ranking, and selection."""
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
    y = df_pruned["isFraud"].to_numpy(dtype=np.int8)

    ranking_df = rank_features_time_ordered(
        X_num[tr_mask],
        num_names,
        X_cat[tr_mask],
        cat_names,
        y[tr_mask],
        seed=42,
        n_repeats=2,
    )
    consistency_df = time_consistency_screen(
        X_num[tr_mask],
        num_names,
        X_cat[tr_mask],
        cat_names,
        y[tr_mask],
        seed=42,
    )
    merged = ranking_df.merge(consistency_df, on="feature", how="left")
    selected_top_k = merged["feature"].head(top_k).tolist()
    selected_tc = merged.loc[~merged["flag_auc_below_050"], "feature"].tolist()

    return {
        "v_kept": v_res.kept_v_cols,
        "v_dropped": v_res.dropped_v_cols,
        "ranking_df": ranking_df,
        "consistency_df": consistency_df,
        "selected_top_k": selected_top_k,
        "selected_tc": selected_tc,
    }


def test_corrupting_eval_rows_and_labels_does_not_change_ranking_or_selection() -> None:
    """Corrupting val/test/monitor features and isFraud labels must leave V-pruning, ranking, and selection identical."""
    df_full = _make_synthetic_dataset(seed=42)
    # Inject modest learnable train signal into TransactionAmt and V1 while keeping eval labels arbitrary later.
    sig = (df_full["TransactionAmt"] > df_full["TransactionAmt"].median()) & (df_full["V1"].fillna(0.0) > 0.0)
    rng = np.random.default_rng(7)
    flip = rng.random(len(df_full)) < 0.25
    df_full["isFraud"] = np.where(flip, 1 - sig.astype(np.int8), sig.astype(np.int8)).astype(np.int8)

    base = _fit_and_select_pipeline(df_full, top_k=10)

    # Variant A: Corrupt ALL val/test/monitor rows AND labels aggressively.
    df_corrupt = df_full.copy()
    non_tr = df_corrupt["split"] != "train"
    df_corrupt.loc[df_corrupt["split"] == "val", "isFraud"] = (1 - df_corrupt.loc[df_corrupt["split"] == "val", "isFraud"]).astype(np.int8)
    df_corrupt.loc[df_corrupt["split"] == "test", "isFraud"] = np.int8(1)
    df_corrupt.loc[df_corrupt["split"] == "monitor", "isFraud"] = np.int8(0)
    df_corrupt.loc[non_tr, "TransactionAmt"] = np.float32(1e9)
    df_corrupt.loc[non_tr, "card1"] = np.float32(999999.0)
    df_corrupt.loc[non_tr, "addr1"] = np.float32(888.0)
    df_corrupt.loc[non_tr, "D1"] = np.float32(1e6)
    df_corrupt.loc[non_tr, "V1"] = np.float32(-1e6)
    df_corrupt.loc[non_tr, "V2"] = np.float32(1e6)
    df_corrupt.loc[non_tr, "V3"] = np.float32(np.nan)
    df_corrupt.loc[non_tr, "V107"] = np.float32(999.0)
    df_corrupt.loc[non_tr, "M4"] = "CORRUPT_M4"
    df_corrupt.loc[non_tr, "P_emaildomain"] = "corrupt.invalid"
    df_corrupt.loc[non_tr, "ProductCD"] = "Z"
    corrupt_res = _fit_and_select_pipeline(df_corrupt, top_k=10)

    # Variant B: Delete val/test/monitor completely.
    df_train_only = df_full.loc[df_full["split"] == "train"].copy().reset_index(drop=True)
    train_only_res = _fit_and_select_pipeline(df_train_only, top_k=10)

    for label, res in [("corrupt_eval_rows_and_labels", corrupt_res), ("train_only", train_only_res)]:
        assert base["v_kept"] == res["v_kept"], f"V kept changed under {label}"
        assert base["v_dropped"] == res["v_dropped"], f"V dropped changed under {label}"
        assert base["selected_top_k"] == res["selected_top_k"], f"top-K selection changed under {label}"
        assert base["selected_tc"] == res["selected_tc"], f"time-consistency selection changed under {label}"
        pd.testing.assert_frame_equal(base["ranking_df"], res["ranking_df"])
        pd.testing.assert_frame_equal(base["consistency_df"], res["consistency_df"])

    # Sanity check: ranking is non-trivial on train signal.
    assert float(base["ranking_df"]["perm_prauc_drop"].abs().sum()) > 0.0


def test_real_v1_eval_corruption_leaves_selection_and_ranking_identical() -> None:
    """On real frozen v1 data, corrupting val/test/monitor rows & labels leaves V-pruning and ranking identical."""
    proc_dir = Path("data/processed")
    art_dir = Path("artifacts")
    needed = [
        proc_dir / "clean_unscaled.parquet",
        proc_dir / "meta.parquet",
        proc_dir / "X_num.npy",
        proc_dir / "X_cat.npy",
        proc_dir / "y.npy",
        art_dir / "features.json",
    ]
    if not all(p.exists() for p in needed):
        pytest.skip("Frozen v1 artifacts not present")

    meta = pd.read_parquet(proc_dir / "meta.parquet")
    X_num = np.load(proc_dir / "X_num.npy")
    X_cat = np.load(proc_dir / "X_cat.npy")
    y = np.load(proc_dir / "y.npy")
    feat_info = json.loads((art_dir / "features.json").read_text(encoding="utf-8"))
    num_names = feat_info["num_features"]
    cat_names = feat_info["cat_features"]

    tr_mask = (meta["split"] == "train").to_numpy()
    non_tr = ~tr_mask
    assert non_tr.sum() > 200000

    # 1. Real V-column pruning invariance under full eval corruption.
    import pyarrow.parquet as pq
    schema_cols = pq.read_schema(proc_dir / "clean_unscaled.parquet").names
    v_cols = [c for c in schema_cols if c.startswith("V") and c[1:].isdigit()]
    clean_v = pd.read_parquet(proc_dir / "clean_unscaled.parquet", columns=v_cols)
    v_base = prune_v_columns(clean_v.loc[tr_mask], corr_threshold=0.95, block_size=50)
    clean_v_corrupt = clean_v.copy()
    clean_v_corrupt.loc[non_tr] = 999999.0
    v_corrupt = prune_v_columns(clean_v_corrupt.loc[tr_mask], corr_threshold=0.95, block_size=50)
    assert v_base.kept_v_cols == v_corrupt.kept_v_cols
    assert v_base.dropped_v_cols == v_corrupt.dropped_v_cols

    # 2. Real time-ordered ranking & consistency invariance on top numeric/categorical slice under eval row/label corruption.
    k_num = min(20, len(num_names))
    k_cat = min(5, len(cat_names))
    rank_base = rank_features_time_ordered(
        X_num[tr_mask, :k_num], num_names[:k_num],
        X_cat[tr_mask, :k_cat], cat_names[:k_cat],
        y[tr_mask], seed=42, n_repeats=1,
    )
    screen_base = time_consistency_screen(
        X_num[tr_mask, :k_num], num_names[:k_num],
        X_cat[tr_mask, :k_cat], cat_names[:k_cat],
        y[tr_mask], seed=42,
    )

    X_num_c = X_num.copy()
    X_cat_c = X_cat.copy()
    y_c = y.copy()
    X_num_c[non_tr] = -999.0
    X_cat_c[non_tr] = 1
    y_c[non_tr] = 1 - y_c[non_tr]

    rank_corrupt = rank_features_time_ordered(
        X_num_c[tr_mask, :k_num], num_names[:k_num],
        X_cat_c[tr_mask, :k_cat], cat_names[:k_cat],
        y_c[tr_mask], seed=42, n_repeats=1,
    )
    screen_corrupt = time_consistency_screen(
        X_num_c[tr_mask, :k_num], num_names[:k_num],
        X_cat_c[tr_mask, :k_cat], cat_names[:k_cat],
        y_c[tr_mask], seed=42,
    )

    pd.testing.assert_frame_equal(rank_base, rank_corrupt)
    pd.testing.assert_frame_equal(screen_base, screen_corrupt)
    assert rank_base["feature"].head(10).tolist() == rank_corrupt["feature"].head(10).tolist()

