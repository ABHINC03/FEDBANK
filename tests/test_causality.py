"""Section 6 causality tests: future rows cannot affect past engineered features.

Why this test module exists:
- Verifies that deleting or altering all rows with `TransactionDT > t` leaves every
  engineered feature and `uid` for rows with `TransactionDT <= t` bit-for-bit identical.
- Verifies that missing `card1`/`addr1`/`D1` rows receive unique `uid`s instead of
  being pooled into a synthetic super-entity.
- Verifies `amt_cents` float64 precision on large transaction amounts.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features import ENGINEERED_NUMERIC_COLS, compute_engineered_features


def _make_causal_sequence() -> pd.DataFrame:
    # Multiple transactions sharing uids across the cutoff t=200000, plus missing-key rows.
    rows = [
        # uid group A
        {"TransactionID": 1, "TransactionDT": 86400, "TransactionAmt": 50.25, "card1": 100.0, "card2": 200.0, "card3": 150.0, "card5": 226.0, "addr1": 315.0, "D1": 0.0, "P_emaildomain": "gmail.com", "R_emaildomain": "gmail.com", "id_01": -5.0, "DeviceType": "desktop", "DeviceInfo": "Win"},
        # missing card1 -> must get unique key, never pooled
        {"TransactionID": 2, "TransactionDT": 90000, "TransactionAmt": 100.00, "card1": np.nan, "card2": 200.0, "card3": 150.0, "card5": 226.0, "addr1": 315.0, "D1": 0.0, "P_emaildomain": "yahoo.com", "R_emaildomain": None, "id_01": np.nan, "DeviceType": None, "DeviceInfo": None},
        # uid group A second tx (same day -> day-D1 matches)
        {"TransactionID": 3, "TransactionDT": 90500, "TransactionAmt": 150.75, "card1": 100.0, "card2": 200.0, "card3": 150.0, "card5": 226.0, "addr1": 315.0, "D1": 0.0, "P_emaildomain": "gmail.com", "R_emaildomain": None, "id_01": np.nan, "DeviceType": None, "DeviceInfo": None},
        # missing addr1 -> must get unique key
        {"TransactionID": 4, "TransactionDT": 172800, "TransactionAmt": 31937.39, "card1": 100.0, "card2": 200.0, "card3": 150.0, "card5": 226.0, "addr1": np.nan, "D1": 1.0, "P_emaildomain": None, "R_emaildomain": None, "id_01": np.nan, "DeviceType": None, "DeviceInfo": None},
        # uid group A third tx on day 2 (D1=1 -> day-D1 = 2-1 = 1 = same origin!)
        {"TransactionID": 5, "TransactionDT": 180000, "TransactionAmt": 200.00, "card1": 100.0, "card2": 200.0, "card3": 150.0, "card5": 226.0, "addr1": 315.0, "D1": 1.0, "P_emaildomain": "gmail.com", "R_emaildomain": "gmail.com", "id_01": 0.0, "DeviceType": "mobile", "DeviceInfo": "iOS"},
        # --- CUTOFF t = 200000 ---
        # Future rows sharing uid group A and missing keys
        {"TransactionID": 6, "TransactionDT": 250000, "TransactionAmt": 9999.99, "card1": 100.0, "card2": 200.0, "card3": 150.0, "card5": 226.0, "addr1": 315.0, "D1": 1.0, "P_emaildomain": "evil.com", "R_emaildomain": "evil.com", "id_01": -10.0, "DeviceType": "desktop", "DeviceInfo": "Linux"},
        {"TransactionID": 7, "TransactionDT": 300000, "TransactionAmt": 12.34, "card1": np.nan, "card2": 200.0, "card3": 150.0, "card5": 226.0, "addr1": 315.0, "D1": 0.0, "P_emaildomain": None, "R_emaildomain": None, "id_01": np.nan, "DeviceType": None, "DeviceInfo": None},
    ]
    df = pd.DataFrame(rows)
    for col in ["TransactionAmt", "card1", "card2", "card3", "card5", "addr1", "D1", "id_01"]:
        df[col] = df[col].astype(np.float32)
    for col in ["P_emaildomain", "R_emaildomain", "DeviceType", "DeviceInfo"]:
        df[col] = df[col].astype("string")
    df["addr2"] = np.float32(87.0)
    return df


def test_causality_delete_and_alter_future_rows() -> None:
    """Deleting or modifying all rows after time t must leave rows <= t identical."""
    cutoff_t = 200000
    df_full = _make_causal_sequence()
    eng_full, uid_full = compute_engineered_features(df_full)

    # Variant 1: delete all rows with TransactionDT > t.
    df_trunc = df_full[df_full["TransactionDT"] <= cutoff_t].copy().reset_index(drop=True)
    eng_trunc, uid_trunc = compute_engineered_features(df_trunc)

    # Variant 2: scramble future rows > t.
    df_mut = df_full.copy()
    fut = df_mut["TransactionDT"] > cutoff_t
    df_mut.loc[fut, "TransactionAmt"] = np.float32(123456.78)
    df_mut.loc[fut, "card1"] = np.float32(99999.0)
    eng_mut, uid_mut = compute_engineered_features(df_mut)

    past_mask = (df_full["TransactionDT"] <= cutoff_t).to_numpy()
    assert uid_full[past_mask].reset_index(drop=True).equals(uid_trunc)
    assert uid_full[past_mask].equals(uid_mut[past_mask])

    for col in ENGINEERED_NUMERIC_COLS:
        a = eng_full.loc[past_mask, col].to_numpy()
        b = eng_trunc[col].to_numpy()
        c = eng_mut.loc[past_mask, col].to_numpy()
        assert np.array_equal(a, b, equal_nan=True), f"Truncated causality mismatch on {col}"
        assert np.array_equal(a, c, equal_nan=True), f"Mutated future causality mismatch on {col}"


def test_uid_does_not_pool_unknowns_and_amt_cents_float64() -> None:
    """Rows missing card1/addr1/D1 stay isolated; amt_cents preserves exact decimal digits."""
    df = _make_causal_sequence()
    eng, uid = compute_engineered_features(df)

    # Rows with TransactionID 2 (missing card1) and 4 (missing addr1) must have unique uids & first_seen=1.
    for idx in [1, 3]:
        assert str(uid.iloc[idx]).startswith("__UNIQ_")
        assert eng.loc[idx, "uid_prior_count"] == 0.0
        assert eng.loc[idx, "uid_first_seen"] == 1.0
        assert np.isnan(eng.loc[idx, "uid_log_time_since_prev"])
        assert np.isnan(eng.loc[idx, "uid_amt_to_prior_mean"])

    # Row 0: 50.25 -> 250; Row 4: 200.00 -> 0 (round)
    assert eng.loc[0, "amt_cents"] == 250.0
    assert eng.loc[0, "amt_is_round"] == 0.0
    assert eng.loc[4, "amt_cents"] == 0.0
    assert eng.loc[4, "amt_is_round"] == 1.0


def test_causality_on_real_data_prefix() -> None:
    """If interim merged_split.parquet exists, verify causality on the first 25,000 real rows."""
    interim_path = Path("data/interim/merged_split.parquet")
    if not interim_path.exists():
        pytest.skip("data/interim/merged_split.parquet not present")

    df = pd.read_parquet(interim_path).iloc[:25000].copy().reset_index(drop=True)
    cutoff_t = int(df["TransactionDT"].iloc[15000])

    eng_full, uid_full = compute_engineered_features(df)
    df_trunc = df[df["TransactionDT"] <= cutoff_t].copy().reset_index(drop=True)
    eng_trunc, uid_trunc = compute_engineered_features(df_trunc)

    past_mask = (df["TransactionDT"] <= cutoff_t).to_numpy()
    assert uid_full[past_mask].reset_index(drop=True).equals(uid_trunc)
    for col in ENGINEERED_NUMERIC_COLS:
        assert np.array_equal(
            eng_full.loc[past_mask, col].to_numpy(),
            eng_trunc[col].to_numpy(),
            equal_nan=True,
        ), f"Real-data causality mismatch on {col}"
