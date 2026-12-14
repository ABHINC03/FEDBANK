"""Causal feature engineering and train-only structural cleaning.

Why this module exists:
- Builds transaction, cyclical time, identity, and entity-history (`uid`) features
  using strictly past rows in `(TransactionDT, TransactionID)` order so no future
  information can ever leak backward.
- Computes `amt_cents` in float64 to avoid float32 rounding drift at large amounts.
- Never pools rows missing `card1`, `addr1`, or `D1` into a shared `uid`, and keeps
  `uid` strictly outside the model feature set.
- Drops only train-constant or train-exact-duplicate columns (never drops columns
  solely for high missingness).
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pandas as pd


META_AND_TARGET_COLS = {
    "TransactionID",
    "TransactionDT",
    "isFraud",
    "split",
    "window_id",
    "uid",
    "bank_id",
}

KEY_MISSING_COUNT_COLS = [
    "card1",
    "card2",
    "card3",
    "card5",
    "addr1",
    "addr2",
    "P_emaildomain",
    "R_emaildomain",
    "D1",
    "DeviceInfo",
]

ENGINEERED_BINARY_FLAGS = [
    "amt_is_round",
    "uid_first_seen",
    "has_identity",
    "email_match",
]

ENGINEERED_NUMERIC_COLS = [
    "amt_log",
    "amt_cents",
    "amt_is_round",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "uid_prior_count",
    "uid_first_seen",
    "uid_log_time_since_prev",
    "uid_amt_to_prior_mean",
    "has_identity",
    "email_match",
    "missing_key_count",
]


def _format_uid_part(val: Any) -> str:
    """Format an optional numeric/code field deterministically without float noise."""
    if pd.isna(val):
        return "_NA_"
    fval = float(val)
    if fval.is_integer():
        return str(int(fval))
    return f"{fval:.6g}"


def build_uid_series(df: pd.DataFrame) -> pd.Series:
    """Construct client entity key `uid` using card/addr/D1; isolate missing key rows."""
    tx_ids = df["TransactionID"].to_numpy(dtype=np.int64)
    dts = df["TransactionDT"].to_numpy(dtype=np.int64)
    card1 = df["card1"].to_numpy(dtype=np.float64)
    card2 = df["card2"].to_numpy(dtype=np.float64)
    card3 = df["card3"].to_numpy(dtype=np.float64)
    card5 = df["card5"].to_numpy(dtype=np.float64)
    addr1 = df["addr1"].to_numpy(dtype=np.float64)
    d1 = df["D1"].to_numpy(dtype=np.float64)

    day = dts // 86400
    valid_core = (~np.isnan(card1)) & (~np.isnan(addr1)) & (~np.isnan(d1))

    uids = np.empty(len(df), dtype=object)
    for i in range(len(df)):
        if not valid_core[i]:
            # Why: pooling rows with missing card1/addr1/D1 creates giant false entities.
            uids[i] = f"__UNIQ_{tx_ids[i]}"
        else:
            d1_origin = int(day[i] - round(d1[i]))
            c2 = "_NA_" if np.isnan(card2[i]) else str(int(card2[i])) if card2[i].is_integer() else f"{card2[i]:.6g}"
            c3 = "_NA_" if np.isnan(card3[i]) else str(int(card3[i])) if card3[i].is_integer() else f"{card3[i]:.6g}"
            c5 = "_NA_" if np.isnan(card5[i]) else str(int(card5[i])) if card5[i].is_integer() else f"{card5[i]:.6g}"
            uids[i] = f"{int(card1[i])}_{c2}_{c3}_{c5}_{int(addr1[i])}_{d1_origin}"

    return pd.Series(uids, index=df.index, dtype="string", name="uid")


def compute_bank_id(df: pd.DataFrame, num_banks: int = 5) -> pd.Series:
    """Stable hash of card1 (fallback TransactionID when card1 missing) mod 5 using hashlib."""
    card1 = df["card1"].to_numpy(dtype=np.float64)
    tx_ids = df["TransactionID"].to_numpy(dtype=np.int64)
    bank_ids = np.empty(len(df), dtype=np.int8)
    for i in range(len(df)):
        if np.isnan(card1[i]):
            key = f"tx:{tx_ids[i]}"
        else:
            c1_str = str(int(card1[i])) if card1[i].is_integer() else f"{card1[i]:.6g}"
            key = f"card1:{c1_str}"
        digest = hashlib.sha256(key.encode("utf-8")).digest()
        bank_ids[i] = int.from_bytes(digest[:8], "little") % num_banks
    return pd.Series(bank_ids, index=df.index, dtype="int8", name="bank_id")


def compute_engineered_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Compute all Section 5.1 causal engineered features and return (df_out, uid_series).

    Requires `df` to be sorted chronologically by `(TransactionDT, TransactionID)`.
    """
    assert df["TransactionDT"].is_monotonic_increasing, (
        "DataFrame must be sorted by TransactionDT before causal feature engineering"
    )

    n = len(df)
    amt_f64 = df["TransactionAmt"].to_numpy(dtype=np.float64)
    amt_safe = np.clip(amt_f64, 0.0, None)
    amt_log = np.log1p(amt_safe).astype(np.float32)

    # Why: multiply and round in float64 so large transaction amounts do not suffer float32 ULP drift.
    amt_cents = (np.round(amt_f64 * 1000.0) % 1000.0).astype(np.float32)
    amt_is_round = (amt_cents == 0.0).astype(np.float32)

    dts = df["TransactionDT"].to_numpy(dtype=np.int64)
    hour = (dts // 3600) % 24
    dow = (dts // 86400) % 7
    hour_angle = (2.0 * np.pi * hour) / 24.0
    dow_angle = (2.0 * np.pi * dow) / 7.0
    hour_sin = np.sin(hour_angle).astype(np.float32)
    hour_cos = np.cos(hour_angle).astype(np.float32)
    dow_sin = np.sin(dow_angle).astype(np.float32)
    dow_cos = np.cos(dow_angle).astype(np.float32)

    uid_series = build_uid_series(df)
    uid_vals = uid_series.tolist()

    uid_prior_count = np.zeros(n, dtype=np.float32)
    uid_first_seen = np.ones(n, dtype=np.float32)
    uid_log_time_since_prev = np.full(n, np.nan, dtype=np.float32)
    uid_amt_to_prior_mean = np.full(n, np.nan, dtype=np.float32)

    # Single sequential pass guarantees strict causality: row i only reads rows < i.
    state: dict[str, tuple[int, int, float]] = {}
    for i in range(n):
        key = uid_vals[i]
        cur_dt = int(dts[i])
        cur_amt = float(amt_f64[i])
        rec = state.get(key)
        if rec is None:
            state[key] = (1, cur_dt, cur_amt)
        else:
            cnt, prev_dt, sum_amt = rec
            uid_prior_count[i] = float(cnt)
            uid_first_seen[i] = 0.0
            gap = max(0, cur_dt - prev_dt)
            uid_log_time_since_prev[i] = np.float32(np.log1p(gap))
            prior_mean = sum_amt / cnt
            if prior_mean > 0.0 and np.isfinite(cur_amt):
                uid_amt_to_prior_mean[i] = np.float32(cur_amt / prior_mean)
            state[key] = (cnt + 1, cur_dt, sum_amt + cur_amt)

    # Presence of any identity column indicates an identity record was matched.
    id_presence_cols = [c for c in df.columns if c.startswith("id_") or c in {"DeviceType", "DeviceInfo"}]
    has_identity = df[id_presence_cols].notna().any(axis=1).to_numpy(dtype=np.float32)

    p_mail = df["P_emaildomain"]
    r_mail = df["R_emaildomain"]
    email_match = (p_mail.notna() & r_mail.notna() & (p_mail == r_mail)).to_numpy(dtype=np.float32)

    key_cols_present = [c for c in KEY_MISSING_COUNT_COLS if c in df.columns]
    missing_key_count = df[key_cols_present].isna().sum(axis=1).to_numpy(dtype=np.float32)

    eng_df = pd.DataFrame(
        {
            "amt_log": amt_log,
            "amt_cents": amt_cents,
            "amt_is_round": amt_is_round,
            "hour_sin": hour_sin,
            "hour_cos": hour_cos,
            "dow_sin": dow_sin,
            "dow_cos": dow_cos,
            "uid_prior_count": uid_prior_count,
            "uid_first_seen": uid_first_seen,
            "uid_log_time_since_prev": uid_log_time_since_prev,
            "uid_amt_to_prior_mean": uid_amt_to_prior_mean,
            "has_identity": has_identity,
            "email_match": email_match,
            "missing_key_count": missing_key_count,
        },
        index=df.index,
    )

    out = pd.concat([df, eng_df], axis=1)
    return out, uid_series


def replace_inf_with_null(df: pd.DataFrame) -> pd.DataFrame:
    """Replace +/-inf with NaN across numeric feature columns."""
    out = df.copy()
    num_cols = out.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        if col in META_AND_TARGET_COLS:
            continue
        arr = out[col].to_numpy()
        if np.isinf(arr).any():
            cleaned = arr.copy()
            cleaned[np.isinf(cleaned)] = np.nan
            out[col] = cleaned
    return out


def fit_clean_spec(train_df: pd.DataFrame) -> dict[str, list[str]]:
    """Identify train-constant and train-exact-duplicate columns on train only."""
    candidate_cols = [c for c in train_df.columns if c not in META_AND_TARGET_COLS]

    constant_cols: list[str] = []
    seen_hashes: dict[bytes, str] = {}
    duplicate_cols: list[str] = []

    for col in candidate_cols:
        s = train_df[col]
        if s.nunique(dropna=False) <= 1:
            constant_cols.append(col)
            continue

        # Hash column values (including null positions) to detect exact duplicates in O(N) time.
        if pd.api.types.is_numeric_dtype(s):
            arr = np.ascontiguousarray(s.to_numpy(dtype=np.float32))
            # Normalize all NaN bit patterns before hashing.
            na_mask = np.isnan(arr)
            if na_mask.any():
                arr = arr.copy()
                arr[na_mask] = np.nan
            col_digest = hashlib.sha256(arr.tobytes() + na_mask.tobytes()).digest()
        else:
            # Categorical/string column: include both positions and actual token labels.
            codes, uniques = pd.factorize(s, sort=False, use_na_sentinel=True)
            labels_bytes = "\x00".join(str(u) for u in uniques).encode("utf-8")
            col_digest = hashlib.sha256(np.ascontiguousarray(codes).tobytes() + labels_bytes).digest()

        if col_digest in seen_hashes:
            duplicate_cols.append(col)
        else:
            seen_hashes[col_digest] = col

    return {
        "dropped_constant_cols": constant_cols,
        "dropped_duplicate_cols": duplicate_cols,
    }


def apply_clean_spec(df: pd.DataFrame, clean_spec: dict[str, list[str]]) -> pd.DataFrame:
    """Replace inf with NaN and drop train-constant / train-duplicate columns."""
    out = replace_inf_with_null(df)
    to_drop = [
        c for c in clean_spec["dropped_constant_cols"] + clean_spec["dropped_duplicate_cols"]
        if c in out.columns
    ]
    if to_drop:
        out = out.drop(columns=to_drop)
    return out
