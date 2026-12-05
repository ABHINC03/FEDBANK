"""Categorical encoding fitted strictly on the train split.

Why this module exists:
- Prevents the old pipeline's M4 bug (hard-coded T/F lookup dropping M0/M1/M2)
  by learning every low-cardinality vocabulary directly from the training split.
- Converts high-cardinality code/string columns into `log1p(train frequency)`
  so raw codes like `card1`/`card3` are never fed as meaningless numeric magnitudes.
- Reserves index `0` for true nulls (`pd.isna`) and `1` for unseen non-null values
  without ever converting nulls into `"nan"` strings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


HIGH_CARD_COLS = [
    "card1",
    "card2",
    "card3",
    "card5",
    "addr1",
    "addr2",
    "P_emaildomain",
    "R_emaildomain",
    "DeviceInfo",
]

LOW_CARD_STRING_COLS = [
    "ProductCD",
    "card4",
    "card6",
    "M1",
    "M2",
    "M3",
    "M4",
    "M5",
    "M6",
    "M7",
    "M8",
    "M9",
    "DeviceType",
    "id_12",
    "id_15",
    "id_16",
    "id_23",
    "id_27",
    "id_28",
    "id_29",
    "id_30",
    "id_31",
    "id_33",
    "id_34",
    "id_35",
    "id_36",
    "id_37",
    "id_38",
]

NUMERIC_ID_CODE_COLS = [
    "id_13",
    "id_14",
    "id_17",
    "id_18",
    "id_19",
    "id_20",
    "id_21",
    "id_22",
    "id_24",
    "id_25",
    "id_26",
    "id_32",
]

LOW_CARD_COLS = LOW_CARD_STRING_COLS + NUMERIC_ID_CODE_COLS


def _series_to_canonical_keys(s: pd.Series) -> pd.Series:
    """Convert non-null values to canonical string keys while preserving true nulls as None."""
    if pd.api.types.is_numeric_dtype(s):
        arr = s.to_numpy(dtype=np.float64)
        na_mask = np.isnan(arr)
        out = np.empty(len(arr), dtype=object)
        out[na_mask] = None
        valid_idx = np.flatnonzero(~na_mask)
        if len(valid_idx) > 0:
            vals = arr[valid_idx]
            int_mask = np.floor(vals) == vals
            if int_mask.all():
                out[valid_idx] = vals.astype(np.int64).astype(str)
            else:
                # Handle mixed integer/float codes cleanly without trailing `.0` on integers.
                str_vals = np.empty(len(vals), dtype=object)
                str_vals[int_mask] = vals[int_mask].astype(np.int64).astype(str)
                str_vals[~int_mask] = [f"{v:.6g}" for v in vals[~int_mask]]
                out[valid_idx] = str_vals
        return pd.Series(out, index=s.index, dtype=object)

    # Nullable string/object series: keep nulls as None, never cast NaN to "nan".
    return s.astype(object).where(s.notna(), None)


@dataclass
class EncoderArtifacts:
    """Train-fitted frequency maps and embedding vocabularies."""

    high_card_cols: list[str] = field(default_factory=list)
    low_card_cols: list[str] = field(default_factory=list)
    freq_maps: dict[str, dict[str, float]] = field(default_factory=dict)
    vocabs: dict[str, dict[str, int]] = field(default_factory=dict)
    vocab_sizes: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "high_card_cols": self.high_card_cols,
            "low_card_cols": self.low_card_cols,
            "freq_maps": self.freq_maps,
            "vocabs": self.vocabs,
            "vocab_sizes": self.vocab_sizes,
        }


def fit_encoders(train_df: pd.DataFrame) -> EncoderArtifacts:
    """Fit frequency encodings and embedding vocabularies on train_df only."""
    hc_cols = [c for c in HIGH_CARD_COLS if c in train_df.columns]
    lc_cols = [c for c in LOW_CARD_COLS if c in train_df.columns]

    freq_maps: dict[str, dict[str, float]] = {}
    for col in hc_cols:
        keys = _series_to_canonical_keys(train_df[col]).dropna()
        vc = keys.value_counts()
        freq_maps[col] = {
            str(k): float(np.log1p(cnt))
            for k, cnt in sorted(vc.items(), key=lambda x: str(x[0]))
        }

    vocabs: dict[str, dict[str, int]] = {}
    vocab_sizes: dict[str, int] = {}
    for col in lc_cols:
        keys = _series_to_canonical_keys(train_df[col]).dropna()
        vc = keys.value_counts()
        # Sort by frequency descending, then token string ascending for deterministic IDs.
        ordered_tokens = [
            str(k) for k, _ in sorted(vc.items(), key=lambda x: (-int(x[1]), str(x[0])))
        ]
        # 0 = missing, 1 = unseen, 2.. = observed train values.
        mapping = {tok: idx + 2 for idx, tok in enumerate(ordered_tokens)}
        vocabs[col] = mapping
        vocab_sizes[col] = len(mapping) + 2

    return EncoderArtifacts(
        high_card_cols=hc_cols,
        low_card_cols=lc_cols,
        freq_maps=freq_maps,
        vocabs=vocabs,
        vocab_sizes=vocab_sizes,
    )


def apply_encoders(
    df: pd.DataFrame,
    artifacts: EncoderArtifacts,
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Transform categoricals: returns (df_with_freq_numerics, X_cat_int32, cat_col_names).

    Original raw categorical columns are removed from `df_with_freq_numerics` so raw
    codes are never treated as numeric magnitudes.
    """
    freq_data: dict[str, np.ndarray] = {}
    for col in artifacts.high_card_cols:
        fmap = artifacts.freq_maps[col]
        keys = _series_to_canonical_keys(df[col])
        na_mask = keys.isna().to_numpy()
        mapped = keys.map(fmap).fillna(0.0).to_numpy(dtype=np.float32)
        # Preserve nulls as NaN so Section 5.4 handles missing indicators + train median fill.
        mapped[na_mask] = np.nan
        freq_data[f"{col}_freq"] = mapped

    cat_cols = list(artifacts.low_card_cols)
    X_cat = np.zeros((len(df), len(cat_cols)), dtype=np.int32)
    for j, col in enumerate(cat_cols):
        vocab = artifacts.vocabs[col]
        keys = _series_to_canonical_keys(df[col])
        na_mask = keys.isna().to_numpy()
        # Non-null unseen values map to 1; missing rows reset to 0.
        mapped = keys.map(vocab).fillna(1).to_numpy(dtype=np.int32)
        mapped[na_mask] = 0
        X_cat[:, j] = mapped

    drop_raw_cats = [c for c in artifacts.high_card_cols + artifacts.low_card_cols if c in df.columns]
    out_df = df.drop(columns=drop_raw_cats)
    if freq_data:
        out_df = pd.concat([out_df, pd.DataFrame(freq_data, index=df.index)], axis=1)

    return out_df, X_cat, cat_cols
