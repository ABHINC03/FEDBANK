"""Raw data loading, type normalization, and left-join for IEEE-CIS Fraud Detection.

Why this module exists:
- Normalizes `id-xx` column names to `id_xx` upfront so downstream modules never
  break across train/test or identity schema differences.
- Reads numeric columns as `float32` (keeping `TransactionID`/`TransactionDT` as
  `int64` and `isFraud` as `int8` to prevent precision loss on IDs/timestamps)
  to fit comfortably within 16 GB RAM on Windows.
- Reads categorical string columns as pandas nullable `string` dtype so missing
  values stay true nulls (`pd.NA`) and never silently convert into `"nan"`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import psutil
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]

# Columns in IEEE-CIS that are genuinely string-valued categoricals.
# Numeric ID/code columns (e.g., card1-card5, addr1-addr2, numeric id_*) are
# loaded as float32 here and mapped to categoricals explicitly in later stages.
STRING_CATEGORICAL_COLS = {
    "ProductCD",
    "card4",
    "card6",
    "P_emaildomain",
    "R_emaildomain",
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
    "DeviceInfo",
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
}

INT_ID_COLS = {
    "TransactionID": "int64",
    "TransactionDT": "int64",
    "isFraud": "int8",
}


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load YAML configuration relative to the repository root."""
    path = Path(config_path) if config_path is not None else REPO_ROOT / "config.yaml"
    if not path.is_absolute():
        path = REPO_ROOT / path
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(rel_or_abs: str | Path) -> Path:
    """Resolve a path relative to the repository root."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else REPO_ROOT / p


def check_system_ram(low_ram_threshold_gb: float = 16.0) -> float:
    """Print total physical RAM in GiB and return it so callers can enable blockwise V handling."""
    total_bytes = psutil.virtual_memory().total
    total_gib = total_bytes / (1024**3)
    mode = "BLOCKED V processing (<16 GiB)" if total_gib < low_ram_threshold_gb else "STANDARD"
    print(f"System RAM: {total_gib:.2f} GiB ({total_bytes:,} bytes) -> {mode}")
    return total_gib


def _normalize_col_name(col: str) -> str:
    # Why: test/identity variants sometimes use `id-01` instead of `id_01`.
    return col.replace("id-", "id_")


def _build_csv_dtypes(csv_path: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Inspect CSV header and assign explicit dtypes + normalized rename map."""
    header = pd.read_csv(csv_path, nrows=0).columns.tolist()
    rename_map = {col: _normalize_col_name(col) for col in header}
    dtypes: dict[str, str] = {}
    for raw_col, norm_col in rename_map.items():
        if norm_col in INT_ID_COLS:
            dtypes[raw_col] = INT_ID_COLS[norm_col]
        elif norm_col in STRING_CATEGORICAL_COLS:
            dtypes[raw_col] = "string"
        else:
            dtypes[raw_col] = "float32"
    return dtypes, rename_map


def load_raw_merged(config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Load transaction and identity CSVs, normalize column names, and left-join on TransactionID."""
    if config is None:
        config = load_config()

    tx_path = resolve_path(config["paths"]["raw_transaction"])
    id_path = resolve_path(config["paths"]["raw_identity"])
    expected_rows = int(config["split"]["expected_rows"])

    tx_dtypes, tx_rename = _build_csv_dtypes(tx_path)
    id_dtypes, id_rename = _build_csv_dtypes(id_path)

    tx_df = pd.read_csv(tx_path, dtype=tx_dtypes, keep_default_na=True, low_memory=False)
    tx_df = tx_df.rename(columns=tx_rename)

    id_df = pd.read_csv(id_path, dtype=id_dtypes, keep_default_na=True, low_memory=False)
    id_df = id_df.rename(columns=id_rename)

    # Validate 1:1 join cardinality before merging so silent row multiplication is impossible.
    assert tx_df["TransactionID"].is_unique, "TransactionID is not unique in train_transaction.csv"
    assert id_df["TransactionID"].is_unique, "TransactionID is not unique in train_identity.csv"

    merged = tx_df.merge(id_df, on="TransactionID", how="left", validate="one_to_one")

    assert len(merged) == expected_rows, (
        f"Expected {expected_rows} rows after left-join, got {len(merged)}"
    )
    assert merged["TransactionID"].is_unique, "TransactionID is not unique after merge"

    return merged


if __name__ == "__main__":
    cfg = load_config()
    check_system_ram(float(cfg["runtime"]["low_ram_threshold_gb"]))
    df = load_raw_merged(cfg)
    print(f"Loaded merged dataset: shape={df.shape}, dtypes={df.dtypes.value_counts().to_dict()}")
