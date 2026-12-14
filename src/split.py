"""Chronological sorting and positional split into train/val/test/monitor.

Why this module exists:
- Enforces strict temporal ordering (`TransactionDT`, tie-broken by `TransactionID`)
  before splitting so future transactions never leak into earlier splits.
- Assigns deterministic 3,000-row drift monitoring windows (`window_id` 0..49)
  on the monitor split while keeping train/val/test and overflow monitor rows at -1.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.io import check_system_ram, load_config, load_raw_merged, resolve_path


def sort_and_split(df: pd.DataFrame, config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Sort chronologically and assign split labels and monitor window_id."""
    if config is None:
        config = load_config()

    split_cfg = config["split"]
    n_train = int(split_cfg["train_size"])
    n_val = int(split_cfg["val_size"])
    n_test = int(split_cfg["test_size"])
    n_monitor = int(split_cfg["monitor_size"])
    win_size = int(split_cfg["monitor_window_size"])
    n_windows = int(split_cfg["monitor_num_windows"])

    total_expected = n_train + n_val + n_test + n_monitor
    assert len(df) == total_expected, (
        f"Dataset length {len(df)} does not match split sum {total_expected}"
    )

    # Stable mergesort guarantees deterministic ordering on any ties.
    df = df.sort_values(["TransactionDT", "TransactionID"], kind="mergesort").reset_index(drop=True)

    # Verify monotonic non-decreasing time after sort.
    assert df["TransactionDT"].is_monotonic_increasing, "TransactionDT is not monotonic after sorting"

    splits = np.empty(len(df), dtype=object)
    i1 = n_train
    i2 = i1 + n_val
    i3 = i2 + n_test
    i4 = i3 + n_monitor

    splits[:i1] = "train"
    splits[i1:i2] = "val"
    splits[i2:i3] = "test"
    splits[i3:i4] = "monitor"

    window_id = np.full(len(df), -1, dtype=np.int32)
    monitor_pos = np.arange(n_monitor, dtype=np.int64)
    in_windows = monitor_pos < (n_windows * win_size)
    monitor_windows = np.where(in_windows, monitor_pos // win_size, -1).astype(np.int32)
    window_id[i3:i4] = monitor_windows

    meta_extra = pd.DataFrame(
        {
            "split": pd.Series(splits, dtype="string"),
            "window_id": window_id,
        },
        index=df.index,
    )
    df = pd.concat([df, meta_extra], axis=1)
    return df


def print_split_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Print row count, fraud rate, and TransactionDT range per split."""
    rows = []
    for split_name in ["train", "val", "test", "monitor"]:
        sub = df[df["split"] == split_name]
        n = len(sub)
        fraud_count = int(sub["isFraud"].sum())
        fraud_rate = float(sub["isFraud"].mean())
        dt_min = int(sub["TransactionDT"].min())
        dt_max = int(sub["TransactionDT"].max())
        rows.append(
            {
                "split": split_name,
                "rows": n,
                "fraud_count": fraud_count,
                "fraud_rate": fraud_rate,
                "dt_min": dt_min,
                "dt_max": dt_max,
            }
        )
    summary = pd.DataFrame(rows)
    print("\nSplit Summary:")
    print(summary.to_string(index=False))
    n_win = int(df.loc[df["window_id"] >= 0, "window_id"].nunique())
    n_win_rows = int((df["window_id"] >= 0).sum())
    print(f"Monitor windows: {n_win} windows covering {n_win_rows:,} rows (window_id 0..{n_win - 1})")
    return summary


def run_load_and_split(save_interim: bool = True) -> pd.DataFrame:
    """Execute load + sort + split and optionally persist data/interim/merged_split.parquet."""
    cfg = load_config()
    check_system_ram(float(cfg["runtime"]["low_ram_threshold_gb"]))
    df = load_raw_merged(cfg)
    df = sort_and_split(df, cfg)
    print_split_summary(df)

    if save_interim:
        out_dir = resolve_path(cfg["paths"]["interim_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "merged_split.parquet"
        df.to_parquet(out_path, index=False, engine="pyarrow")
        print(f"Saved interim merged split to {out_path}")
    return df


if __name__ == "__main__":
    run_load_and_split(save_interim=True)
