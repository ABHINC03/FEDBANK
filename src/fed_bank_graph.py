"""Bank split statistics, cross-bank edge loss reporting, and per-bank causal graphs.

Why this module exists:
- In federated learning across 5 banks (`bank_id = hash(card1) % 5`), no bank can
  traverse entity edges whose source transaction belongs to another bank.
- Filters frozen `graph_v1.npz` cleanly into per-bank causal graphs
  (`data/processed/v1_fed/graph_bank_{b}.npz`) using stable left-compaction so
  every surviving edge keeps its exact `v1` relative neighbor order, edge type,
  and `log_dt`, while remapping indices to bank-local `0..n_b-1` for direct use
  with `CausalNeighborSampler`.
- Audits per-bank/per-split class balance, key feature means, isolated-node
  shares, and edge loss by both edge type and bank (flagging low-fraud banks or
  unusual fraud rates before Phase 2 model training).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.graph import EDGE_TYPE_NAMES, SELF_ETYPE
from src.io import load_config, resolve_path


KEY_FEATURES_10 = [
    "TransactionAmt",
    "C1",
    "C13",
    "C14",
    "D1",
    "D2",
    "D4",
    "D15",
    "id_02",
    "amt_log",
]

SPLITS_ORDER = ["train", "val", "test", "monitor"]


def filter_graph_for_bank(
    nbr: np.ndarray,
    etype: np.ndarray,
    mask: np.ndarray,
    log_dt: np.ndarray,
    bank_ids: np.ndarray,
    bank_id: int,
) -> dict[str, np.ndarray]:
    """Filter global causal graph tensors to one bank, preserving exact neighbor order.

    Returns dict with `global_node_ids`, bank-local `nbr`, `etype`, `mask`, `log_dt`.
    Slot 0 is always the self-loop; invalid/cross-bank slots are removed via stable
    left-compaction and padded with `nbr=0, etype=0, mask=False, log_dt=0.0`.
    """
    n = len(bank_ids)
    assert nbr.shape[0] == n and etype.shape[0] == n and mask.shape[0] == n and log_dt.shape[0] == n

    global_node_ids = np.flatnonzero(bank_ids == bank_id).astype(np.int32)
    n_b = len(global_node_ids)
    k = nbr.shape[1]

    # Map global index -> bank-local index (-1 for nodes outside this bank).
    g2l = np.full(n, -1, dtype=np.int32)
    g2l[global_node_ids] = np.arange(n_b, dtype=np.int32)

    b_nbr_g = nbr[global_node_ids]
    b_etype = etype[global_node_ids]
    b_mask = mask[global_node_ids]
    b_log_dt = log_dt[global_node_ids]

    # Keep valid slots whose source node is in the same bank (self-loop always stays).
    src_in_bank = np.where(b_mask, bank_ids[b_nbr_g] == bank_id, False)
    keep_mask = b_mask & src_in_bank

    # Stable left-compaction preserves exact v1 neighbor order for every node.
    order = np.argsort(~keep_mask, axis=1, kind="stable")
    rows = np.arange(n_b)[:, None]

    out_nbr_g = b_nbr_g[rows, order]
    out_etype = b_etype[rows, order]
    out_mask = keep_mask[rows, order]
    out_log_dt = b_log_dt[rows, order]

    out_nbr_local = np.zeros((n_b, k), dtype=np.int32)
    out_nbr_local[out_mask] = g2l[out_nbr_g[out_mask]]
    out_etype[~out_mask] = 0
    out_log_dt[~out_mask] = 0.0

    # Ensure slot 0 stays exact self-loop.
    assert out_mask[:, 0].all(), f"Bank {bank_id}: lost self-loop on slot 0"
    assert np.array_equal(out_nbr_local[:, 0], np.arange(n_b, dtype=np.int32))
    assert (out_etype[:, 0] == SELF_ETYPE).all()
    assert (out_log_dt[:, 0] == 0.0).all()

    return {
        "global_node_ids": global_node_ids,
        "nbr": out_nbr_local,
        "etype": out_etype.astype(np.int8, copy=False),
        "mask": out_mask.astype(bool, copy=False),
        "log_dt": out_log_dt.astype(np.float32, copy=False),
    }


def compute_edge_loss_tables(
    nbr: np.ndarray,
    etype: np.ndarray,
    mask: np.ndarray,
    bank_ids: np.ndarray,
    splits: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Compute cross-bank edge loss overall, by split, by edge type, and by bank x edge type."""
    n = len(bank_ids)
    entity_mask = mask[:, 1:]
    dst_rows, slot_cols = np.nonzero(entity_mask)
    src_rows = nbr[dst_rows, 1 + slot_cols]
    e_types = etype[dst_rows, 1 + slot_cols]

    dst_banks = bank_ids[dst_rows]
    src_banks = bank_ids[src_rows]
    dst_splits = splits[dst_rows]
    is_cross = src_banks != dst_banks

    total_edges = int(len(dst_rows))
    cross_edges = int(is_cross.sum())

    # 1. Summary by edge type (all nodes).
    type_rows: list[dict[str, Any]] = []
    for t in [0, 1, 2, 3]:
        t_sel = e_types == t
        t_tot = int(t_sel.sum())
        t_cross = int((t_sel & is_cross).sum())
        type_rows.append(
            {
                "scope": "all_splits",
                "type_id": t,
                "edge_type": EDGE_TYPE_NAMES[t],
                "v1_edges": t_tot,
                "kept_same_bank": t_tot - t_cross,
                "removed_cross_bank": t_cross,
                "loss_share": float(t_cross / t_tot) if t_tot > 0 else 0.0,
            }
        )
    type_rows.append(
        {
            "scope": "all_splits",
            "type_id": -1,
            "edge_type": "total_entity_edges",
            "v1_edges": total_edges,
            "kept_same_bank": total_edges - cross_edges,
            "removed_cross_bank": cross_edges,
            "loss_share": float(cross_edges / total_edges) if total_edges > 0 else 0.0,
        }
    )

    # Also append split-level totals.
    split_summary: dict[str, Any] = {}
    for sp in SPLITS_ORDER:
        sp_sel = dst_splits == sp
        sp_tot = int(sp_sel.sum())
        sp_cross = int((sp_sel & is_cross).sum())
        split_summary[sp] = {
            "v1_edges": sp_tot,
            "kept_same_bank": sp_tot - sp_cross,
            "removed_cross_bank": sp_cross,
            "loss_share": float(sp_cross / sp_tot) if sp_tot > 0 else 0.0,
        }
        type_rows.append(
            {
                "scope": sp,
                "type_id": -1,
                "edge_type": "total_entity_edges",
                "v1_edges": sp_tot,
                "kept_same_bank": sp_tot - sp_cross,
                "removed_cross_bank": sp_cross,
                "loss_share": float(sp_cross / sp_tot) if sp_tot > 0 else 0.0,
            }
        )

    # 2. Per bank x per edge type (dst bank_id).
    bank_type_rows: list[dict[str, Any]] = []
    unique_banks = sorted(np.unique(bank_ids).tolist())
    for bid in unique_banks:
        b_sel = dst_banks == bid
        for t in [0, 1, 2, 3]:
            sel = b_sel & (e_types == t)
            tot = int(sel.sum())
            cr = int((sel & is_cross).sum())
            bank_type_rows.append(
                {
                    "bank_id": int(bid),
                    "type_id": t,
                    "edge_type": EDGE_TYPE_NAMES[t],
                    "v1_edges": tot,
                    "kept_same_bank": tot - cr,
                    "removed_cross_bank": cr,
                    "loss_share": float(cr / tot) if tot > 0 else 0.0,
                }
            )
        b_tot = int(b_sel.sum())
        b_cr = int((b_sel & is_cross).sum())
        bank_type_rows.append(
            {
                "bank_id": int(bid),
                "type_id": -1,
                "edge_type": "total_entity_edges",
                "v1_edges": b_tot,
                "kept_same_bank": b_tot - b_cr,
                "removed_cross_bank": b_cr,
                "loss_share": float(b_cr / b_tot) if b_tot > 0 else 0.0,
            }
        )

    overall = {
        "n_nodes": int(n),
        "v1_total_entity_edges": total_edges,
        "kept_same_bank_edges": total_edges - cross_edges,
        "removed_cross_bank_edges": cross_edges,
        "cross_bank_loss_share": float(cross_edges / total_edges) if total_edges > 0 else 0.0,
        "by_split": split_summary,
    }
    return pd.DataFrame(type_rows), pd.DataFrame(bank_type_rows), overall


def _array_dict_sha256(arr_dict: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for key in sorted(arr_dict.keys()):
        h.update(key.encode("utf-8"))
        h.update(np.ascontiguousarray(arr_dict[key]).tobytes())
    return h.hexdigest()


def run_p1_bank_split_and_graphs(save_outputs: bool = True) -> dict[str, Any]:
    """Build per-bank causal graphs from graph_v1.npz and emit complete P1 reports."""
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    fed_proc_dir = proc_dir / "v1_fed"
    fed_art_dir = resolve_path(cfg["paths"]["artifacts_dir"]) / "v1_fed"
    fed_rep_dir = resolve_path(cfg["paths"]["reports_dir"]) / "fed"

    meta = pd.read_parquet(proc_dir / "meta.parquet")
    y = np.load(proc_dir / "y.npy")
    g_v1 = np.load(proc_dir / "graph_v1.npz")
    nbr_v1 = g_v1["nbr"]
    etype_v1 = g_v1["etype"]
    mask_v1 = g_v1["mask"]
    log_dt_v1 = g_v1["log_dt"]

    clean_cols_needed = ["TransactionID"] + KEY_FEATURES_10
    clean_unscaled = pd.read_parquet(proc_dir / "clean_unscaled.parquet", columns=clean_cols_needed)
    assert meta["TransactionID"].equals(clean_unscaled["TransactionID"]), "meta and clean_unscaled misaligned"

    bank_ids = meta["bank_id"].to_numpy(dtype=np.int8)
    splits = meta["split"].to_numpy(dtype=str)
    dts = meta["TransactionDT"].to_numpy(dtype=np.int64)
    unique_banks = sorted(np.unique(bank_ids).tolist())

    print("P1 step 1/3: Computing cross-bank edge loss summary (by type, split, and bank)...", flush=True)
    loss_summary_df, loss_bank_type_df, edge_loss_overall = compute_edge_loss_tables(
        nbr_v1, etype_v1, mask_v1, bank_ids, splits
    )

    print("P1 step 2/3: Filtering graph_v1 into 5 per-bank causal graphs (order-preserving)...", flush=True)
    bank_graph_meta: dict[str, Any] = {}
    in_deg_v1 = mask_v1[:, 1:].sum(axis=1)
    in_deg_bank = np.zeros(len(meta), dtype=np.int32)

    if save_outputs:
        fed_proc_dir.mkdir(parents=True, exist_ok=True)
        fed_art_dir.mkdir(parents=True, exist_ok=True)
        fed_rep_dir.mkdir(parents=True, exist_ok=True)

    for bid in unique_banks:
        bg = filter_graph_for_bank(nbr_v1, etype_v1, mask_v1, log_dt_v1, bank_ids, bid)
        gids = bg["global_node_ids"]
        in_deg_bank[gids] = bg["mask"][:, 1:].sum(axis=1)

        # Inline strict sanity assertions on every generated bank graph.
        non_self = bg["mask"][:, 1:]
        dst_l, slot_c = np.nonzero(non_self)
        src_l = bg["nbr"][dst_l, 1 + slot_c]
        dst_g = gids[dst_l]
        src_g = gids[src_l]
        assert np.all(bank_ids[src_g] == bid) and np.all(bank_ids[dst_g] == bid)
        assert np.all(dts[src_g] < dts[dst_g])

        arr_hash = _array_dict_sha256(bg)
        file_hash = None
        if save_outputs:
            out_path = fed_proc_dir / f"graph_bank_{bid}.npz"
            np.savez(out_path, **bg)
            file_hash = hashlib.sha256(out_path.read_bytes()).hexdigest()

        bank_graph_meta[str(bid)] = {
            "bank_id": int(bid),
            "n_nodes": int(len(gids)),
            "entity_edges": int(non_self.sum()),
            "isolated_share_all": float((bg["mask"][:, 1:].sum(axis=1) == 0).mean()),
            "mean_in_degree_all": float(bg["mask"][:, 1:].sum(axis=1).mean()),
            "arrays_sha256": arr_hash,
            "file_sha256": file_hash,
        }

    print("P1 step 3/3: Computing per-bank/per-split fraud, isolation, feature means & flags...", flush=True)
    overall_split_rate = {
        sp: float(y[splits == sp].mean()) for sp in SPLITS_ORDER
    }

    split_rows: list[dict[str, Any]] = []
    feat_rows: list[dict[str, Any]] = []
    flags: list[dict[str, Any]] = []

    for sp in SPLITS_ORDER:
        sp_rate = overall_split_rate[sp]
        for bid in unique_banks:
            sel = (bank_ids == bid) & (splits == sp)
            rows_cnt = int(sel.sum())
            fraud_cnt = int(y[sel].sum())
            fraud_rate = float(fraud_cnt / rows_cnt) if rows_cnt > 0 else 0.0
            iso_v1 = float((in_deg_v1[sel] == 0).mean()) if rows_cnt > 0 else 0.0
            iso_bank = float((in_deg_bank[sel] == 0).mean()) if rows_cnt > 0 else 0.0

            split_rows.append(
                {
                    "split": sp,
                    "bank_id": int(bid),
                    "rows": rows_cnt,
                    "fraud_count": fraud_cnt,
                    "fraud_rate": fraud_rate,
                    "overall_split_fraud_rate": sp_rate,
                    "rate_diff_vs_overall": fraud_rate - sp_rate,
                    "isolated_share_v1": iso_v1,
                    "isolated_share_bank": iso_bank,
                    "mean_in_degree_v1": float(in_deg_v1[sel].mean()) if rows_cnt > 0 else 0.0,
                    "mean_in_degree_bank": float(in_deg_bank[sel].mean()) if rows_cnt > 0 else 0.0,
                }
            )

            frow: dict[str, Any] = {"split": sp, "bank_id": int(bid), "rows": rows_cnt}
            for col in KEY_FEATURES_10:
                frow[col] = float(clean_unscaled.loc[sel, col].mean())
            feat_rows.append(frow)

            if sp == "train" and fraud_cnt < 1000:
                flags.append(
                    {
                        "bank_id": int(bid),
                        "split": sp,
                        "flag": "low_train_fraud_count",
                        "value": fraud_cnt,
                        "threshold": 1000,
                    }
                )
            rel_diff = abs(fraud_rate - sp_rate) / max(sp_rate, 1e-12)
            if abs(fraud_rate - sp_rate) > 0.005 or rel_diff > 0.15:
                flags.append(
                    {
                        "bank_id": int(bid),
                        "split": sp,
                        "flag": "unusual_fraud_rate",
                        "value": fraud_rate,
                        "overall_split_rate": sp_rate,
                        "abs_diff": fraud_rate - sp_rate,
                        "rel_diff": rel_diff,
                    }
                )

    bank_split_df = pd.DataFrame(split_rows)
    bank_feat_df = pd.DataFrame(feat_rows)

    graph_v1_sha256 = hashlib.sha256((proc_dir / "graph_v1.npz").read_bytes()).hexdigest()
    p1_summary = {
        "source_graph_v1_file_sha256": graph_v1_sha256,
        "edge_loss_overall": edge_loss_overall,
        "key_features_10_source": "data/processed/clean_unscaled.parquet (unscaled raw/engineered means)",
        "key_features_10": KEY_FEATURES_10,
        "overall_split_fraud_rates": overall_split_rate,
        "flags": flags,
        "bank_graphs": bank_graph_meta,
    }

    if save_outputs:
        bank_split_df.to_csv(fed_rep_dir / "p1_bank_split_stats.csv", index=False)
        bank_feat_df.to_csv(fed_rep_dir / "p1_bank_feature_means.csv", index=False)
        loss_summary_df.to_csv(fed_rep_dir / "p1_edge_loss_summary.csv", index=False)
        loss_bank_type_df.to_csv(fed_rep_dir / "p1_edge_loss_by_bank_type.csv", index=False)
        (fed_rep_dir / "p1_summary.json").write_text(json.dumps(p1_summary, indent=2), encoding="utf-8")
        (fed_art_dir / "bank_graphs_meta.json").write_text(json.dumps(p1_summary, indent=2), encoding="utf-8")

    print("\n=== P1 Edge Loss Overall ===")
    print(json.dumps(edge_loss_overall, indent=2))
    print("\n=== P1 Edge Loss Summary (by type & split) ===")
    print(loss_summary_df.to_string(index=False))
    print("\n=== P1 Edge Loss by Bank x Edge Type ===")
    print(loss_bank_type_df.to_string(index=False))
    print("\n=== P1 Bank x Split Stats ===")
    print(bank_split_df.to_string(index=False))
    print("\n=== P1 Flags ===")
    print(json.dumps(flags, indent=2))
    return p1_summary


if __name__ == "__main__":
    run_p1_bank_split_and_graphs(save_outputs=True)
