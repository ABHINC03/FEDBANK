"""Phase 2 P1 tests for per-bank causal graph partitioning.

Why this test module exists:
- Verifies that filtering `graph_v1` per bank removes every cross-bank edge,
  preserves strict causality (`TransactionDT[src] < TransactionDT[dst]`), and
  retains permanent slot-0 self-loops with bank-local indices.
- Explicitly verifies that each per-bank graph equals the `v1` graph filtered
  to that bank's nodes, with identical neighbor slot ordering, edge types,
  masks, and `log_dt` values.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pathlib import Path

from src.fed_bank_graph import compute_edge_loss_tables, filter_graph_for_bank
from src.graph import SELF_ETYPE


def test_filter_graph_for_bank_synthetic_order_and_causality() -> None:
    """Synthetic graph with cross-bank edges verifies filtering, order preservation, and loss counts."""
    # 6 nodes across banks 0 and 1, strictly increasing TransactionDT.
    dts = np.array([10, 20, 30, 40, 50, 60], dtype=np.int64)
    bank_ids = np.array([0, 1, 0, 1, 0, 1], dtype=np.int8)
    splits = np.array(["train", "train", "train", "val", "val", "val"])

    k = 6
    nbr = np.zeros((6, k), dtype=np.int32)
    etype = np.zeros((6, k), dtype=np.int8)
    mask = np.zeros((6, k), dtype=bool)
    log_dt = np.zeros((6, k), dtype=np.float32)

    nbr[:, 0] = np.arange(6, dtype=np.int32)
    etype[:, 0] = SELF_ETYPE
    mask[:, 0] = True

    # Node 4 (bank 0, dt=50) has mixed neighbors in specific most-recent-first order:
    # slot 1: node 3 (bank 1, cross, t=1), slot 2: node 2 (bank 0, same, t=0),
    # slot 3: node 1 (bank 1, cross, t=3), slot 4: node 0 (bank 0, same, t=3)
    nbr[4, 1:5] = [3, 2, 1, 0]
    etype[4, 1:5] = [1, 0, 3, 3]
    mask[4, 1:5] = True
    log_dt[4, 1:5] = np.log1p(50 - np.array([40, 30, 20, 10], dtype=np.float32))

    # Node 5 (bank 1, dt=60) has: node 4 (cross, t=0), node 3 (same, t=1), node 1 (same, t=2)
    nbr[5, 1:4] = [4, 3, 1]
    etype[5, 1:4] = [0, 1, 2]
    mask[5, 1:4] = True
    log_dt[5, 1:4] = np.log1p(60 - np.array([50, 40, 20], dtype=np.float32))

    # Check bank 0 graph: global nodes [0, 2, 4] -> local [0, 1, 2].
    bg0 = filter_graph_for_bank(nbr, etype, mask, log_dt, bank_ids, bank_id=0)
    assert np.array_equal(bg0["global_node_ids"], np.array([0, 2, 4], dtype=np.int32))
    # Node 4 (local idx 2) must keep [self=2, node2=local1 (t=0), node0=local0 (t=3)] in exact order.
    assert bg0["mask"][2, :3].all() and not bg0["mask"][2, 3:].any()
    assert np.array_equal(bg0["nbr"][2, :3], np.array([2, 1, 0], dtype=np.int32))
    assert np.array_equal(bg0["etype"][2, :3], np.array([SELF_ETYPE, 0, 3], dtype=np.int8))
    assert np.allclose(bg0["log_dt"][2, :3], np.array([0.0, np.log1p(20.0), np.log1p(40.0)], dtype=np.float32))

    # Check bank 1 graph: global nodes [1, 3, 5] -> local [0, 1, 2].
    bg1 = filter_graph_for_bank(nbr, etype, mask, log_dt, bank_ids, bank_id=1)
    assert np.array_equal(bg1["global_node_ids"], np.array([1, 3, 5], dtype=np.int32))
    assert bg1["mask"][2, :3].all() and not bg1["mask"][2, 3:].any()
    assert np.array_equal(bg1["nbr"][2, :3], np.array([2, 1, 0], dtype=np.int32))
    assert np.array_equal(bg1["etype"][2, :3], np.array([SELF_ETYPE, 1, 2], dtype=np.int8))
    assert np.allclose(bg1["log_dt"][2, :3], np.array([0.0, np.log1p(20.0), np.log1p(40.0)], dtype=np.float32))

    # Verify edge loss table counts: 7 total entity edges, 3 cross-bank (node4<-3, node4<-1, node5<-4).
    loss_sum, loss_bt, overall = compute_edge_loss_tables(nbr, etype, mask, bank_ids, splits)
    assert overall["v1_total_entity_edges"] == 7
    assert overall["removed_cross_bank_edges"] == 3
    assert overall["kept_same_bank_edges"] == 4
    b0_tot = loss_bt[(loss_bt["bank_id"] == 0) & (loss_bt["type_id"] == -1)].iloc[0]
    assert int(b0_tot["v1_edges"]) == 4 and int(b0_tot["removed_cross_bank"]) == 2
    b1_tot = loss_bt[(loss_bt["bank_id"] == 1) & (loss_bt["type_id"] == -1)].iloc[0]
    assert int(b1_tot["v1_edges"]) == 3 and int(b1_tot["removed_cross_bank"]) == 1

    # Strict causality check on both bank graphs.
    for bg in (bg0, bg1):
        gids = bg["global_node_ids"]
        dst_l, slot_c = np.nonzero(bg["mask"][:, 1:])
        src_l = bg["nbr"][dst_l, 1 + slot_c]
        assert np.all(dts[gids[src_l]] < dts[gids[dst_l]])


def test_real_per_bank_graphs_match_filtered_v1_exact_order_and_causality() -> None:
    """Every exported per-bank graph must equal graph_v1 filtered to that bank, with identical neighbor order."""
    proc_dir = Path("data/processed")
    fed_dir = proc_dir / "v1_fed"
    needed = [proc_dir / "graph_v1.npz", proc_dir / "meta.parquet"] + [
        fed_dir / f"graph_bank_{b}.npz" for b in range(5)
    ]
    if not all(p.exists() for p in needed):
        pytest.skip("Per-bank graphs not yet built (run python -m src.fed_bank_graph)")

    meta = pd.read_parquet(proc_dir / "meta.parquet")
    bank_ids = meta["bank_id"].to_numpy(dtype=np.int8)
    dts = meta["TransactionDT"].to_numpy(dtype=np.int64)

    g_v1 = np.load(proc_dir / "graph_v1.npz")
    nbr_v1 = g_v1["nbr"]
    et_v1 = g_v1["etype"]
    mk_v1 = g_v1["mask"]
    dt_v1 = g_v1["log_dt"]

    total_nodes_seen = 0
    for b in range(5):
        bg = np.load(fed_dir / f"graph_bank_{b}.npz")
        gids = bg["global_node_ids"]
        nbr_b = bg["nbr"]
        et_b = bg["etype"]
        mk_b = bg["mask"]
        dt_b = bg["log_dt"]

        expected_gids = np.flatnonzero(bank_ids == b).astype(np.int32)
        assert np.array_equal(gids, expected_gids), f"Bank {b}: global_node_ids mismatch"
        n_b = len(gids)
        total_nodes_seen += n_b

        assert nbr_b.shape == (n_b, 26)
        assert et_b.shape == (n_b, 26)
        assert mk_b.shape == (n_b, 26)
        assert dt_b.shape == (n_b, 26)

        # Slot 0 is always self-loop.
        assert mk_b[:, 0].all()
        assert np.array_equal(nbr_b[:, 0], np.arange(n_b, dtype=np.int32))
        assert (et_b[:, 0] == SELF_ETYPE).all()
        assert (dt_b[:, 0] == 0.0).all()

        # Vectorized check 1: no cross-bank edges and strict causality.
        dst_l, slot_c = np.nonzero(mk_b[:, 1:])
        src_l = nbr_b[dst_l, 1 + slot_c]
        assert (src_l >= 0).all() and (src_l < n_b).all()
        dst_g = gids[dst_l]
        src_g = gids[src_l]
        assert np.all(bank_ids[src_g] == b), f"Bank {b}: found cross-bank source node"
        assert np.all(bank_ids[dst_g] == b), f"Bank {b}: found cross-bank dst node"
        assert np.all(dts[src_g] < dts[dst_g]), f"Bank {b}: found non-causal edge"

        # Vectorized check 2: exact equality with graph_v1 filtered to bank b, identical neighbor order.
        v1_nbr_sub = nbr_v1[gids]
        v1_et_sub = et_v1[gids]
        v1_mk_sub = mk_v1[gids]
        v1_dt_sub = dt_v1[gids]
        keep_mask = v1_mk_sub & (bank_ids[v1_nbr_sub] == b)
        order = np.argsort(~keep_mask, axis=1, kind="stable")
        rows = np.arange(n_b)[:, None]

        exp_nbr_g = v1_nbr_sub[rows, order]
        exp_et = v1_et_sub[rows, order]
        exp_mk = keep_mask[rows, order]
        exp_dt = v1_dt_sub[rows, order]
        exp_et[~exp_mk] = 0
        exp_dt[~exp_mk] = 0.0

        actual_nbr_g = gids[nbr_b]
        assert np.array_equal(mk_b, exp_mk), f"Bank {b}: mask mismatch vs filtered v1"
        assert np.array_equal(actual_nbr_g[mk_b], exp_nbr_g[exp_mk]), f"Bank {b}: neighbor order mismatch vs filtered v1"
        assert np.array_equal(et_b, exp_et), f"Bank {b}: etype mismatch vs filtered v1"
        assert np.array_equal(dt_b, exp_dt), f"Bank {b}: log_dt mismatch vs filtered v1"

    assert total_nodes_seen == len(meta)
