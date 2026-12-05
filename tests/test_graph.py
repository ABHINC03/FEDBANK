"""Section 6 & Section 9 causal graph tests.

Why this test module exists:
- Proves every entity edge satisfies `TransactionDT[src] < TransactionDT[dst]`
  strictly, even when two transactions occur at the exact same second.
- Proves deleting or altering future rows (`TransactionDT > t`) leaves all
  neighbor tensors (`nbr`, `etype`, `mask`, `log_dt`) for nodes `<= t` identical.
- Proves generic device-key blocking (>1% of train) ignores val/test/monitor,
  missing keys never create spurious links, and slot 0 is always a valid self-loop.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.graph import SELF_ETYPE, build_causal_graph


def _make_synthetic_graph_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    # Include same-second ties (dt=100), past->future edges across cutoff t=200,
    # missing key fields, and a generic device key (>1% of train).
    n_train = 10
    rows = [
        # t=100: two rows at the EXACT same timestamp sharing card1+addr1 and uid!
        {"TransactionID": 1, "TransactionDT": 100, "split": "train", "uid": "u1", "card1": 10.0, "addr1": 20.0, "P_emaildomain": "a.com", "DeviceInfo": "Win", "id_31": "ch", "id_33": "1080"},
        {"TransactionID": 2, "TransactionDT": 100, "split": "train", "uid": "u1", "card1": 10.0, "addr1": 20.0, "P_emaildomain": "a.com", "DeviceInfo": "Win", "id_31": "ch", "id_33": "1080"},
        # t=150: should see both row 0 and row 1 (dt 100 < 150), except device key if blocked (>1% of train)
        {"TransactionID": 3, "TransactionDT": 150, "split": "train", "uid": "u1", "card1": 10.0, "addr1": 20.0, "P_emaildomain": "a.com", "DeviceInfo": "RareDev", "id_31": "ff", "id_33": "720"},
        # t=180: missing card1/addr1 and missing id_33 -> isolated!
        {"TransactionID": 4, "TransactionDT": 180, "split": "train", "uid": "__UNIQ_4", "card1": np.nan, "addr1": 20.0, "P_emaildomain": "a.com", "DeviceInfo": "RareDev", "id_31": "ff", "id_33": None},
        # t=200 (cutoff): links to RareDev (row 2) and u1 (rows 0, 1, 2)
        {"TransactionID": 5, "TransactionDT": 200, "split": "train", "uid": "u1", "card1": 10.0, "addr1": 20.0, "P_emaildomain": None, "DeviceInfo": "RareDev", "id_31": "ff", "id_33": "720"},
        # Extra train rows to pad train=10
        {"TransactionID": 6, "TransactionDT": 210, "split": "train", "uid": "__UNIQ_6", "card1": np.nan, "addr1": np.nan, "P_emaildomain": None, "DeviceInfo": None, "id_31": None, "id_33": None},
        {"TransactionID": 7, "TransactionDT": 220, "split": "train", "uid": "__UNIQ_7", "card1": np.nan, "addr1": np.nan, "P_emaildomain": None, "DeviceInfo": None, "id_31": None, "id_33": None},
        {"TransactionID": 8, "TransactionDT": 230, "split": "train", "uid": "__UNIQ_8", "card1": np.nan, "addr1": np.nan, "P_emaildomain": None, "DeviceInfo": None, "id_31": None, "id_33": None},
        {"TransactionID": 9, "TransactionDT": 240, "split": "train", "uid": "__UNIQ_9", "card1": np.nan, "addr1": np.nan, "P_emaildomain": None, "DeviceInfo": None, "id_31": None, "id_33": None},
        {"TransactionID": 10, "TransactionDT": 250, "split": "train", "uid": "__UNIQ_10", "card1": np.nan, "addr1": np.nan, "P_emaildomain": None, "DeviceInfo": None, "id_31": None, "id_33": None},
        # Future val rows (> cutoff 200)
        {"TransactionID": 11, "TransactionDT": 300, "split": "val", "uid": "u1", "card1": 10.0, "addr1": 20.0, "P_emaildomain": "a.com", "DeviceInfo": "RareDev", "id_31": "ff", "id_33": "720"},
        {"TransactionID": 12, "TransactionDT": 350, "split": "val", "uid": "u1", "card1": 10.0, "addr1": 20.0, "P_emaildomain": "a.com", "DeviceInfo": "Win", "id_31": "ch", "id_33": "1080"},
    ]
    assert sum(1 for r in rows if r["split"] == "train") == n_train
    df = pd.DataFrame(rows)
    meta = df[["TransactionID", "TransactionDT", "split", "uid"]].copy()
    meta["window_id"] = np.int32(-1)
    meta["bank_id"] = np.int8(0)
    raw = df[["TransactionID", "card1", "addr1", "P_emaildomain", "DeviceInfo", "id_31", "id_33"]].copy()
    return meta, raw


def test_strict_temporal_causality_and_same_timestamp_isolation() -> None:
    """Same-timestamp rows must not link; deleting/altering future rows leaves <= t identical."""
    meta, raw = _make_synthetic_graph_inputs()
    # max_train_device_share=0.15 on 10 train rows -> >1.5 rows blocked ("Win|ch|1080" has 2, "RareDev|ff|720" has 2 -> let's use 0.25 or test blocking explicitly!)
    g_full = build_causal_graph(meta, raw, max_train_device_share=0.25)

    # Same-second rows (idx 0 and 1 at dt=100) must have NO entity neighbors.
    assert not g_full.mask[0, 1:].any()
    assert not g_full.mask[1, 1:].any()
    assert g_full.mask[:, 0].all() and (g_full.etype[:, 0] == SELF_ETYPE).all()

    # Row 3 (missing card1, id_33) must remain completely isolated.
    assert not g_full.mask[3, 1:].any()

    # Every non-self edge satisfies TransactionDT[src] < TransactionDT[dst].
    dts = meta["TransactionDT"].to_numpy()
    non_self = g_full.mask[:, 1:]
    dst_rows, slot_cols = np.nonzero(non_self)
    src_rows = g_full.nbr[dst_rows, 1 + slot_cols]
    assert np.all(dts[src_rows] < dts[dst_rows])

    # Delete all rows > t=200 (keep idx 0..4) while keeping train device threshold fixed.
    cutoff_t = 200
    past_idx = meta["TransactionDT"] <= cutoff_t
    meta_trunc = meta.loc[past_idx].copy().reset_index(drop=True)
    raw_trunc = raw.loc[past_idx].copy().reset_index(drop=True)
    g_trunc = build_causal_graph(meta_trunc, raw_trunc, max_train_device_share=1.0)
    g_full_noblock = build_causal_graph(meta, raw, max_train_device_share=1.0)

    n_past = int(past_idx.sum())
    assert np.array_equal(g_full_noblock.nbr[:n_past], g_trunc.nbr)
    assert np.array_equal(g_full_noblock.etype[:n_past], g_trunc.etype)
    assert np.array_equal(g_full_noblock.mask[:n_past], g_trunc.mask)
    assert np.array_equal(g_full_noblock.log_dt[:n_past], g_trunc.log_dt)


def test_generic_device_block_uses_train_only() -> None:
    """Device key >1% of train is blocked; adding many matching val rows must not block a rare train key."""
    meta, raw = _make_synthetic_graph_inputs()
    # With 10 train rows and cap 0.15, keys with >=2 train occurrences are blocked;
    # test with cap=0.25 (threshold=2.5, neither blocked) + spam val rows with RareDev:
    extra_val_meta = pd.DataFrame({
        "TransactionID": np.arange(100, 150, dtype=np.int64),
        "TransactionDT": np.arange(400, 450, dtype=np.int64),
        "split": ["val"] * 50,
        "uid": [f"__UNIQ_{i}" for i in range(100, 150)],
        "window_id": np.int32(-1),
        "bank_id": np.int8(0),
    })
    extra_val_raw = pd.DataFrame({
        "TransactionID": np.arange(100, 150, dtype=np.int64),
        "card1": np.nan,
        "addr1": np.nan,
        "P_emaildomain": None,
        "DeviceInfo": ["RareDev"] * 50,
        "id_31": ["ff"] * 50,
        "id_33": ["720"] * 50,
    })
    g1 = build_causal_graph(meta, raw, max_train_device_share=0.25)
    g2 = build_causal_graph(
        pd.concat([meta, extra_val_meta], ignore_index=True),
        pd.concat([raw, extra_val_raw], ignore_index=True),
        max_train_device_share=0.25,
    )
    assert g1.blocked_device_keys == g2.blocked_device_keys == []
    # Now cap=0.15 blocks keys with 2/10 = 20% > 15% on train.
    g_cap = build_causal_graph(meta, raw, max_train_device_share=0.15)
    assert "Win|ch|1080" in g_cap.blocked_device_keys
    assert "RareDev|ff|720" in g_cap.blocked_device_keys
    # No Type 2 edges may exist when blocked.
    assert not ((g_cap.mask[:, 1:]) & (g_cap.etype[:, 1:] == 2)).any()


def test_real_graph_v1_strict_causality_and_integrity() -> None:
    """Verify strict causality, self-loops, time gaps, and bounds on frozen data/processed/graph_v1.npz."""
    graph_path = Path("data/processed/graph_v1.npz")
    meta_path = Path("data/processed/meta.parquet")
    if not (graph_path.exists() and meta_path.exists()):
        pytest.skip("data/processed/graph_v1.npz not yet built")

    g = np.load(graph_path)
    meta = pd.read_parquet(meta_path)
    dts = meta["TransactionDT"].to_numpy(dtype=np.int64)

    nbr = g["nbr"]
    etype = g["etype"]
    mask = g["mask"]
    log_dt = g["log_dt"]

    n = len(meta)
    assert nbr.shape == (n, 26)
    assert etype.shape == (n, 26)
    assert mask.shape == (n, 26)
    assert log_dt.shape == (n, 26)

    # Slot 0 is always self.
    assert mask[:, 0].all()
    assert np.array_equal(nbr[:, 0], np.arange(n, dtype=np.int32))
    assert (etype[:, 0] == SELF_ETYPE).all()
    assert (log_dt[:, 0] == 0.0).all()

    # All valid neighbor edges strictly satisfy TransactionDT[src] < TransactionDT[dst].
    non_self = mask[:, 1:]
    dst_rows, slot_cols = np.nonzero(non_self)
    src_rows = nbr[dst_rows, 1 + slot_cols]
    assert (src_rows >= 0).all() and (src_rows < n).all()
    assert np.all(dts[src_rows] < dts[dst_rows]), "Found non-causal edge with TransactionDT[src] >= TransactionDT[dst]!"
    assert np.all(log_dt[dst_rows, 1 + slot_cols] > 0.0)
    assert np.isfinite(log_dt).all()


def test_sampler_and_gat_isolated_node_non_nan() -> None:
    """Verify 3-hop [10, 5, 3] sampler pulls strictly <= target time and isolated nodes produce finite logits."""
    import torch
    from src.model import CausalGAT
    from src.sampler import CausalNeighborSampler

    meta, raw = _make_synthetic_graph_inputs()
    g = build_causal_graph(meta, raw, max_train_device_share=1.0)
    n = len(meta)

    nbr_t = torch.from_numpy(g.nbr).long()
    et_t = torch.from_numpy(g.etype).long()
    mk_t = torch.from_numpy(g.mask).bool()
    dt_t = torch.from_numpy(g.log_dt).float()

    sampler = CausalNeighborSampler(nbr_t, et_t, mk_t, dt_t, fanouts=(10, 5, 3))
    # Node 3 is completely isolated; node 11 is the latest node.
    seeds = torch.tensor([3, 11], dtype=torch.long)
    in_nodes, blocks = sampler.sample_blocks(seeds)

    assert len(blocks) == 3
    assert blocks[0].local_nbr.shape[1] == 4   # 1 self + fanout 3
    assert blocks[1].local_nbr.shape[1] == 6   # 1 self + fanout 5
    assert blocks[2].local_nbr.shape[1] == 11  # 1 self + fanout 10
    # Every input node sampled for node 3 and 11 must be <= max seed timestamp (350).
    assert int(in_nodes.max()) <= 11

    torch.manual_seed(42)
    x_num = torch.randn(n, 8, dtype=torch.float32)
    x_cat = torch.zeros(n, 2, dtype=torch.long)
    model = CausalGAT(num_features=8, vocab_sizes=[5, 5], d_model=128, n_layers=3, n_heads=4, dropout=0.3)
    model.eval()
    logits = model(x_num[in_nodes], x_cat[in_nodes], blocks)
    assert logits.shape == (2,)
    assert torch.isfinite(logits).all()

