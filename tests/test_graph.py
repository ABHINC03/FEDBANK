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
    """Verify 3-hop [10, 5, 3] sampler pulls no node later than an early seed and keeps isolated nodes finite."""
    import torch
    from src.model import CausalGAT
    from src.sampler import CausalNeighborSampler

    meta, raw = _make_synthetic_graph_inputs()
    g = build_causal_graph(meta, raw, max_train_device_share=1.0)
    dts = meta["TransactionDT"].to_numpy()
    n = len(meta)

    nbr_t = torch.from_numpy(g.nbr).long()
    et_t = torch.from_numpy(g.etype).long()
    mk_t = torch.from_numpy(g.mask).bool()
    dt_t = torch.from_numpy(g.log_dt).float()

    sampler = CausalNeighborSampler(nbr_t, et_t, mk_t, dt_t, fanouts=(10, 5, 3))

    # Isolated node 3 (dt=180): must sample only itself.
    iso_seed = torch.tensor([3], dtype=torch.long)
    in_iso, blocks_iso = sampler.sample_blocks(iso_seed)
    assert torch.equal(in_iso, iso_seed)
    assert len(blocks_iso) == 3

    # Early non-isolated node 4 (dt=200 < max dt=350, future nodes 5..11 follow):
    # must pull >1 input node and NEVER sample any node later than node 4.
    early_idx = 4
    early_seed = torch.tensor([early_idx], dtype=torch.long)
    in_early, blocks_early = sampler.sample_blocks(early_seed)
    assert len(blocks_early) == 3
    assert blocks_early[0].local_nbr.shape[1] == 4   # 1 self + fanout 3
    assert blocks_early[1].local_nbr.shape[1] == 6   # 1 self + fanout 5
    assert blocks_early[2].local_nbr.shape[1] == 11  # 1 self + fanout 10

    in_early_np = in_early.numpy()
    assert len(in_early_np) > 1, "Expected early connected seed to sample at least one prior neighbor"
    assert np.all(dts[in_early_np] <= dts[early_idx]), "Sampler pulled a node later than the seed timestamp"
    non_seed = in_early_np[in_early_np != early_idx]
    assert len(non_seed) >= 1
    assert np.all(dts[non_seed] < dts[early_idx])

    torch.manual_seed(42)
    x_num = torch.randn(n, 8, dtype=torch.float32)
    x_cat = torch.zeros(n, 2, dtype=torch.long)
    model = CausalGAT(num_features=8, vocab_sizes=[5, 5], d_model=128, n_layers=3, n_heads=4, dropout=0.3)
    model.eval()
    with torch.no_grad():
        logits_iso = model(x_num[in_iso], x_cat[in_iso], blocks_iso)
        logits_early = model(x_num[in_early], x_cat[in_early], blocks_early)
    assert logits_iso.shape == (1,) and torch.isfinite(logits_iso).all()
    assert logits_early.shape == (1,) and torch.isfinite(logits_early).all()


def test_gat_model_level_causality_future_features() -> None:
    """Changing numeric/categorical features of rows > t must leave GAT logits (eval mode) <= t identical."""
    import torch
    from src.model import CausalGAT
    from src.sampler import CausalNeighborSampler

    meta, raw = _make_synthetic_graph_inputs()
    g = build_causal_graph(meta, raw, max_train_device_share=1.0)
    dts = meta["TransactionDT"].to_numpy()
    n = len(meta)
    cutoff_t = 200
    past_seeds = torch.from_numpy(np.flatnonzero(dts <= cutoff_t)).long()
    future_mask = torch.from_numpy(dts > cutoff_t)
    assert future_mask.any() and len(past_seeds) >= 5

    sampler = CausalNeighborSampler(
        torch.from_numpy(g.nbr).long(),
        torch.from_numpy(g.etype).long(),
        torch.from_numpy(g.mask).bool(),
        torch.from_numpy(g.log_dt).float(),
        fanouts=(10, 5, 3),
    )

    torch.manual_seed(42)
    x_num = torch.randn(n, 8, dtype=torch.float32)
    x_cat = torch.randint(0, 5, (n, 2), dtype=torch.long)
    model = CausalGAT(num_features=8, vocab_sizes=[5, 5], d_model=128, n_layers=3, n_heads=4, dropout=0.3)
    model.eval()

    with torch.no_grad():
        in_orig, blocks_orig = sampler.sample_blocks(past_seeds)
        assert np.all(dts[in_orig.numpy()] <= cutoff_t)
        logits_orig = model(x_num[in_orig], x_cat[in_orig], blocks_orig)

        # Corrupt ALL features of rows strictly after cutoff_t.
        x_num_fut = x_num.clone()
        x_cat_fut = x_cat.clone()
        x_num_fut[future_mask] = x_num_fut[future_mask] * -10.0 + 999.0
        x_cat_fut[future_mask] = (x_cat_fut[future_mask] + 2) % 5

        in_mut, blocks_mut = sampler.sample_blocks(past_seeds)
        logits_mut = model(x_num_fut[in_mut], x_cat_fut[in_mut], blocks_mut)

        # Negative control: mutating past seeds themselves MUST alter logits.
        x_num_past = x_num.clone()
        x_num_past[past_seeds] += 10.0
        logits_past_mut = model(x_num_past[in_orig], x_cat[in_orig], blocks_orig)

    assert torch.equal(in_orig, in_mut)
    assert torch.equal(logits_orig, logits_mut)
    assert not torch.equal(logits_orig, logits_past_mut)


def test_real_graph_v1_sampler_and_gat_causality() -> None:
    """On frozen v1 + graph_v1.npz, early sampler seeds and CausalGAT eval logits ignore rows > t."""
    import json
    import torch
    from src.model import CausalGAT
    from src.sampler import CausalNeighborSampler

    proc_dir = Path("data/processed")
    art_dir = Path("artifacts")
    needed = [
        proc_dir / "graph_v1.npz",
        proc_dir / "meta.parquet",
        proc_dir / "X_num.npy",
        proc_dir / "X_cat.npy",
        art_dir / "features.json",
        art_dir / "vocab.json",
    ]
    if not all(p.exists() for p in needed):
        pytest.skip("Frozen v1 / graph_v1 artifacts not present")

    g = np.load(proc_dir / "graph_v1.npz")
    meta = pd.read_parquet(proc_dir / "meta.parquet")
    X_num = np.load(proc_dir / "X_num.npy")
    X_cat = np.load(proc_dir / "X_cat.npy")
    feat_info = json.loads((art_dir / "features.json").read_text(encoding="utf-8"))
    vocab_info = json.loads((art_dir / "vocab.json").read_text(encoding="utf-8"))
    vocab_sizes = [vocab_info["vocab_sizes"][c] for c in feat_info["cat_features"]]

    dts = meta["TransactionDT"].to_numpy(dtype=np.int64)
    # Pick a cutoff well before the end of train so hundreds of thousands of future rows follow.
    cutoff_t = int(dts[150000])
    past_connected = np.flatnonzero((dts <= cutoff_t) & g["mask"][:, 1])
    assert len(past_connected) >= 64
    seeds_np = past_connected[-64:]  # Latest 64 connected nodes <= cutoff_t (adjacent to future boundary)
    seeds = torch.from_numpy(seeds_np).long()
    future_mask = torch.from_numpy(dts > cutoff_t)
    assert future_mask.sum() > 400000

    sampler = CausalNeighborSampler(
        torch.from_numpy(np.ascontiguousarray(g["nbr"], dtype=np.int64)),
        torch.from_numpy(np.ascontiguousarray(g["etype"], dtype=np.int64)),
        torch.from_numpy(np.ascontiguousarray(g["mask"], dtype=bool)),
        torch.from_numpy(np.ascontiguousarray(g["log_dt"], dtype=np.float32)),
        fanouts=(10, 5, 3),
    )

    torch.manual_seed(42)
    gat = CausalGAT(
        num_features=X_num.shape[1],
        vocab_sizes=vocab_sizes,
        d_model=128,
        n_layers=3,
        n_heads=4,
        n_etypes=5,
        dropout=0.3,
    )
    ckpt_path = art_dir / "checkpoints" / "gat_seed42.pt"
    if ckpt_path.exists():
        gat.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    gat.eval()

    x_num_t = torch.from_numpy(np.ascontiguousarray(X_num, dtype=np.float32))
    x_cat_t = torch.from_numpy(np.ascontiguousarray(X_cat, dtype=np.int64))

    with torch.no_grad():
        in_nodes, blocks = sampler.sample_blocks(seeds)
        in_np = in_nodes.numpy()
        assert len(in_np) > len(seeds_np), "Expected multi-hop sampling to pull prior neighbors"
        assert np.all(dts[in_np] <= cutoff_t), "Sampler pulled real graph_v1 node later than cutoff_t"
        logits_orig = gat(x_num_t[in_nodes], x_cat_t[in_nodes], blocks)

        # Corrupt ALL features of future rows (> cutoff_t).
        x_num_mut = x_num_t.clone()
        x_cat_mut = x_cat_t.clone()
        x_num_mut[future_mask] = 999.0
        x_cat_mut[future_mask] = 1
        in_nodes_mut, blocks_mut = sampler.sample_blocks(seeds)
        logits_mut = gat(x_num_mut[in_nodes_mut], x_cat_mut[in_nodes_mut], blocks_mut)

        # Negative control: altering target nodes themselves changes logits.
        x_num_past = x_num_t.clone()
        x_num_past[seeds] += 5.0
        logits_past_mut = gat(x_num_past[in_nodes], x_cat_t[in_nodes], blocks)

    assert torch.isfinite(logits_orig).all()
    assert torch.equal(in_nodes, in_nodes_mut)
    assert torch.equal(logits_orig, logits_mut)
    assert not torch.equal(logits_orig, logits_past_mut)


