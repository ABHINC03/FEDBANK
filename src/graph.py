"""Causal entity graph construction and train-only structural/homophily analysis.

Why this module exists:
- Replaces the old bidirectional similarity/cluster/anomaly graph (which leaked
  future edges and relied on non-guaranteed V140/V261 features) with a strictly
  causal entity graph where every edge satisfies `TransactionDT[src] < TransactionDT[dst]`.
- Queries before committing each identical-timestamp batch so same-second rows
  cannot link to each other.
- Ignores missing keys and blocks generic device combinations covering >1% of
  train (computed strictly on train) to prevent noisy super-hubs.
- Always reserves slot 0 as a self-loop (`etype=4`, `mask=True`, `log_dt=0`) so
  isolated nodes never produce NaN in attention softmax.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.io import load_config, resolve_path
from src.metrics import evaluate_binary_predictions


EDGE_TYPE_NAMES = {
    0: "uid",
    1: "card1_addr1",
    2: "device_id31_id33",
    3: "pemail_addr1_card1",
    4: "self",
}

MAX_INCOMING_BY_TYPE = {
    0: 10,
    1: 5,
    2: 5,
    3: 5,
}

SELF_ETYPE = 4
K_MAX_SLOTS = 1 + sum(MAX_INCOMING_BY_TYPE.values())  # 1 self + 25 incoming = 26


@dataclass
class CausalGraphData:
    """Fixed-width causal neighbor tensors aligned 1-to-1 with dataset nodes."""

    nbr: np.ndarray          # [N, K] int32 neighbor node indices
    etype: np.ndarray        # [N, K] int8 edge type (0..3 entity, 4=self)
    mask: np.ndarray         # [N, K] bool valid slot mask
    log_dt: np.ndarray       # [N, K] float32 log1p(TransactionDT[dst] - TransactionDT[src])
    active_types: tuple[int, ...] = (0, 1, 2, 3)
    blocked_device_keys: list[str] = field(default_factory=list)


def _format_num_code(val: Any) -> str | None:
    if val is None or pd.isna(val):
        return None
    fval = float(val)
    if np.isnan(fval):
        return None
    return str(int(fval)) if fval.is_integer() else f"{fval:.6g}"


def _build_edge_keys(
    meta_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    max_train_device_share: float = 0.01,
) -> tuple[dict[int, list[str | None]], list[str]]:
    """Build per-row entity keys for types 0..3; return (keys_by_type, blocked_device_keys)."""
    n = len(meta_df)
    assert len(raw_df) == n
    assert meta_df["TransactionID"].equals(raw_df["TransactionID"]), (
        "meta_df and raw_df must share identical TransactionID row alignment"
    )

    uid_vals = meta_df["uid"].astype(object).where(meta_df["uid"].notna(), None).tolist()
    c1_vals = raw_df["card1"].to_numpy(dtype=np.float64)
    a1_vals = raw_df["addr1"].to_numpy(dtype=np.float64)
    pemail_vals = raw_df["P_emaildomain"].astype(object).where(raw_df["P_emaildomain"].notna(), None).tolist()
    dev_vals = raw_df["DeviceInfo"].astype(object).where(raw_df["DeviceInfo"].notna(), None).tolist()
    id31_vals = raw_df["id_31"].astype(object).where(raw_df["id_31"].notna(), None).tolist()
    id33_vals = raw_df["id_33"].astype(object).where(raw_df["id_33"].notna(), None).tolist()

    k0: list[str | None] = [None] * n
    k1: list[str | None] = [None] * n
    k2_raw: list[str | None] = [None] * n
    k3: list[str | None] = [None] * n

    for i in range(n):
        u = uid_vals[i]
        if u is not None and not str(u).startswith("__UNIQ_"):
            k0[i] = str(u)

        c1_ok = not np.isnan(c1_vals[i])
        a1_ok = not np.isnan(a1_vals[i])
        if c1_ok and a1_ok:
            c1_s = str(int(c1_vals[i])) if c1_vals[i].is_integer() else f"{c1_vals[i]:.6g}"
            a1_s = str(int(a1_vals[i])) if a1_vals[i].is_integer() else f"{a1_vals[i]:.6g}"
            k1[i] = f"{c1_s}|{a1_s}"
            pm = pemail_vals[i]
            if pm is not None:
                k3[i] = f"{pm}|{a1_s}|{c1_s}"

        dv, i31, i33 = dev_vals[i], id31_vals[i], id33_vals[i]
        if dv is not None and i31 is not None and i33 is not None:
            k2_raw[i] = f"{dv}|{i31}|{i33}"

    # Fit generic device-key cap strictly on train split (never val/test/monitor).
    train_mask = (meta_df["split"] == "train").to_numpy()
    n_train = int(train_mask.sum())
    dev_counts: Counter[str] = Counter()
    for i in np.flatnonzero(train_mask):
        if k2_raw[i] is not None:
            dev_counts[k2_raw[i]] += 1

    threshold = max_train_device_share * max(n_train, 1)
    blocked = sorted([k for k, cnt in dev_counts.items() if cnt > threshold])
    blocked_set = set(blocked)
    k2: list[str | None] = [None if (k is None or k in blocked_set) else k for k in k2_raw]

    return {0: k0, 1: k1, 2: k2, 3: k3}, blocked


def build_causal_graph(
    meta_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    max_train_device_share: float = 0.01,
    active_types: tuple[int, ...] = (0, 1, 2, 3),
) -> CausalGraphData:
    """Build fixed-size causal neighbor tensors [N, K] with strictly earlier incoming edges."""
    dts = meta_df["TransactionDT"].to_numpy(dtype=np.int64)
    assert np.all(dts[:-1] <= dts[1:]), "meta_df must be sorted non-decreasing by TransactionDT"

    n = len(meta_df)
    keys_by_type, blocked_device_keys = _build_edge_keys(
        meta_df, raw_df, max_train_device_share=max_train_device_share
    )

    nbr = np.zeros((n, K_MAX_SLOTS), dtype=np.int32)
    etype = np.zeros((n, K_MAX_SLOTS), dtype=np.int8)
    mask = np.zeros((n, K_MAX_SLOTS), dtype=bool)
    log_dt = np.zeros((n, K_MAX_SLOTS), dtype=np.float32)

    # Slot 0 is always a self-loop so isolated nodes never produce NaN attention weights.
    nbr[:, 0] = np.arange(n, dtype=np.int32)
    etype[:, 0] = SELF_ETYPE
    mask[:, 0] = True
    log_dt[:, 0] = 0.0

    buffers: dict[int, dict[str, deque[int]]] = {
        t: defaultdict(lambda maxlen=MAX_INCOMING_BY_TYPE[t]: deque(maxlen=maxlen))
        for t in active_types
    }

    # Process in equal-TransactionDT batches: query all rows in batch before committing any,
    # guaranteeing TransactionDT[src] < TransactionDT[dst] strictly for every edge.
    idx = 0
    while idx < n:
        cur_dt = dts[idx]
        end = idx + 1
        while end < n and dts[end] == cur_dt:
            end += 1

        # 1. Query earlier neighbors (< cur_dt) for every node in [idx:end].
        for i in range(idx, end):
            candidates: list[tuple[int, int, int]] = []  # (src_dt, src_idx, edge_type)
            for t in active_types:
                key = keys_by_type[t][i]
                if key is None:
                    continue
                hist = buffers[t].get(key)
                if not hist:
                    continue
                for src in hist:
                    candidates.append((int(dts[src]), src, t))

            if candidates:
                # Most recent first (largest src_dt, tie-broken by largest src_idx, then type).
                candidates.sort(key=lambda x: (x[0], x[1], -x[2]), reverse=True)
                m = min(len(candidates), K_MAX_SLOTS - 1)
                for slot_offset in range(m):
                    src_dt, src_idx, t = candidates[slot_offset]
                    col = 1 + slot_offset
                    nbr[i, col] = src_idx
                    etype[i, col] = t
                    mask[i, col] = True
                    log_dt[i, col] = np.float32(np.log1p(cur_dt - src_dt))

        # 2. Commit all rows in [idx:end] after querying so same-timestamp edges are impossible.
        for i in range(idx, end):
            for t in active_types:
                key = keys_by_type[t][i]
                if key is not None:
                    buffers[t][key].append(i)

        idx = end

    return CausalGraphData(
        nbr=nbr,
        etype=etype,
        mask=mask,
        log_dt=log_dt,
        active_types=tuple(active_types),
        blocked_device_keys=blocked_device_keys,
    )


def filter_graph_edge_types(graph: CausalGraphData, keep_types: tuple[int, ...]) -> CausalGraphData:
    """Return a copy of CausalGraphData keeping only self slot + selected edge types."""
    keep_set = list(set(keep_types) | {SELF_ETYPE})
    keep_mask = graph.mask & np.isin(graph.etype, keep_set)

    # Vectorized left-compaction: valid slots sort ahead of invalid slots stably.
    n, k = graph.nbr.shape
    order = np.argsort(~keep_mask, axis=1, kind="stable")
    rows = np.arange(n)[:, None]

    nbr_out = graph.nbr[rows, order]
    etype_out = graph.etype[rows, order]
    mask_out = keep_mask[rows, order]
    log_dt_out = graph.log_dt[rows, order]

    nbr_out[~mask_out] = 0
    etype_out[~mask_out] = 0
    log_dt_out[~mask_out] = 0.0

    return CausalGraphData(
        nbr=nbr_out,
        etype=etype_out,
        mask=mask_out,
        log_dt=log_dt_out,
        active_types=tuple(sorted(set(keep_types))),
        blocked_device_keys=list(graph.blocked_device_keys),
    )


def compute_train_graph_stats(
    graph: CausalGraphData,
    y: np.ndarray,
    split: pd.Series | np.ndarray,
) -> dict[str, Any]:
    """Compute edges per type, isolated node share, and fraud homophily strictly on train."""
    tr_mask = np.asarray(split == "train")
    tr_nodes = np.flatnonzero(tr_mask)
    n_tr = len(tr_nodes)

    sub_mask = graph.mask[tr_nodes, 1:]
    sub_nbr = graph.nbr[tr_nodes, 1:]
    sub_etype = graph.etype[tr_nodes, 1:]

    in_deg = sub_mask.sum(axis=1)
    isolated_share = float((in_deg == 0).mean())
    base_fraud_rate = float(y[tr_nodes].mean())

    per_type: dict[str, Any] = {}
    all_src_y: list[np.ndarray] = []
    all_dst_y: list[np.ndarray] = []

    for t in (0, 1, 2, 3):
        t_mask = sub_mask & (sub_etype == t)
        n_edges = int(t_mask.sum())
        if n_edges == 0:
            per_type[EDGE_TYPE_NAMES[t]] = {
                "type_id": t,
                "edges": 0,
                "nodes_with_edge_share": 0.0,
                "edge_homophily": None,
                "p_src_fraud_given_dst_fraud": None,
                "fraud_lift_vs_base": None,
            }
            continue

        dst_rows, slot_cols = np.nonzero(t_mask)
        dst_global = tr_nodes[dst_rows]
        src_global = sub_nbr[dst_rows, slot_cols]
        y_src = y[src_global]
        y_dst = y[dst_global]
        all_src_y.append(y_src)
        all_dst_y.append(y_dst)

        fraud_dst = y_dst == 1
        p_src_given_fraud_dst = float(y_src[fraud_dst].mean()) if fraud_dst.any() else 0.0
        per_type[EDGE_TYPE_NAMES[t]] = {
            "type_id": t,
            "edges": n_edges,
            "nodes_with_edge_share": float((t_mask.any(axis=1)).mean()),
            "edge_homophily": float((y_src == y_dst).mean()),
            "p_src_fraud_given_dst_fraud": p_src_given_fraud_dst,
            "fraud_lift_vs_base": float(p_src_given_fraud_dst / max(base_fraud_rate, 1e-12)),
        }

    if all_src_y:
        ys = np.concatenate(all_src_y)
        yd = np.concatenate(all_dst_y)
        overall_homophily = float((ys == yd).mean())
        fraud_d = yd == 1
        overall_p_src_fraud = float(ys[fraud_d].mean()) if fraud_d.any() else 0.0
        overall_lift = float(overall_p_src_fraud / max(base_fraud_rate, 1e-12))
    else:
        overall_homophily = 0.0
        overall_p_src_fraud = 0.0
        overall_lift = 0.0

    return {
        "n_train_nodes": n_tr,
        "train_base_fraud_rate": base_fraud_rate,
        "total_entity_edges": int(in_deg.sum()),
        "mean_in_degree": float(in_deg.mean()),
        "p95_in_degree": float(np.percentile(in_deg, 95)),
        "isolated_node_share": isolated_share,
        "overall_edge_homophily": overall_homophily,
        "overall_p_src_fraud_given_dst_fraud": overall_p_src_fraud,
        "overall_fraud_lift_vs_base": overall_lift,
        "blocked_device_keys_count": len(graph.blocked_device_keys),
        "blocked_device_keys": graph.blocked_device_keys,
        "per_type": per_type,
    }


class Causal1HopGATProbe(nn.Module):
    """Lightweight 1-hop attention probe over fixed neighbor tensors for M4 edge-type ablation."""

    def __init__(
        self,
        num_features: int,
        vocab_sizes: list[int],
        d_model: int = 128,
        n_heads: int = 4,
        n_etypes: int = 5,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.cat_embs = nn.ModuleList()
        emb_dim_total = 0
        for vs in vocab_sizes:
            dim = min(16, max(4, (vs + 1) // 2))
            self.cat_embs.append(nn.Embedding(vs, dim))
            emb_dim_total += dim

        self.in_proj = nn.Sequential(
            nn.Linear(num_features + emb_dim_total, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.etype_emb = nn.Embedding(n_etypes, d_model)
        self.dt_proj = nn.Linear(1, d_model)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, 1)

    def forward(
        self,
        x_num_sub: torch.Tensor,     # [U, F_num] unique nodes in batch
        x_cat_sub: torch.Tensor,     # [U, F_cat] unique nodes in batch
        local_nbr: torch.Tensor,     # [B, K] local indices into x_*_sub (col 0 is target)
        etype_idx: torch.Tensor,     # [B, K]
        mask: torch.Tensor,          # [B, K] bool
        log_dt: torch.Tensor,        # [B, K]
    ) -> torch.Tensor:
        h_sub = self.encode_nodes(x_num_sub, x_cat_sub)
        h_dst = h_sub[local_nbr[:, 0]]                        # [B, D]
        h_nbr = h_sub[local_nbr]                              # [B, K, D]
        edge_feat = self.etype_emb(etype_idx) + self.dt_proj(log_dt.unsqueeze(-1))
        kv_in = h_nbr + edge_feat

        B, K, _ = h_nbr.shape
        q = self.q_proj(h_dst).view(B, self.n_heads, 1, self.d_head)
        k = self.k_proj(kv_in).view(B, K, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(kv_in).view(B, K, self.n_heads, self.d_head).transpose(1, 2)

        scores = (q * k).sum(dim=-1) / np.sqrt(self.d_head)   # [B, H, K]
        scores = scores.masked_fill(~mask.unsqueeze(1), -1e4)
        attn = torch.softmax(scores, dim=-1)
        attn = self.drop(attn)

        agg = torch.einsum("bhk,bhkd->bhd", attn, v).reshape(B, self.d_model)
        h_out = self.norm(h_dst + self.drop(self.out_proj(agg)))
        return self.head(h_out).squeeze(-1)

    def encode_nodes(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        parts = [x_num]
        for j, emb in enumerate(self.cat_embs):
            parts.append(emb(x_cat[:, j]))
        return self.in_proj(torch.cat(parts, dim=1))


def _probe_batch_logits(
    model: Causal1HopGATProbe,
    x_num_t: torch.Tensor,
    x_cat_t: torch.Tensor,
    nbr_b: torch.Tensor,
    etype_b: torch.Tensor,
    mask_b: torch.Tensor,
    log_dt_b: torch.Tensor,
) -> torch.Tensor:
    # Mask unused neighbor slots to self slot so torch.unique only encodes active neighbors.
    active_nbr = torch.where(mask_b, nbr_b, nbr_b[:, :1])
    uniq_nodes, inv = torch.unique(active_nbr, return_inverse=True)
    return model(
        x_num_t[uniq_nodes],
        x_cat_t[uniq_nodes],
        inv,
        etype_b,
        mask_b,
        log_dt_b,
    )


def run_edge_type_ablation(
    X_num: np.ndarray,
    X_cat: np.ndarray,
    y: np.ndarray,
    vocab_sizes: list[int],
    meta_df: pd.DataFrame,
    graph: CausalGraphData,
    seeds: tuple[int, ...] = (42, 43, 44),
    epochs: int = 12,
    batch_size: int = 4096,
) -> pd.DataFrame:
    """Ablate each edge type using the 1-hop causal GAT probe on train -> val (3 seeds)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    tr_idx_np = np.flatnonzero((meta_df["split"] == "train").to_numpy())
    va_idx_np = np.flatnonzero((meta_df["split"] == "val").to_numpy())
    n_tv = int(va_idx_np.max()) + 1

    # Val nodes may read features (never labels) of earlier train/val nodes.
    x_num_t = torch.from_numpy(np.ascontiguousarray(X_num[:n_tv], dtype=np.float32)).to(device)
    x_cat_t = torch.from_numpy(np.ascontiguousarray(X_cat[:n_tv], dtype=np.int64)).to(device)
    y_tr_t = torch.from_numpy(np.ascontiguousarray(y[tr_idx_np], dtype=np.float32)).to(device)
    y_va_np = y[va_idx_np]

    nbr_base_t = torch.from_numpy(np.ascontiguousarray(graph.nbr[:n_tv], dtype=np.int64)).to(device)
    etype_base_t = torch.from_numpy(np.ascontiguousarray(graph.etype[:n_tv], dtype=np.int64)).to(device)
    mask_base_t = torch.from_numpy(np.ascontiguousarray(graph.mask[:n_tv], dtype=bool)).to(device)
    log_dt_base_t = torch.from_numpy(np.ascontiguousarray(graph.log_dt[:n_tv], dtype=np.float32)).to(device)

    tr_idx_t = torch.from_numpy(tr_idx_np).to(device)
    va_idx_t = torch.from_numpy(va_idx_np).to(device)

    configs: list[tuple[str, tuple[int, ...]]] = [
        ("all_types_0123", (0, 1, 2, 3)),
        ("drop_type0_uid", (1, 2, 3)),
        ("drop_type1_card_addr", (0, 2, 3)),
        ("drop_type2_device", (0, 1, 3)),
        ("drop_type3_pemail", (0, 1, 2)),
        ("self_only_no_edges", ()),
    ]

    rows: list[dict[str, Any]] = []
    for cfg_name, keep_types in configs:
        keep_tensor = torch.tensor(list(set(keep_types) | {SELF_ETYPE}), dtype=torch.int64, device=device)
        mask_t = mask_base_t & torch.isin(etype_base_t, keep_tensor)

        seed_metrics = []
        for s in seeds:
            torch.manual_seed(s)
            np.random.seed(s)
            if use_amp:
                torch.cuda.manual_seed_all(s)

            model = Causal1HopGATProbe(X_num.shape[1], vocab_sizes).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
            crit = nn.BCEWithLogitsLoss()
            gen = torch.Generator(device=device).manual_seed(s)

            best_pr = -1.0
            best_m: dict[str, float] = {}
            for _ in range(epochs):
                model.train()
                perm = torch.randperm(len(tr_idx_t), generator=gen, device=device)
                for start in range(0, len(tr_idx_t), batch_size):
                    b_nodes = tr_idx_t[perm[start : start + batch_size]]
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        logits = _probe_batch_logits(
                            model, x_num_t, x_cat_t,
                            nbr_base_t[b_nodes], etype_base_t[b_nodes], mask_t[b_nodes], log_dt_base_t[b_nodes],
                        )
                        loss = crit(logits, y_tr_t[perm[start : start + batch_size]])
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()

                model.eval()
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
                    probs_list = []
                    for start in range(0, len(va_idx_t), 4096):
                        b_nodes = va_idx_t[start : start + 4096]
                        logits = _probe_batch_logits(
                            model, x_num_t, x_cat_t,
                            nbr_base_t[b_nodes], etype_base_t[b_nodes], mask_t[b_nodes], log_dt_base_t[b_nodes],
                        )
                        probs_list.append(torch.sigmoid(logits.float()).cpu().numpy())
                    probs = np.concatenate(probs_list)
                m = evaluate_binary_predictions(y_va_np, probs)
                if m["pr_auc"] > best_pr:
                    best_pr = m["pr_auc"]
                    best_m = m
            seed_metrics.append(best_m)

        pr_vals = [m["pr_auc"] for m in seed_metrics]
        roc_vals = [m["roc_auc"] for m in seed_metrics]
        rec_vals = [m["recall_at_1pct_fpr"] for m in seed_metrics]
        row = {
            "config": cfg_name,
            "keep_types": ",".join(map(str, keep_types)),
            "pr_auc_mean": float(np.mean(pr_vals)),
            "pr_auc_std": float(np.std(pr_vals, ddof=1)),
            "roc_auc_mean": float(np.mean(roc_vals)),
            "rec1fpr_mean": float(np.mean(rec_vals)),
        }
        rows.append(row)
        print(
            f"[M4 ablation {cfg_name}] PR-AUC={row['pr_auc_mean']:.4f}+/-{row['pr_auc_std']:.4f} "
            f"ROC={row['roc_auc_mean']:.4f} Rec@1%={row['rec1fpr_mean']:.4f}",
            flush=True,
        )

    return pd.DataFrame(rows)


def run_m4_pipeline() -> dict[str, Any]:
    """Build causal graph on v1 meta + raw keys, report train-only stats, ablate edge types, and save."""
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    art_dir = resolve_path(cfg["paths"]["artifacts_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    interim_path = resolve_path(cfg["paths"]["interim_dir"]) / "merged_split.parquet"

    meta_df = pd.read_parquet(proc_dir / "meta.parquet")
    raw_df = pd.read_parquet(
        interim_path,
        columns=["TransactionID", "card1", "addr1", "P_emaildomain", "DeviceInfo", "id_31", "id_33"],
    )
    X_num = np.load(proc_dir / "X_num.npy")
    X_cat = np.load(proc_dir / "X_cat.npy")
    y = np.load(proc_dir / "y.npy")
    feat_info = json.loads((art_dir / "features.json").read_text(encoding="utf-8"))
    vocab_info = json.loads((art_dir / "vocab.json").read_text(encoding="utf-8"))
    vocab_sizes = [vocab_info["vocab_sizes"][c] for c in feat_info["cat_features"]]

    print("Building causal entity graph (strictly earlier TransactionDT)...", flush=True)
    graph = build_causal_graph(meta_df, raw_df, max_train_device_share=0.01, active_types=(0, 1, 2, 3))
    stats = compute_train_graph_stats(graph, y, meta_df["split"])
    print("Train-only graph stats:", json.dumps(stats, indent=2), flush=True)

    print("\nRunning edge-type ablation on train -> val (3 seeds)...", flush=True)
    ablation_df = run_edge_type_ablation(X_num, X_cat, y, vocab_sizes, meta_df, graph, seeds=(42, 43, 44))

    # Drop any edge type whose removal improves PR-AUC by more than seed std over all_types_0123.
    base_row = ablation_df.loc[ablation_df["config"] == "all_types_0123"].iloc[0]
    drop_map = {
        "drop_type0_uid": 0,
        "drop_type1_card_addr": 1,
        "drop_type2_device": 2,
        "drop_type3_pemail": 3,
    }
    kept_types = [0, 1, 2, 3]
    dropped_reasons: list[str] = []
    for cfg_name, t_id in drop_map.items():
        r = ablation_df.loc[ablation_df["config"] == cfg_name].iloc[0]
        if r["pr_auc_mean"] > base_row["pr_auc_mean"] + base_row["pr_auc_std"]:
            kept_types.remove(t_id)
            dropped_reasons.append(
                f"Dropped type {t_id} ({EDGE_TYPE_NAMES[t_id]}): removing it raised val PR-AUC "
                f"{base_row['pr_auc_mean']:.4f} -> {r['pr_auc_mean']:.4f}"
            )

    final_graph = graph if len(kept_types) == 4 else filter_graph_edge_types(graph, tuple(kept_types))
    final_stats = stats if len(kept_types) == 4 else compute_train_graph_stats(final_graph, y, meta_df["split"])

    # Save frozen graph tensors aligned with data/processed/v1.
    np.savez(
        proc_dir / "graph_v1.npz",
        nbr=final_graph.nbr,
        etype=final_graph.etype,
        mask=final_graph.mask,
        log_dt=final_graph.log_dt,
        active_types=np.array(final_graph.active_types, dtype=np.int8),
    )

    ablation_df.to_csv(reports_dir / "graph_ablation.csv", index=False)
    with (art_dir / "graph_meta.json").open("w", encoding="utf-8") as f:
        json.dump({"active_types": list(final_graph.active_types), "train_stats": final_stats}, f, indent=2)

    lines = [
        "# Causal Entity Graph Report (`v1`)",
        "",
        "Every edge points strictly from an earlier transaction (`TransactionDT[src] < TransactionDT[dst]`).",
        "Slot `0` is always a self-loop (`etype=4`, `mask=True`, `log_dt=0.0`).",
        "",
        "## Train-Only Graph Statistics (`273,000` train nodes)",
        f"- Total entity edges (non-self): **{final_stats['total_entity_edges']:,}**",
        f"- Mean / p95 incoming entity degree: **{final_stats['mean_in_degree']:.2f}** / **{final_stats['p95_in_degree']:.1f}**",
        f"- Isolated train node share: **{final_stats['isolated_node_share']:.4f}** ({final_stats['isolated_node_share']*100:.2f}%)",
        f"- Train base fraud rate: **{final_stats['train_base_fraud_rate']:.4f}**",
        f"- Overall edge homophily `P(y_src == y_dst)`: **{final_stats['overall_edge_homophily']:.4f}**",
        f"- Overall `P(y_src=1 | y_dst=1)`: **{final_stats['overall_p_src_fraud_given_dst_fraud']:.4f}** "
        f"(**{final_stats['overall_fraud_lift_vs_base']:.2f}x** base rate)",
        f"- Generic device keys (>1% of train) blocked: **{final_stats['blocked_device_keys_count']}** "
        f"(`{', '.join(final_stats['blocked_device_keys'])}`)",
        "",
        "| Edge Type | Key | Max In | Train Edges | Nodes w/ Edge | Homophily | `P(src=1 | dst=1)` | Lift vs Base |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, info in final_stats["per_type"].items():
        hom = f"{info['edge_homophily']:.4f}" if info["edge_homophily"] is not None else "N/A"
        pf = f"{info['p_src_fraud_given_dst_fraud']:.4f}" if info["p_src_fraud_given_dst_fraud"] is not None else "N/A"
        lift = f"{info['fraud_lift_vs_base']:.2f}x" if info["fraud_lift_vs_base"] is not None else "N/A"
        lines.append(
            f"| {info['type_id']} (`{name}`) | {name} | {MAX_INCOMING_BY_TYPE[info['type_id']]} | "
            f"{info['edges']:,} | {info['nodes_with_edge_share']*100:.2f}% | {hom} | {pf} | {lift} |"
        )

    lines += [
        "",
        "## Edge-Type Ablation (`train -> val`, 1-hop Causal GAT Probe, 3 seeds)",
        "",
        "| Config | Kept Types | Val PR-AUC (mean ± std) | Val ROC-AUC | Val Rec@1%FPR |",
        "|---|---|---:|---:|---:|",
    ]
    for _, r in ablation_df.iterrows():
        lines.append(
            f"| `{r['config']}` | `{r['keep_types']}` | {r['pr_auc_mean']:.4f} ± {r['pr_auc_std']:.4f} | "
            f"{r['roc_auc_mean']:.4f} | {r['rec1fpr_mean']:.4f} |"
        )

    lines += [
        "",
        "## Final Kept Edge Types",
        f"- Active edge types: `{list(final_graph.active_types)}`",
        f"- Dropped types: `{dropped_reasons if dropped_reasons else 'None (all 4 entity edge types retained)'}`",
    ]
    (reports_dir / "graph_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved causal graph to {proc_dir / 'graph_v1.npz'} and report to {reports_dir / 'graph_report.md'}", flush=True)
    return {"stats": final_stats, "ablation": ablation_df, "active_types": list(final_graph.active_types)}


if __name__ == "__main__":
    run_m4_pipeline()
