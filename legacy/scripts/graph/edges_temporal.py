"""
Stage G2b — Temporal-Proximity Edge Builder.

Connects transactions within temporal_window_s (default 7200s / 2 hours) of each other.
Vectorized across sorted TransactionDT arrays with strict per-node degree cap.
Supports both causal (past-only -> target) and symmetric undirected modes.
"""

from __future__ import annotations

from typing import Tuple
import numpy as np
import torch


def build_temporal_edges(
    transaction_dt: np.ndarray | torch.Tensor,
    window_s: int = 7200,
    max_per_node: int = 5,
    causal: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Construct temporal edges within a sliding time window [0, window_s].

    Degree Cap Definition:
        `max_per_node` defines the maximum directed degree per node in the final temporal graph.
        - When causal=True: Directed edges (src -> tgt) where t_src <= t_tgt and (t_tgt - t_src) <= window_s.
          Each target node receives at most max_per_node in-edges from preceding transactions.
        - When causal=False (symmetric undirected): For every directed edge (u, v), reverse edge (v, u) exists.
          The final directed degree of every node is strictly <= max_per_node.

    Args:
        transaction_dt: 1D array or Tensor of transaction timestamps (in seconds).
        window_s: Maximum time window difference in seconds (inclusive: diff <= window_s).
        max_per_node: Strict per-node degree limit in the returned graph.
        causal: If True, only constructs past -> future edges (no future-to-past leakage).
                If False, constructs symmetric undirected edges.

    Returns:
        edge_index: LongTensor of shape (2, E).
        edge_type: LongTensor of shape (E,) filled with 1 (temporal edge type ID).
    """
    if isinstance(transaction_dt, torch.Tensor):
        dt_arr = transaction_dt.detach().cpu().numpy()
    else:
        dt_arr = np.asarray(transaction_dt)

    N = len(dt_arr)
    if N <= 1 or max_per_node <= 0 or window_s < 0:
        empty = torch.empty((2, 0), dtype=torch.long)
        return empty, torch.empty((0,), dtype=torch.long)

    # Sort nodes chronologically with stable mergesort
    perm = np.argsort(dt_arr, kind="mergesort")
    sorted_dt = dt_arr[perm]

    if causal:
        # Causal mode: target node i connects from preceding nodes (i - offset)
        # where sorted_dt[i] - sorted_dt[i - offset] <= window_s
        src_list = []
        tgt_list = []

        # Vectorized check for each backward offset 1..max_per_node
        for offset in range(1, min(max_per_node + 1, N)):
            # tgt is i, src is i - offset
            curr_src_idx = np.arange(0, N - offset)
            curr_tgt_idx = curr_src_idx + offset

            dt_diff = sorted_dt[curr_tgt_idx] - sorted_dt[curr_src_idx]
            valid_mask = (dt_diff >= 0) & (dt_diff <= window_s)

            if np.any(valid_mask):
                valid_src = perm[curr_src_idx[valid_mask]]
                valid_tgt = perm[curr_tgt_idx[valid_mask]]
                src_list.append(valid_src)
                tgt_list.append(valid_tgt)

        if not src_list:
            empty = torch.empty((2, 0), dtype=torch.long)
            return empty, torch.empty((0,), dtype=torch.long)

        all_src = np.concatenate(src_list)
        all_tgt = np.concatenate(tgt_list)

        # Deduplicate directed pairs
        pair_keys = all_src.astype(np.int64) * N + all_tgt.astype(np.int64)
        unique_keys = np.unique(pair_keys)

        final_src = unique_keys // N
        final_tgt = unique_keys % N

        edge_index = torch.from_numpy(np.stack([final_src, final_tgt], axis=0)).to(torch.long)
        edge_type = torch.full((edge_index.shape[1],), 1, dtype=torch.long)
        return edge_index, edge_type

    # Symmetric undirected mode:
    # To satisfy strict max_per_node final degree, each node can participate in at most
    # max_per_node // 2 undirected edges (or up to max_per_node with strict degree capping).
    # We gather candidate forward edges with dt_diff <= window_s.
    max_forward_offset = max(1, max_per_node // 2)
    src_list = []
    tgt_list = []

    for offset in range(1, min(max_forward_offset + 1, N)):
        src_idx = np.arange(0, N - offset)
        dst_idx = src_idx + offset

        dt_diff = sorted_dt[dst_idx] - sorted_dt[src_idx]
        valid_mask = (dt_diff >= 0) & (dt_diff <= window_s)

        if np.any(valid_mask):
            valid_src = perm[src_idx[valid_mask]]
            valid_dst = perm[dst_idx[valid_mask]]
            src_list.append(valid_src)
            tgt_list.append(valid_dst)

    if not src_list:
        empty = torch.empty((2, 0), dtype=torch.long)
        return empty, torch.empty((0,), dtype=torch.long)

    all_src = np.concatenate(src_list)
    all_tgt = np.concatenate(tgt_list)

    # Canonical undirected representation
    canon_src = np.minimum(all_src, all_tgt)
    canon_tgt = np.maximum(all_src, all_tgt)

    pair_keys = canon_src.astype(np.int64) * N + canon_tgt.astype(np.int64)
    unique_keys = np.unique(pair_keys)

    dedup_src = unique_keys // N
    dedup_tgt = unique_keys % N

    # Store both directions for symmetric undirected graph
    final_src = np.concatenate([dedup_src, dedup_tgt])
    final_tgt = np.concatenate([dedup_tgt, dedup_src])

    # Enforce strict degree cap <= max_per_node per node if any node exceeds it
    degrees = np.bincount(final_src, minlength=N)
    if np.any(degrees > max_per_node):
        # Deterministically filter edges of over-degree nodes
        keep_mask = np.ones(len(final_src), dtype=bool)
        node_edge_counts = np.zeros(N, dtype=int)
        for e_idx, (u, v) in enumerate(zip(final_src, final_tgt)):
            if node_edge_counts[u] >= max_per_node:
                keep_mask[e_idx] = False
            else:
                node_edge_counts[u] += 1

        # Symmetrize the kept edges
        kept_u = final_src[keep_mask]
        kept_v = final_tgt[keep_mask]
        # Undirected intersection to preserve exact symmetry
        canon_kept_u = np.minimum(kept_u, kept_v)
        canon_kept_v = np.maximum(kept_u, kept_v)
        sym_keys = np.intersect1d(
            canon_kept_u.astype(np.int64) * N + canon_kept_v.astype(np.int64),
            canon_src.astype(np.int64) * N + canon_tgt.astype(np.int64)
        )
        dedup_src = sym_keys // N
        dedup_tgt = sym_keys % N
        final_src = np.concatenate([dedup_src, dedup_tgt])
        final_tgt = np.concatenate([dedup_tgt, dedup_src])

    edge_index = torch.from_numpy(np.stack([final_src, final_tgt], axis=0)).to(torch.long)
    edge_type = torch.full((edge_index.shape[1],), 1, dtype=torch.long)
    return edge_index, edge_type
