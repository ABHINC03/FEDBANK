"""Framework-independent federated client training logic (pure PyTorch).

Why this module exists:
- Encapsulates one bank's local data/graph slice and local multi-epoch training
  step without coupling to Flower or any networking stack, so FedAvg (P3),
  non-IID splits (P4), attacks/FLTrust (P5), and client-level DP (P6) reuse the
  exact same client interface.
- Resets the client optimizer every round, uses a single global `pos_weight`
  derived from summed bank positive/negative counts (never sharing raw labels),
  and imports `CausalGAT` unmodified from `src/model.py`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn

from src.sampler import CausalNeighborSampler


@dataclass
class BankClientData:
    """In-memory train+val partition and causal neighbor sampler for one bank."""

    bank_id: int
    x_num: torch.Tensor
    x_cat: torch.Tensor
    y_tr_t: torch.Tensor
    tr_idx_t: torch.Tensor
    n_train: int
    n_pos: int
    n_neg: int
    sampler: CausalNeighborSampler


@dataclass
class ClientUpdate:
    """Model weights and diagnostics returned by one bank after E local epochs."""

    bank_id: int
    n_samples: int
    state_dict: dict[str, torch.Tensor]
    delta_l2_norm: float
    mean_loss: float


def compute_global_pos_weight(clients: list[BankClientData]) -> tuple[float, int, int]:
    """Compute global pos_weight = sqrt(sum_neg / sum_pos) from bank counts only."""
    total_pos = sum(int(c.n_pos) for c in clients)
    total_neg = sum(int(c.n_neg) for c in clients)
    assert total_pos > 0 and total_neg > 0, "Global train counts must contain both classes"
    return float(math.sqrt(total_neg / total_pos)), total_pos, total_neg


def load_bank_client_data(
    bank_id: int,
    X_num_tv: np.ndarray,
    X_cat_tv: np.ndarray,
    y_tv: np.ndarray,
    splits_tv: np.ndarray,
    graph_bank_path: Path,
    n_tv: int,
    device: torch.device,
    fanouts: tuple[int, ...] = (10, 5, 3),
) -> BankClientData:
    """Load one bank's train+val tensors and causal graph strictly within [:n_tv]."""
    bg = np.load(graph_bank_path)
    gids = bg["global_node_ids"]
    gids_tv = gids[gids < n_tv]
    n_b_tv = len(gids_tv)

    b_splits = splits_tv[gids_tv]
    assert np.all(b_splits != "test") and np.all(b_splits != "monitor"), (
        f"Bank {bank_id}: unexpected test/monitor rows inside [:n_tv]"
    )
    b_tr_local = np.flatnonzero(b_splits == "train")
    y_tr_np = y_tv[gids_tv[b_tr_local]]
    n_pos = int(y_tr_np.sum())
    n_neg = int(len(y_tr_np) - n_pos)

    bnbr = torch.from_numpy(np.ascontiguousarray(bg["nbr"][:n_b_tv], dtype=np.int64)).to(device)
    bet = torch.from_numpy(np.ascontiguousarray(bg["etype"][:n_b_tv], dtype=np.int64)).to(device)
    bmk = torch.from_numpy(np.ascontiguousarray(bg["mask"][:n_b_tv], dtype=bool)).to(device)
    bdt = torch.from_numpy(np.ascontiguousarray(bg["log_dt"][:n_b_tv], dtype=np.float32)).to(device)
    assert int(bnbr[bmk].max().item()) < n_b_tv

    bx_num = torch.from_numpy(np.ascontiguousarray(X_num_tv[gids_tv], dtype=np.float32)).to(device)
    bx_cat = torch.from_numpy(np.ascontiguousarray(X_cat_tv[gids_tv], dtype=np.int64)).to(device)
    by_tr_t = torch.from_numpy(np.ascontiguousarray(y_tr_np, dtype=np.float32)).to(device)
    b_tr_t = torch.from_numpy(b_tr_local).to(device)

    return BankClientData(
        bank_id=int(bank_id),
        x_num=bx_num,
        x_cat=bx_cat,
        y_tr_t=by_tr_t,
        tr_idx_t=b_tr_t,
        n_train=int(len(b_tr_local)),
        n_pos=n_pos,
        n_neg=n_neg,
        sampler=CausalNeighborSampler(bnbr, bet, bmk, bdt, fanouts=fanouts),
    )


def compute_state_delta_norm(
    local_state: dict[str, torch.Tensor],
    global_state: dict[str, torch.Tensor],
) -> float:
    """Compute L2 norm of (local_state - global_state) across floating-point tensors."""
    sq_sum = 0.0
    for k, lv in local_state.items():
        gv = global_state[k]
        if lv.is_floating_point():
            diff = lv.detach().float().cpu() - gv.detach().float().cpu()
            sq_sum += float(torch.sum(diff * diff).item())
    return float(math.sqrt(sq_sum))


def client_train_local(
    global_state: dict[str, torch.Tensor],
    client: BankClientData,
    model_factory: Callable[[], nn.Module],
    local_epochs: int,
    global_pos_weight: float,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 1024,
    grad_clip: float = 1.0,
    round_seed: int = 42,
    use_amp: bool = True,
    device: torch.device | None = None,
    perm_override: torch.Tensor | None = None,
) -> ClientUpdate:
    """Train one client locally for `local_epochs` starting from `global_state`.

    The optimizer is always re-initialized each round so no client-specific
    momentum/variance state leaks across rounds.
    """
    dev = client.x_num.device if device is None else device
    amp_enabled = bool(use_amp and dev.type == "cuda")

    model = model_factory().to(dev)
    model.load_state_dict({k: v.to(dev) for k, v in global_state.items()})
    model.train()

    # Reset optimizer fresh every round (strictly stateless client update).
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([global_pos_weight], dtype=torch.float32, device=dev)
    )
    gen = torch.Generator(device=dev).manual_seed(int(round_seed))

    n_tr = len(client.tr_idx_t)
    total_loss = 0.0
    n_seen = 0

    for ep in range(local_epochs):
        if perm_override is not None and ep == 0 and local_epochs == 1:
            perm = perm_override.to(dev)
        else:
            perm = torch.randperm(n_tr, generator=gen, device=dev)

        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            b_nodes = client.tr_idx_t[idx]
            in_nodes, blocks = client.sampler.sample_blocks(b_nodes)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                logits = model(client.x_num[in_nodes], client.x_cat[in_nodes], blocks)
                loss = criterion(logits, client.y_tr_t[idx])

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

            bs = len(b_nodes)
            total_loss += float(loss.item()) * bs
            n_seen += bs

    local_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    delta_norm = compute_state_delta_norm(local_state_cpu, global_state)
    return ClientUpdate(
        bank_id=client.bank_id,
        n_samples=client.n_train,
        state_dict=local_state_cpu,
        delta_l2_norm=delta_norm,
        mean_loss=total_loss / max(n_seen, 1),
    )
