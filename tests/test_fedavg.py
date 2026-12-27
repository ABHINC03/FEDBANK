"""Phase 2 P3 tests for FedAvg aggregation and 1-client centralized equivalence.

Why this test module exists:
- Verifies that averaging weights of identical clients (even with unequal sample
  weights) returns the exact same weights, and distinct clients combine with
  exact sample-weighted linearity.
- Verifies that 1-client FedAvg (E=1) reproduces plain centralized 1-epoch
  CausalGAT training identically on the same data order (float32 CPU, no AMP).
- Verifies global pos_weight calculation from summed bank counts only.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from src.fed_client import BankClientData, client_train_local, compute_global_pos_weight
from src.fed_server import fedavg_aggregate
from src.model import CausalGAT
from src.sampler import CausalNeighborSampler


def test_fedavg_identical_clients_returns_same_weights() -> None:
    """Averaging identical client states with unequal weights must return the exact same weights."""
    torch.manual_seed(42)
    model = CausalGAT(num_features=6, vocab_sizes=[4, 5], d_model=32, n_layers=2, n_heads=4, dropout=0.0)
    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Five identical copies with strongly skewed client sample weights.
    copies = [{k: v.clone() for k, v in base_state.items()} for _ in range(5)]
    weights = [100.0, 250.0, 50.0, 400.0, 10.0]
    agg = fedavg_aggregate(copies, weights)

    for k, v in base_state.items():
        assert torch.allclose(agg[k], v, atol=1e-7, rtol=0.0), f"Mismatch on identical-client avg for {k}"

    # Also check weighted linearity on distinct states.
    s1 = {"w": torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)}
    s2 = {"w": torch.tensor([5.0, 6.0, 7.0], dtype=torch.float32)}
    agg_dist = fedavg_aggregate([s1, s2], [1.0, 3.0])
    expected = torch.tensor([4.0, 5.0, 6.0], dtype=torch.float32)
    assert torch.allclose(agg_dist["w"], expected, atol=1e-7, rtol=0.0)


def test_fedavg_one_client_equals_centralized_one_epoch() -> None:
    """With 1 client and E=1 on the same batch order, FedAvg matches plain centralized 1-epoch training."""
    torch.manual_seed(7)
    n = 48
    n_num = 6
    vocab_sizes = [4, 5]
    x_num = torch.randn(n, n_num, dtype=torch.float32)
    x_cat = torch.stack(
        [torch.randint(0, 4, (n,)), torch.randint(0, 5, (n,))],
        dim=1,
    ).long()
    y = (torch.rand(n) < 0.25).float()
    tr_idx = torch.arange(n, dtype=torch.long)

    # Simple strictly causal graph: node i links to node i-1 (type 0) when i > 0.
    k = 11
    nbr = torch.zeros((n, k), dtype=torch.long)
    etype = torch.zeros((n, k), dtype=torch.long)
    mask = torch.zeros((n, k), dtype=bool)
    log_dt = torch.zeros((n, k), dtype=torch.float32)
    nbr[:, 0] = torch.arange(n, dtype=torch.long)
    etype[:, 0] = 4
    mask[:, 0] = True
    for i in range(1, n):
        nbr[i, 1] = i - 1
        etype[i, 1] = 0
        mask[i, 1] = True
        log_dt[i, 1] = math.log1p(60.0)

    sampler = CausalNeighborSampler(nbr, etype, mask, log_dt, fanouts=(10, 5, 3))
    n_pos = int(y.sum().item())
    n_neg = n - n_pos
    client = BankClientData(
        bank_id=0,
        x_num=x_num,
        x_cat=x_cat,
        y_tr_t=y,
        tr_idx_t=tr_idx,
        n_train=n,
        n_pos=n_pos,
        n_neg=n_neg,
        sampler=sampler,
    )
    global_pw, tot_pos, tot_neg = compute_global_pos_weight([client])
    assert tot_pos == n_pos and tot_neg == n_neg

    def _factory() -> CausalGAT:
        # Use dropout=0.0 so both runs execute exact deterministic forward/backward steps.
        return CausalGAT(num_features=n_num, vocab_sizes=vocab_sizes, d_model=32, n_layers=3, n_heads=4, dropout=0.0)

    torch.manual_seed(99)
    init_model = _factory()
    init_state = {k_: v.detach().cpu().clone() for k_, v in init_model.state_dict().items()}
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(123))
    batch_size = 16
    lr = 1e-3
    wd = 1e-4

    # 1. Plain centralized 1-epoch run.
    cent_model = _factory()
    cent_model.load_state_dict({k_: v.clone() for k_, v in init_state.items()})
    cent_model.train()
    opt = torch.optim.AdamW(cent_model.parameters(), lr=lr, weight_decay=wd)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([global_pw], dtype=torch.float32))
    for start in range(0, n, batch_size):
        idx = perm[start : start + batch_size]
        in_nodes, blocks = sampler.sample_blocks(tr_idx[idx])
        opt.zero_grad(set_to_none=True)
        logits = cent_model(x_num[in_nodes], x_cat[in_nodes], blocks)
        loss = crit(logits, y[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(cent_model.parameters(), 1.0)
        opt.step()
    cent_state = {k_: v.detach().cpu() for k_, v in cent_model.state_dict().items()}

    # 2. 1-client FedAvg round (E=1) with identical data order.
    upd = client_train_local(
        global_state=init_state,
        client=client,
        model_factory=_factory,
        local_epochs=1,
        global_pos_weight=global_pw,
        lr=lr,
        weight_decay=wd,
        batch_size=batch_size,
        grad_clip=1.0,
        round_seed=123,
        use_amp=False,
        device=torch.device("cpu"),
        perm_override=perm,
    )
    fed_state = fedavg_aggregate([upd.state_dict], [float(upd.n_samples)])

    max_diff = 0.0
    for k_ in cent_state:
        diff = float(torch.max(torch.abs(cent_state[k_] - fed_state[k_])).item())
        max_diff = max(max_diff, diff)
        assert torch.allclose(cent_state[k_], fed_state[k_], atol=1e-6, rtol=1e-6), (
            f"1-client FedAvg differed from centralized on {k_}: max_diff={diff}"
        )
    assert max_diff < 1e-6
    assert upd.delta_l2_norm > 0.0


def test_global_pos_weight_from_summed_counts() -> None:
    """Global pos_weight must equal sqrt(sum_neg / sum_pos) across banks."""
    dummy_t = torch.zeros(1)
    dummy_s = CausalNeighborSampler(torch.zeros((1, 2), dtype=torch.long), torch.zeros((1, 2), dtype=torch.long), torch.ones((1, 2), dtype=bool), torch.zeros((1, 2)))
    clients = [
        BankClientData(0, dummy_t, dummy_t, dummy_t, dummy_t, 100, 10, 90, dummy_s),
        BankClientData(1, dummy_t, dummy_t, dummy_t, dummy_t, 200, 30, 170, dummy_s),
    ]
    pw, tot_p, tot_n = compute_global_pos_weight(clients)
    assert tot_p == 40 and tot_n == 260
    assert abs(pw - math.sqrt(260 / 40)) < 1e-12
