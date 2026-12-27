"""Phase 2 P6 unit tests for client-level DP clipping, zero-noise equivalence, and RDP accounting.

Why this test module exists:
- Verifies that clipping bounds every update delta to L2 norm <= C while leaving
  updates already below C unchanged.
- Verifies that zero noise (sigma=0) with a large clip norm C returns identical
  weights to non-DP uniform FedAvg.
- Verifies RDP accountant sanity (monotonicity in sigma and rounds, inf at sigma=0).
"""

from __future__ import annotations

import math

import torch

from src.fed_dp import clip_and_noise_state, rdp_epsilon_gaussian
from src.fed_server import fedavg_aggregate


def test_dp_clipping_bounds_update_norm_to_c() -> None:
    """Updates above C must be clipped to norm C; updates below C must stay untouched."""
    g = {"w": torch.zeros(10, dtype=torch.float32), "b": torch.tensor([0.5], dtype=torch.float32)}
    big_local = {"w": torch.full((10,), 10.0, dtype=torch.float32), "b": torch.tensor([5.5], dtype=torch.float32)}
    small_local = {"w": torch.full((10,), 0.1, dtype=torch.float32), "b": torch.tensor([0.6], dtype=torch.float32)}

    c = 4.5
    st_big, raw_big, clipped_big = clip_and_noise_state(g, big_local, clip_norm=c, sigma=0.0, seed=42)
    assert raw_big > c
    assert abs(clipped_big - c) < 1e-4
    actual_norm = math.sqrt(
        float(torch.sum((st_big["w"] - g["w"]) ** 2).item() + torch.sum((st_big["b"] - g["b"]) ** 2).item())
    )
    assert actual_norm <= c + 1e-4

    st_small, raw_small, clipped_small = clip_and_noise_state(g, small_local, clip_norm=c, sigma=0.0, seed=42)
    assert raw_small < c
    assert abs(raw_small - clipped_small) < 1e-6
    assert torch.allclose(st_small["w"], small_local["w"], atol=1e-6)
    assert torch.allclose(st_small["b"], small_local["b"], atol=1e-6)


def test_dp_zero_noise_large_c_equals_nondp_fedavg() -> None:
    """With sigma=0 and large C, DP-FedAvg must match non-DP uniform FedAvg identically."""
    g = {"w": torch.tensor([1.0, -2.0, 3.0], dtype=torch.float32)}
    clients = [
        {"w": torch.tensor([1.5, -1.8, 2.7], dtype=torch.float32)},
        {"w": torch.tensor([0.8, -2.3, 3.4], dtype=torch.float32)},
        {"w": torch.tensor([1.1, -1.9, 3.1], dtype=torch.float32)},
    ]
    nondp_agg = fedavg_aggregate(clients, [1.0, 1.0, 1.0])
    dp_states = [
        clip_and_noise_state(g, st, clip_norm=1e6, sigma=0.0, seed=i)[0]
        for i, st in enumerate(clients)
    ]
    dp_agg = fedavg_aggregate(dp_states, [1.0, 1.0, 1.0])
    assert torch.allclose(dp_agg["w"], nondp_agg["w"], atol=1e-6, rtol=0.0)


def test_rdp_accountant_monotonicity_and_bounds() -> None:
    """RDP epsilon must be inf at sigma=0, decrease with sigma, and increase with rounds."""
    eps_0, _ = rdp_epsilon_gaussian(0.0, rounds=30, delta=1e-5)
    assert math.isinf(eps_0)

    eps_s1, _ = rdp_epsilon_gaussian(1.0, rounds=30, delta=1e-5)
    eps_s2, _ = rdp_epsilon_gaussian(2.0, rounds=30, delta=1e-5)
    eps_s4, _ = rdp_epsilon_gaussian(4.0, rounds=30, delta=1e-5)
    assert eps_s1 > eps_s2 > eps_s4 > 0.0

    eps_t10, _ = rdp_epsilon_gaussian(2.0, rounds=10, delta=1e-5)
    eps_t60, _ = rdp_epsilon_gaussian(2.0, rounds=60, delta=1e-5)
    assert eps_t10 < eps_s2 < eps_t60
