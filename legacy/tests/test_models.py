"""
Unit tests for Model Architectures.
Covers:
- Forward pass shapes for GCN, GraphSAGE, GAT, ResidualGAT, TabularMLP
- Output shape is (N,) representing 1 logit per target node
- Backward pass finite gradient propagation
- ResidualGAT projection from in_channels to hidden_channels
- Empty edge_index handling
"""

import torch

from scripts.model.models import GAT, GCN, GraphSAGE, ResidualGAT, TabularMLP


def test_models_forward_and_backward():
    N = 20
    x = torch.randn(N, 48, requires_grad=True)
    # Undirected chain of edges
    src = torch.arange(0, N - 1)
    tgt = torch.arange(1, N)
    edge_index = torch.stack([torch.cat([src, tgt]), torch.cat([tgt, src])], dim=0)

    models = [
        GCN(in_channels=48, hidden_channels=32, num_layers=2),
        GraphSAGE(in_channels=48, hidden_channels=32, num_layers=2),
        GAT(in_channels=48, hidden_channels=32, heads=2, num_layers=2),
        ResidualGAT(in_channels=48, hidden_channels=32, heads=2, num_layers=2),
        TabularMLP(in_channels=48, hidden_channels=32, num_layers=2),
    ]

    for model in models:
        model.train()
        logits = model(x, edge_index)
        assert logits.shape == (N,), f"{model.__class__.__name__} output shape is {logits.shape}, expected ({N},)"

        loss = logits.sum()
        loss.backward()

        # Check all parameters received finite gradients
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name} in {model.__class__.__name__}"
                assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name} in {model.__class__.__name__}"


def test_residual_gat_empty_edges():
    N = 10
    x = torch.randn(N, 48)
    empty_edges = torch.empty((2, 0), dtype=torch.long)

    model = ResidualGAT(in_channels=48, hidden_channels=64, heads=4, num_layers=3)
    model.eval()

    with torch.no_grad():
        logits = model(x, empty_edges)

    assert logits.shape == (N,)
    assert torch.isfinite(logits).all()
