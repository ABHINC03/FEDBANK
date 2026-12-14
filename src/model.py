"""Pure-PyTorch 3-layer causal Graph Attention Network and matched-capacity MLP baseline.

Why this module exists:
- Implements Section 10's exact GAT specification (128 hidden dim, 3 GAT layers,
  4 heads x 32 dims, residual + LayerNorm, dropout 0.3) over fixed masked neighbor
  tensors without PyTorch Geometric.
- Conditions multi-head attention on both edge type (uid, card1+addr1, pemail, self)
  and log time gap (`log_dt`), while guaranteeing finite outputs for isolated nodes
  via the permanent slot-0 self-loop.
- Uses LayerNorm exclusively (no BatchNorm) so the architecture translates directly
  into Phase 2 federated aggregation and differential privacy.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from src.sampler import SamplerBlock


class NodeInputEncoder(nn.Module):
    """Project scaled numerics + learned categorical embeddings into 128-dim node states."""

    def __init__(
        self,
        num_features: int,
        vocab_sizes: list[int],
        d_model: int = 128,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.cat_embs = nn.ModuleList()
        emb_total = 0
        for vs in vocab_sizes:
            dim = min(16, max(4, (vs + 1) // 2))
            self.cat_embs.append(nn.Embedding(vs, dim))
            emb_total += dim

        self.proj = nn.Sequential(
            nn.Linear(num_features + emb_total, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        parts = [x_num]
        for j, emb in enumerate(self.cat_embs):
            parts.append(emb(x_cat[:, j]))
        return self.proj(torch.cat(parts, dim=1))


class CausalGATLayer(nn.Module):
    """Single masked multi-head attention layer with edge-type & time-gap conditioning."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        n_etypes: int = 5,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.d_head)

        self.etype_emb = nn.Embedding(n_etypes, d_model)
        self.dt_proj = nn.Linear(1, d_model)
        self.edge_attn_bias = nn.Linear(d_model, n_heads)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.attn_drop = nn.Dropout(dropout)
        self.res_drop = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # Residual feed-forward sub-block with LayerNorm (no BatchNorm).
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, h_src: torch.Tensor, block: SamplerBlock) -> torch.Tensor:
        """Aggregate neighbor representations from `h_src` into destination nodes of `block`."""
        local_nbr = block.local_nbr
        h_dst = h_src[local_nbr[:, 0]]                        # [B, D]
        h_nbr = h_src[local_nbr]                              # [B, K, D]

        edge_feat = self.etype_emb(block.etype) + self.dt_proj(block.log_dt.unsqueeze(-1))
        kv_in = h_nbr + edge_feat

        B, K, _ = h_nbr.shape
        q = self.q_proj(h_dst).view(B, self.n_heads, 1, self.d_head)
        k = self.k_proj(kv_in).view(B, K, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(kv_in).view(B, K, self.n_heads, self.d_head).transpose(1, 2)

        edge_bias = self.edge_attn_bias(edge_feat).transpose(1, 2)  # [B, H, K]
        scores = (q * k).sum(dim=-1) * self.scale + edge_bias
        # -1e4 is safely representable in fp16 during AMP autocast.
        scores = scores.masked_fill(~block.mask.unsqueeze(1), -1e4)

        attn = torch.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)

        agg = torch.einsum("bhk,bhkd->bhd", attn, v).reshape(B, self.d_model)
        h = self.norm1(h_dst + self.res_drop(self.out_proj(agg)))
        h = self.norm2(h + self.ffn(h))
        return h


class CausalGAT(nn.Module):
    """3-layer, 4-head Causal Graph Attention Network producing a single fraud logit."""

    def __init__(
        self,
        num_features: int,
        vocab_sizes: list[int],
        d_model: int = 128,
        n_layers: int = 3,
        n_heads: int = 4,
        n_etypes: int = 5,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.encoder = NodeInputEncoder(num_features, vocab_sizes, d_model=d_model, dropout=dropout)
        self.layers = nn.ModuleList(
            [
                CausalGATLayer(d_model=d_model, n_heads=n_heads, n_etypes=n_etypes, dropout=dropout)
                for _ in range(n_layers)
            ]
        )
        self.head = nn.Linear(d_model, 1)

    def forward(
        self,
        x_num_in: torch.Tensor,
        x_cat_in: torch.Tensor,
        blocks: list[SamplerBlock],
    ) -> torch.Tensor:
        h = self.encoder(x_num_in, x_cat_in)
        for layer, block in zip(self.layers, blocks):
            h = layer(h, block)
        return self.head(h).squeeze(-1)


class BaselineMLP(nn.Module):
    """Matched-depth tabular MLP (LayerNorm, residual blocks, dropout 0.3) without graph edges."""

    def __init__(
        self,
        num_features: int,
        vocab_sizes: list[int],
        d_model: int = 128,
        n_blocks: int = 3,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.encoder = NodeInputEncoder(num_features, vocab_sizes, d_model=d_model, dropout=dropout)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_model, d_model * 2),
                    nn.LayerNorm(d_model * 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_model * 2, d_model),
                    nn.LayerNorm(d_model),
                    nn.Dropout(dropout),
                )
                for _ in range(n_blocks)
            ]
        )
        self.head = nn.Linear(d_model, 1)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x_num, x_cat)
        for blk in self.blocks:
            h = h + blk(h)
        return self.head(h).squeeze(-1)
