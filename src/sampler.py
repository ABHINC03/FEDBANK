"""3-hop causal neighbor sampler (fanout [10, 5, 3], most recent first) in pure PyTorch.

Why this module exists:
- Samples strictly earlier incoming neighbors (`nbr`, `etype`, `mask`, `log_dt`)
  without PyTorch Geometric, preserving most-recent-first ordering from `graph_v1.npz`.
- Uses `torch.unique(..., return_inverse=True)` per hop so each layer only computes
  representations for the active subgraph nodes rather than all 590k transactions.
- Operates safely with `num_workers=0` on Windows and handles isolated nodes cleanly
  via the permanent slot-0 self-loop.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class SamplerBlock:
    """Single message-passing hop mapping source subgraph nodes to destination nodes."""

    local_nbr: torch.Tensor   # [N_dst, width] indices into previous hop's node embeddings (col 0 = dst self)
    etype: torch.Tensor       # [N_dst, width] edge type IDs (0..3 entity, 4=self)
    mask: torch.Tensor        # [N_dst, width] bool valid slot mask
    log_dt: torch.Tensor      # [N_dst, width] float32 log1p(time gap)


class CausalNeighborSampler:
    """Builds 3-hop causal computation blocks with fanout [10, 5, 3] (outermost -> innermost)."""

    def __init__(
        self,
        nbr: torch.Tensor,
        etype: torch.Tensor,
        mask: torch.Tensor,
        log_dt: torch.Tensor,
        fanouts: tuple[int, ...] = (10, 5, 3),
    ) -> None:
        self.nbr = nbr
        self.etype = etype
        self.mask = mask
        self.log_dt = log_dt
        self.fanouts = tuple(fanouts)

    @torch.no_grad()
    def sample_blocks(self, seed_nodes: torch.Tensor) -> tuple[torch.Tensor, list[SamplerBlock]]:
        """Sample multi-hop blocks from target `seed_nodes` back to required input nodes.

        Returns `(input_nodes, blocks)` where `blocks[0]` is the innermost (first GAT layer,
        fanout 3) and `blocks[-1]` is the outermost (final GAT layer, fanout 10).
        """
        cur_dst = seed_nodes
        blocks_rev: list[SamplerBlock] = []
        max_width = self.nbr.shape[1]

        for f in self.fanouts:
            width = min(1 + f, max_width)
            nbr_b = self.nbr[cur_dst, :width]
            et_b = self.etype[cur_dst, :width]
            mk_b = self.mask[cur_dst, :width]
            dt_b = self.log_dt[cur_dst, :width]

            # Point padded slots at self (col 0) so torch.unique never pulls dummy node 0.
            active_nbr = torch.where(mk_b, nbr_b, nbr_b[:, :1])
            next_nodes, inv = torch.unique(active_nbr, return_inverse=True)

            blocks_rev.append(
                SamplerBlock(
                    local_nbr=inv,
                    etype=et_b,
                    mask=mk_b,
                    log_dt=dt_b,
                )
            )
            cur_dst = next_nodes

        blocks_rev.reverse()
        return cur_dst, blocks_rev
