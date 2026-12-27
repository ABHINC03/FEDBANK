"""Improve P1 Iteration 4: One-line encoder-to-head residual skip (`ResCausalGAT`) for over-smoothing.

Why this module exists:
- Classic GNN over-smoothing: after 3 causal attention layers, noisy neighbors
  can wash out the target transaction's own features (explaining why CausalGAT
  matched/trailed BaselineMLP and no-edge probe).
- Adds a single concentric skip connection `h_final = h_gat + h_self_root`
  (0 extra params in sum mode, importing `CausalGAT` components unmodified from
  `src/model.py`; frozen `src/model.py` itself is never modified).
- Tests strictly on `v1-fed` train->val (3 seeds) for both centralized and
  federated `FedAvg E=1`, comparing directly against P1 `0.5466` / P3 `0.5313`.
"""

from __future__ import annotations

import json
import math
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.fed_baselines import (
    BATCH_SIZE,
    D_MODEL,
    DROPOUT,
    FANOUTS,
    GRAD_CLIP,
    LR,
    MAX_EPOCHS,
    N_ETYPES,
    N_HEADS,
    N_LAYERS,
    PATIENCE,
    SEEDS,
    WEIGHT_DECAY,
    _set_seed,
)
from src.fed_client import BankClientData, compute_global_pos_weight, load_bank_client_data
from src.fed_server import MAX_ROUNDS, evaluate_pooled_and_per_bank, fedavg_aggregate
from src.io import load_config, resolve_path
from src.metrics import evaluate_binary_predictions
from src.model import CausalGATLayer, NodeInputEncoder
from src.p1_gnn_refine import N_VAL_SLICES, _slice_drift_metrics, compute_recency_weights
from src.sampler import CausalNeighborSampler, SamplerBlock


class ResCausalGAT(nn.Module):
    """CausalGAT with a direct self-node encoder residual skip to prevent over-smoothing."""

    def __init__(
        self,
        num_features: int,
        vocab_sizes: list[int],
        d_model: int = D_MODEL,
        n_layers: int = N_LAYERS,
        n_heads: int = N_HEADS,
        n_etypes: int = N_ETYPES,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        self.encoder = NodeInputEncoder(num_features, vocab_sizes, d_model=d_model, dropout=dropout)
        self.layers = nn.ModuleList(
            [
                CausalGATLayer(d_model=d_model, n_heads=n_heads, n_etypes=n_etypes, dropout=dropout)
                for _ in range(n_layers)
            ]
        )
        # Concatenate [h_gat, h_self] so the head weighs graph context vs own node features cleanly.
        self.head = nn.Linear(d_model * 2, 1)

    def forward(
        self,
        x_num_in: torch.Tensor,
        x_cat_in: torch.Tensor,
        blocks: list[SamplerBlock],
    ) -> torch.Tensor:
        h = self.encoder(x_num_in, x_cat_in)
        h_self = h
        for layer, block in zip(self.layers, blocks):
            h_self = h_self[block.local_nbr[:, 0]]
            h = layer(h, block)
        return self.head(torch.cat([h, h_self], dim=1)).squeeze(-1)


@torch.no_grad()
def _predict_model(
    model: nn.Module,
    sampler: CausalNeighborSampler,
    x_num_t: torch.Tensor,
    x_cat_t: torch.Tensor,
    idx_t: torch.Tensor,
    use_amp: bool,
) -> np.ndarray:
    model.eval()
    parts = []
    for start in range(0, len(idx_t), 2048):
        in_nodes, blocks = sampler.sample_blocks(idx_t[start : start + 2048])
        with torch.amp.autocast(x_num_t.device.type, enabled=use_amp):
            logits = model(x_num_t[in_nodes], x_cat_t[in_nodes], blocks)
        parts.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(parts)


def run_p1_iter4() -> None:
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    fed_proc_dir = proc_dir / "v1_fed"
    fed_art_dir = resolve_path(cfg["paths"]["artifacts_dir"]) / "v1_fed"
    out_dir = resolve_path(cfg["paths"]["reports_dir"]) / "improve_p1"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    meta = pd.read_parquet(proc_dir / "meta.parquet")
    splits = meta["split"].to_numpy(dtype=str)
    tr_idx = np.flatnonzero(splits == "train")
    va_idx = np.flatnonzero(splits == "val")
    n_tv = int(va_idx.max()) + 1
    assert np.all(splits[:n_tv] != "test") and np.all(splits[:n_tv] != "monitor")
    splits_tv = splits[:n_tv]

    feat_info = json.loads((fed_art_dir / "features.json").read_text(encoding="utf-8"))
    vocab_info = json.loads((fed_art_dir / "vocab.json").read_text(encoding="utf-8"))
    vocab_sizes = [vocab_info["vocab_sizes"][c] for c in feat_info["cat_features"]]

    X_num_tv = np.load(fed_proc_dir / "X_num.npy")[:n_tv]
    X_cat_tv = np.load(fed_proc_dir / "X_cat.npy")[:n_tv]
    y_tv = np.load(fed_proc_dir / "y.npy")[:n_tv]
    dts_tr = meta["TransactionDT"].to_numpy(dtype=np.int64)[tr_idx]
    va_banks = meta["bank_id"].to_numpy(dtype=np.int8)[va_idx]
    y_tr_np = y_tv[tr_idx]
    y_va_np = y_tv[va_idx]
    pw = float(math.sqrt((len(y_tr_np) - int(y_tr_np.sum())) / max(int(y_tr_np.sum()), 1)))

    x_num_t = torch.from_numpy(np.ascontiguousarray(X_num_tv, dtype=np.float32)).to(device)
    x_cat_t = torch.from_numpy(np.ascontiguousarray(X_cat_tv, dtype=np.int64)).to(device)
    y_tr_t = torch.from_numpy(np.ascontiguousarray(y_tr_np, dtype=np.float32)).to(device)
    tr_idx_t = torch.from_numpy(tr_idx).to(device)
    va_idx_t = torch.from_numpy(va_idx).to(device)

    g_v1 = np.load(proc_dir / "graph_v1.npz")
    sampler = CausalNeighborSampler(
        torch.from_numpy(np.ascontiguousarray(g_v1["nbr"][:n_tv], dtype=np.int64)).to(device),
        torch.from_numpy(np.ascontiguousarray(g_v1["etype"][:n_tv], dtype=np.int64)).to(device),
        torch.from_numpy(np.ascontiguousarray(g_v1["mask"][:n_tv], dtype=bool)).to(device),
        torch.from_numpy(np.ascontiguousarray(g_v1["log_dt"][:n_tv], dtype=np.float32)).to(device),
        fanouts=FANOUTS,
    )

    rows: list[dict[str, Any]] = []
    print("=== Improve P1 Iter 4a: Centralized ResCausalGAT (encoder-to-head skip) ===", flush=True)
    for lam in (0.0, 1.5):
        lbl = f"ResCausalGAT_lam{lam}"
        w_t = torch.from_numpy(compute_recency_weights(dts_tr, lam)).to(device)
        for seed in SEEDS:
            _set_seed(seed)
            model = ResCausalGAT(int(X_num_tv.shape[1]), vocab_sizes).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
            crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw], dtype=torch.float32, device=device), reduction="none")
            gen = torch.Generator(device=device).manual_seed(seed)
            best_pr, best_ep, best_m, best_p, no_imp = -1.0, 0, {}, None, 0
            t0 = time.perf_counter()
            for ep in range(1, MAX_EPOCHS + 1):
                model.train()
                perm = torch.randperm(len(tr_idx_t), generator=gen, device=device)
                for start in range(0, len(tr_idx_t), BATCH_SIZE):
                    idx = perm[start : start + BATCH_SIZE]
                    in_nodes, blocks = sampler.sample_blocks(tr_idx_t[idx])
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device.type, enabled=use_amp):
                        logits = model(x_num_t[in_nodes], x_cat_t[in_nodes], blocks)
                        loss = (crit(logits, y_tr_t[idx]) * w_t[idx]).mean()
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                    scaler.step(opt)
                    scaler.update()
                probs = _predict_model(model, sampler, x_num_t, x_cat_t, va_idx_t, use_amp)
                m = evaluate_binary_predictions(y_va_np, probs)
                if m["pr_auc"] > best_pr + 1e-5:
                    best_pr, best_ep, best_m, best_p, no_imp = float(m["pr_auc"]), ep, m, probs, 0
                else:
                    no_imp += 1
                    if no_imp >= PATIENCE:
                        break
            assert best_p is not None
            sr = _slice_drift_metrics(y_va_np, best_p, N_VAL_SLICES)
            print(f"  [{lbl} s={seed}] ep={best_ep:02d} PR={best_m['pr_auc']:.4f} ROC={best_m['roc_auc']:.4f} Rec@1%={best_m['recall_at_1pct_fpr']:.4f} time={time.perf_counter()-t0:.1f}s", flush=True)
            rows.append({
                "mode": "centralized", "config": lbl, "seed": seed, "best_ep": best_ep,
                "val_pr_auc": best_m["pr_auc"], "val_roc_auc": best_m["roc_auc"], "val_rec1fpr": best_m["recall_at_1pct_fpr"],
                "slice0_pr": sr[0]["pr_auc"], "slice4_pr": sr[-1]["pr_auc"], "slice_drop": sr[-1]["pr_auc"] - sr[0]["pr_auc"],
            })

    print("\n=== Improve P1 Iter 4b: Federated FedAvg E=1 ResCausalGAT (mild bank_id) ===", flush=True)
    clients = [
        load_bank_client_data(bid, X_num_tv, X_cat_tv, y_tv, splits_tv, fed_proc_dir / f"graph_bank_{bid}.npz", n_tv, device, FANOUTS)
        for bid in range(5)
    ]
    global_pw, _, _ = compute_global_pos_weight(clients)
    for seed in SEEDS:
        _set_seed(seed)
        gm = ResCausalGAT(int(X_num_tv.shape[1]), vocab_sizes).to(device)
        g_state = {k: v.detach().cpu().clone() for k, v in gm.state_dict().items()}
        best_pr, best_r, best_m, best_p, no_imp = -1.0, 0, {}, None, 0
        t0 = time.perf_counter()
        for rnd in range(1, MAX_ROUNDS + 1):
            c_states, c_ns = [], []
            for c in clients:
                m_loc = ResCausalGAT(int(X_num_tv.shape[1]), vocab_sizes).to(device)
                m_loc.load_state_dict({k: v.to(device) for k, v in g_state.items()})
                m_loc.train()
                opt = torch.optim.AdamW(m_loc.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
                scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
                crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([global_pw], dtype=torch.float32, device=device))
                gen = torch.Generator(device=device).manual_seed(seed * 10000 + rnd * 100 + c.bank_id)
                perm = torch.randperm(len(c.tr_idx_t), generator=gen, device=device)
                for start in range(0, len(c.tr_idx_t), BATCH_SIZE):
                    idx = perm[start : start + BATCH_SIZE]
                    in_nodes, blocks = c.sampler.sample_blocks(c.tr_idx_t[idx])
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device.type, enabled=use_amp):
                        logits = m_loc(c.x_num[in_nodes], c.x_cat[in_nodes], blocks)
                        loss = crit(logits, c.y_tr_t[idx])
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(m_loc.parameters(), GRAD_CLIP)
                    scaler.step(opt)
                    scaler.update()
                c_states.append({k: v.detach().cpu().clone() for k, v in m_loc.state_dict().items()})
                c_ns.append(float(c.n_train))
            g_state = fedavg_aggregate(c_states, c_ns)
            gm.load_state_dict({k: v.to(device) for k, v in g_state.items()})
            pm = evaluate_binary_predictions(y_va_np, _predict_model(gm, sampler, x_num_t, x_cat_t, va_idx_t, use_amp))
            if pm["pr_auc"] > best_pr + 1e-5:
                best_pr, best_r, best_m, no_imp = float(pm["pr_auc"]), rnd, pm, 0
                best_p = _predict_model(gm, sampler, x_num_t, x_cat_t, va_idx_t, use_amp)
            else:
                no_imp += 1
                if no_imp >= PATIENCE:
                    break
        assert best_p is not None
        sr = _slice_drift_metrics(y_va_np, best_p, N_VAL_SLICES)
        print(f"  [FedAvg_ResCausalGAT s={seed}] r={best_r:02d} PR={best_m['pr_auc']:.4f} ROC={best_m['roc_auc']:.4f} Rec@1%={best_m['recall_at_1pct_fpr']:.4f} time={time.perf_counter()-t0:.1f}s", flush=True)
        rows.append({
            "mode": "fedavg_E1", "config": "FedAvg_ResCausalGAT_lam0.0", "seed": seed, "best_ep": best_r,
            "val_pr_auc": best_m["pr_auc"], "val_roc_auc": best_m["roc_auc"], "val_rec1fpr": best_m["recall_at_1pct_fpr"],
            "slice0_pr": sr[0]["pr_auc"], "slice4_pr": sr[-1]["pr_auc"], "slice_drop": sr[-1]["pr_auc"] - sr[0]["pr_auc"],
        })

    df = pd.DataFrame(rows)
    sm = (
        df.groupby(["mode", "config"], sort=False)
        .agg(val_pr_mean=("val_pr_auc", "mean"), val_pr_std=("val_pr_auc", "std"), val_roc_mean=("val_roc_auc", "mean"), val_rec1_mean=("val_rec1fpr", "mean"), slice0_pr=("slice0_pr", "mean"), slice4_pr=("slice4_pr", "mean"), slice_drop=("slice_drop", "mean"))
        .reset_index()
    )
    df.to_csv(out_dir / "p1_iter4_runs.csv", index=False)
    sm.to_csv(out_dir / "p1_iter4_summary.csv", index=False)
    print("\n=== Improve P1 Iteration 4 Summary (ResCausalGAT) ===")
    print(sm.to_string(index=False))


if __name__ == "__main__":
    run_p1_iter4()
