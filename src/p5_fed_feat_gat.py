"""Improve P5 Iteration 2: GNN-native federated feature ranking (encoder weight L2 norm).

Why this module exists:
- In P5 Step 1, univariate Cohen's |d| (`top-70/88`) dropped `0.0093` PR-AUC
  (`0.5348 -> 0.5255`) because it missed non-linear/heavy-tailed features such
  as `TransactionAmt`, `amt_log`, `card1_freq`, and `addr1_freq`.
- Replaces univariate |d| with **GNN-native federated encoder-column L2 norm**
  (`||W_proj[:, j]||_2` aggregated across the 5 banks after 1 local CausalGAT
  epoch — zero raw rows shared, zero alternate models!), targeting `<= 0.005`
  PR-AUC drop vs `v1_fed_all88` (`0.5348`) on `val` (3 seeds).
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.fed_baselines import D_MODEL, DROPOUT, FANOUTS, N_ETYPES, N_HEADS, N_LAYERS, SEEDS, _predict_gat, _set_seed
from src.fed_client import client_train_local, compute_global_pos_weight, load_bank_client_data
from src.fed_server import BATCH_SIZE, GRAD_CLIP, LR, PATIENCE, WEIGHT_DECAY
from src.io import load_config, resolve_path
from src.metrics import evaluate_binary_predictions
from src.model import CausalGAT
from src.sampler import CausalNeighborSampler


def federated_gat_input_importance(client_states: list[dict[str, torch.Tensor]], n_num: int) -> np.ndarray:
    """Average L2 norm of the first `n_num` input columns of `encoder.proj.0.weight` across banks."""
    norms = np.zeros(n_num, dtype=np.float64)
    for st in client_states:
        w = st["encoder.proj.0.weight"].detach().cpu().to(torch.float64)[:, :n_num]
        norms += torch.linalg.vector_norm(w, dim=0).numpy()
    return norms / float(len(client_states))


def run_p5_iter2() -> None:
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    fed_proc_dir = proc_dir / "v1_fed"
    fed_art_dir = resolve_path(cfg["paths"]["artifacts_dir"]) / "v1_fed"
    out_dir = resolve_path(cfg["paths"]["reports_dir"]) / "improve_p5"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    meta = pd.read_parquet(proc_dir / "meta.parquet")
    splits = meta["split"].to_numpy(dtype=str)
    tr_idx = np.flatnonzero(splits == "train")
    va_idx = np.flatnonzero(splits == "val")
    n_tv = int(va_idx.max()) + 1
    splits_tv = splits[:n_tv]
    feat_info = json.loads((fed_art_dir / "features.json").read_text(encoding="utf-8"))
    vocab_info = json.loads((fed_art_dir / "vocab.json").read_text(encoding="utf-8"))
    vocab_sizes = [vocab_info["vocab_sizes"][c] for c in feat_info["cat_features"]]

    X_num_tv = np.load(fed_proc_dir / "X_num.npy")[:n_tv]
    X_cat_tv = np.load(fed_proc_dir / "X_cat.npy")[:n_tv]
    y_tv = np.load(fed_proc_dir / "y.npy")[:n_tv]
    y_va_np = y_tv[va_idx]
    n_num = int(X_num_tv.shape[1])

    def _make_gat(nn_feat: int) -> CausalGAT:
        return CausalGAT(nn_feat, vocab_sizes, D_MODEL, N_LAYERS, N_HEADS, N_ETYPES, DROPOUT)

    # 1. Compute GNN-native federated feature importance from 1 local epoch per bank (seed=42).
    clients = [
        load_bank_client_data(b, X_num_tv, X_cat_tv, y_tv, splits_tv, fed_proc_dir / f"graph_bank_{b}.npz", n_tv, device, FANOUTS)
        for b in range(5)
    ]
    g_pw, _, _ = compute_global_pos_weight(clients)
    _set_seed(42)
    init_state = {k: v.detach().cpu().clone() for k, v in _make_gat(n_num).state_dict().items()}
    c_states = [
        client_train_local(
            init_state, c, lambda: _make_gat(n_num), local_epochs=2, global_pos_weight=g_pw,
            lr=LR, weight_decay=WEIGHT_DECAY, batch_size=BATCH_SIZE, grad_clip=GRAD_CLIP,
            round_seed=4200 + c.bank_id, use_amp=use_amp, device=device,
        ).state_dict
        for c in clients
    ]
    imp = federated_gat_input_importance(c_states, n_num)
    k_keep = 70
    top_idx = np.sort(np.argsort(-imp)[:k_keep])
    dropped = [feat_info["num_features"][i] for i in range(n_num) if i not in set(top_idx.tolist())]
    kept_key_check = [f for f in ("TransactionAmt", "amt_log", "card1_freq", "addr1_freq") if f in [feat_info["num_features"][i] for i in top_idx.tolist()]]
    print(f"GNN-native top-{k_keep}/88 kept key non-linear features: {kept_key_check} (dropped {len(dropped)}: {dropped[:6]}...)", flush=True)

    g_v1 = np.load(proc_dir / "graph_v1.npz")
    full_sampler = CausalNeighborSampler(
        torch.from_numpy(np.ascontiguousarray(g_v1["nbr"][:n_tv], dtype=np.int64)).to(device),
        torch.from_numpy(np.ascontiguousarray(g_v1["etype"][:n_tv], dtype=np.int64)).to(device),
        torch.from_numpy(np.ascontiguousarray(g_v1["mask"][:n_tv], dtype=bool)).to(device),
        torch.from_numpy(np.ascontiguousarray(g_v1["log_dt"][:n_tv], dtype=np.float32)).to(device),
        fanouts=FANOUTS,
    )
    xn_t = torch.from_numpy(np.ascontiguousarray(X_num_tv[:, top_idx], dtype=np.float32)).to(device)
    xc_t = torch.from_numpy(np.ascontiguousarray(X_cat_tv, dtype=np.int64)).to(device)
    y_tr_t = torch.from_numpy(np.ascontiguousarray(y_tv[tr_idx], dtype=np.float32)).to(device)
    tr_idx_t = torch.from_numpy(tr_idx).to(device)
    va_idx_t = torch.from_numpy(va_idx).to(device)

    rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        _set_seed(seed)
        m = _make_gat(k_keep).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        crit = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([g_pw], dtype=torch.float32, device=device))
        gen = torch.Generator(device=device).manual_seed(seed)
        best_pr, best_m, no_imp = -1.0, {}, 0
        for _ in range(35):
            m.train()
            perm = torch.randperm(len(tr_idx_t), generator=gen, device=device)
            for start in range(0, len(tr_idx_t), BATCH_SIZE):
                idx = perm[start : start + BATCH_SIZE]
                in_n, blk = full_sampler.sample_blocks(tr_idx_t[idx])
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device.type, enabled=use_amp):
                    loss = crit(m(xn_t[in_n], xc_t[in_n], blk), y_tr_t[idx])
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(m.parameters(), GRAD_CLIP)
                scaler.step(opt)
                scaler.update()
            pm = evaluate_binary_predictions(y_va_np, _predict_gat(m, full_sampler, xn_t, xc_t, va_idx_t, batch_size=2048, use_amp=use_amp))
            if pm["pr_auc"] > best_pr + 1e-5:
                best_pr, best_m, no_imp = float(pm["pr_auc"]), pm, 0
            else:
                no_imp += 1
                if no_imp >= PATIENCE:
                    break
        print(f"  [fed_gat_enc_top70 s={seed}] PR={best_m['pr_auc']:.4f} ROC={best_m['roc_auc']:.4f} Rec@1%={best_m['recall_at_1pct_fpr']:.4f}", flush=True)
        rows.append({"config": "fed_gat_enc_top70", "n_num": k_keep, "seed": seed, "val_pr_auc": best_m["pr_auc"], "val_roc_auc": best_m["roc_auc"], "val_rec1fpr": best_m["recall_at_1pct_fpr"]})

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "p5_iter2_gat_feat_runs.csv", index=False)
    print(f"\nfed_gat_enc_top70: PR={df['val_pr_auc'].mean():.4f} ± {df['val_pr_auc'].std(ddof=1):.4f} (vs v1_fed_all88 0.5348, diff={df['val_pr_auc'].mean() - 0.534820:+.4f})")


if __name__ == "__main__":
    run_p5_iter2()
