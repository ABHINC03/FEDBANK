"""Framework-independent FedAvg server aggregation and P3 simulation loop (pure PyTorch).

Why this module exists:
- Implements exact sample-weighted FedAvg aggregation decoupled from any
  networking/simulation framework (usable standalone in Windows PowerShell and
  directly reusable in P4 non-IID, P5 FLTrust/attacks, and P6 client-level DP).
- Evaluates CausalGAT (imported unmodified from `src/model.py`) across 5 banks
  on `v1-fed` validation only (never reading test or monitor splits), using one
  global `pos_weight` from summed bank counts and resetting client optimizers
  every round.
- Compares E=1 and E=3 local epochs (3 seeds each) against P2 centralized and
  local-only baselines, saving curves, per-round logs, and summary tables.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import torch

from src.fed_client import (
    BankClientData,
    client_train_local,
    compute_global_pos_weight,
    load_bank_client_data,
)
from src.io import load_config, resolve_path
from src.metrics import evaluate_binary_predictions
from src.model import CausalGAT
from src.sampler import CausalNeighborSampler


SEEDS = (42, 43, 44)
LOCAL_EPOCHS_LIST = (1, 3)
MAX_ROUNDS = 50
PATIENCE = 8
D_MODEL = 128
N_LAYERS = 3
N_HEADS = 4
N_ETYPES = 5
DROPOUT = 0.3
LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 1024
GRAD_CLIP = 1.0
FANOUTS = (10, 5, 3)


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _get_peak_rss_mb() -> float:
    mi = psutil.Process().memory_info()
    peak_bytes = getattr(mi, "peak_wset", mi.rss)
    return float(max(peak_bytes, mi.rss) / (1024**2))


def fedavg_aggregate(
    client_states: list[dict[str, torch.Tensor]],
    client_weights: list[float],
) -> dict[str, torch.Tensor]:
    """Compute sample-weighted FedAvg across client state dicts in float64 precision."""
    assert len(client_states) >= 1 and len(client_states) == len(client_weights)
    total_w = float(sum(client_weights))
    assert total_w > 0.0, "Total aggregation weight must be positive"
    norm_w = [float(w) / total_w for w in client_weights]

    ref_state = client_states[0]
    agg: dict[str, torch.Tensor] = {}
    for k, ref_t in ref_state.items():
        if ref_t.is_floating_point():
            acc = torch.zeros_like(ref_t, dtype=torch.float64, device="cpu")
            for st, w in zip(client_states, norm_w):
                acc.add_(st[k].detach().cpu().to(torch.float64), alpha=w)
            agg[k] = acc.to(ref_t.dtype)
        else:
            agg[k] = ref_t.detach().cpu().clone()
    return agg


@torch.no_grad()
def evaluate_pooled_and_per_bank(
    model: CausalGAT,
    sampler: CausalNeighborSampler,
    x_num_t: torch.Tensor,
    x_cat_t: torch.Tensor,
    va_idx_t: torch.Tensor,
    y_va_np: np.ndarray,
    va_bank_ids: np.ndarray,
    batch_size: int = 2048,
    use_amp: bool = True,
) -> tuple[dict[str, float], dict[int, float]]:
    """Evaluate CausalGAT on pooled val and compute per-bank val PR-AUC."""
    model.eval()
    device_type = x_num_t.device.type
    probs_parts = []
    for start in range(0, len(va_idx_t), batch_size):
        b_nodes = va_idx_t[start : start + batch_size]
        in_nodes, blocks = sampler.sample_blocks(b_nodes)
        with torch.amp.autocast(device_type, enabled=use_amp and device_type == "cuda"):
            logits = model(x_num_t[in_nodes], x_cat_t[in_nodes], blocks)
        probs_parts.append(torch.sigmoid(logits.float()).cpu().numpy())
    probs = np.concatenate(probs_parts)

    pooled_metrics = evaluate_binary_predictions(y_va_np, probs)
    per_bank_pr: dict[int, float] = {}
    for bid in sorted(np.unique(va_bank_ids).tolist()):
        sel = va_bank_ids == bid
        per_bank_pr[int(bid)] = float(evaluate_binary_predictions(y_va_np[sel], probs[sel])["pr_auc"])
    return pooled_metrics, per_bank_pr


def run_fedavg_single_seed(
    clients: list[BankClientData],
    pooled_eval: dict[str, Any],
    vocab_sizes: list[int],
    num_features: int,
    local_epochs: int,
    seed: int,
    max_rounds: int = MAX_ROUNDS,
    patience: int = PATIENCE,
    save_ckpt_path: Path | None = None,
) -> dict[str, Any]:
    """Run one FedAvg training curve across all participating clients with val early stop."""
    _set_seed(seed)
    device = pooled_eval["x_num"].device
    use_amp = device.type == "cuda"

    global_pos_weight, total_pos, total_neg = compute_global_pos_weight(clients)

    def _make_model() -> CausalGAT:
        return CausalGAT(
            num_features=num_features,
            vocab_sizes=vocab_sizes,
            d_model=D_MODEL,
            n_layers=N_LAYERS,
            n_heads=N_HEADS,
            n_etypes=N_ETYPES,
            dropout=DROPOUT,
        )

    global_model = _make_model().to(device)
    global_state = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()}

    if use_amp:
        torch.cuda.reset_peak_memory_stats(device)

    best_pr = -1.0
    best_round = 0
    best_metrics: dict[str, float] = {}
    best_per_bank_pr: dict[int, float] = {}
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    round_rows: list[dict[str, Any]] = []

    for rnd in range(1, max_rounds + 1):
        t0 = time.perf_counter()
        updates = []
        for client in clients:
            round_seed = seed * 10000 + rnd * 100 + client.bank_id
            upd = client_train_local(
                global_state=global_state,
                client=client,
                model_factory=_make_model,
                local_epochs=local_epochs,
                global_pos_weight=global_pos_weight,
                lr=LR,
                weight_decay=WEIGHT_DECAY,
                batch_size=BATCH_SIZE,
                grad_clip=GRAD_CLIP,
                round_seed=round_seed,
                use_amp=use_amp,
                device=device,
            )
            updates.append(upd)

        global_state = fedavg_aggregate(
            [u.state_dict for u in updates],
            [float(u.n_samples) for u in updates],
        )
        global_model.load_state_dict({k: v.to(device) for k, v in global_state.items()})

        pooled_m, per_bank_pr = evaluate_pooled_and_per_bank(
            global_model,
            pooled_eval["sampler"],
            pooled_eval["x_num"],
            pooled_eval["x_cat"],
            pooled_eval["va_idx_t"],
            pooled_eval["y_va_np"],
            pooled_eval["va_bank_ids"],
            batch_size=2048,
            use_amp=use_amp,
        )
        if use_amp:
            torch.cuda.synchronize(device)
        sec = time.perf_counter() - t0

        update_norms = {u.bank_id: u.delta_l2_norm for u in updates}
        mean_norm = float(np.mean(list(update_norms.values())))
        mean_loss = float(np.average([u.mean_loss for u in updates], weights=[u.n_samples for u in updates]))

        rrow: dict[str, Any] = {
            "local_epochs": int(local_epochs),
            "seed": int(seed),
            "round": int(rnd),
            "train_loss": mean_loss,
            "pooled_val_pr_auc": float(pooled_m["pr_auc"]),
            "pooled_val_roc_auc": float(pooled_m["roc_auc"]),
            "pooled_val_rec1fpr": float(pooled_m["recall_at_1pct_fpr"]),
            "mean_update_norm": mean_norm,
            "sec_per_round": float(sec),
        }
        for bid in range(5):
            rrow[f"bank_{bid}_val_pr_auc"] = float(per_bank_pr[bid])
            rrow[f"bank_{bid}_update_norm"] = float(update_norms[bid])
        round_rows.append(rrow)

        if rnd <= 3 or rnd % 5 == 0 or pooled_m["pr_auc"] > best_pr:
            print(
                f"  [FedAvg E={local_epochs} s={seed} r={rnd:02d}] "
                f"loss={mean_loss:.4f} PR={pooled_m['pr_auc']:.4f} ROC={pooled_m['roc_auc']:.4f} "
                f"Rec@1%={pooled_m['recall_at_1pct_fpr']:.4f} unorm={mean_norm:.2f} sec={sec:.2f}",
                flush=True,
            )

        if pooled_m["pr_auc"] > best_pr + 1e-5:
            best_pr = float(pooled_m["pr_auc"])
            best_round = rnd
            best_metrics = pooled_m
            best_per_bank_pr = per_bank_pr
            best_state = {k: v.clone() for k, v in global_state.items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    peak_gpu_mb = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if use_amp else 0.0
    peak_ram_mb = _get_peak_rss_mb()

    assert best_state is not None
    if save_ckpt_path is not None:
        save_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, save_ckpt_path)

    return {
        "local_epochs": int(local_epochs),
        "seed": int(seed),
        "global_pos_weight": global_pos_weight,
        "total_pos": total_pos,
        "total_neg": total_neg,
        "best_round": int(best_round),
        "rounds_run": int(len(round_rows)),
        "best_metrics": best_metrics,
        "best_per_bank_pr": best_per_bank_pr,
        "mean_sec_per_round": float(np.mean([r["sec_per_round"] for r in round_rows])),
        "peak_gpu_mb": peak_gpu_mb,
        "peak_ram_mb": peak_ram_mb,
        "round_rows": round_rows,
    }


def _plot_fedavg_curves(
    rounds_df: pd.DataFrame,
    cent_pr: float,
    local_pr: float,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for e_val, color in [(1, "#1f77b4"), (3, "#d62728")]:
        sub = rounds_df[rounds_df["local_epochs"] == e_val]
        grouped = sub.groupby("round")["pooled_val_pr_auc"].agg(["mean", "std"]).reset_index()
        x = grouped["round"].to_numpy()
        y = grouped["mean"].to_numpy()
        s = grouped["std"].fillna(0.0).to_numpy()
        ax.plot(x, y, marker="o", markersize=3, linewidth=1.8, color=color, label=f"FedAvg (E={e_val})")
        ax.fill_between(x, y - s, y + s, alpha=0.18, color=color)

    ax.axhline(cent_pr, color="#2ca02c", linestyle="--", linewidth=1.5, label=f"Centralized GAT ({cent_pr:.4f})")
    ax.axhline(local_pr, color="#7f7f7f", linestyle=":", linewidth=1.5, label=f"Local-only mean ({local_pr:.4f})")
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Pooled Val PR-AUC")
    ax.set_title("Phase 2 P3: FedAvg CausalGAT Validation PR-AUC vs Rounds (v1-fed, 3 seeds)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_p3_fedavg(save_outputs: bool = True) -> dict[str, Any]:
    """Execute P3: FedAvg (E=1 and E=3, 3 seeds each) on v1-fed val only and compare to P2."""
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    fed_proc_dir = proc_dir / "v1_fed"
    fed_art_dir = resolve_path(cfg["paths"]["artifacts_dir"]) / "v1_fed"
    fed_rep_dir = resolve_path(cfg["paths"]["reports_dir"]) / "fed"
    ckpt_dir = resolve_path(cfg["paths"]["artifacts_dir"]) / "checkpoints" / "p3"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"P3 FedAvg running on device={device} (CUDA={torch.cuda.is_available()})", flush=True)

    meta = pd.read_parquet(proc_dir / "meta.parquet")
    feat_info = json.loads((fed_art_dir / "features.json").read_text(encoding="utf-8"))
    vocab_info = json.loads((fed_art_dir / "vocab.json").read_text(encoding="utf-8"))
    vocab_sizes = [vocab_info["vocab_sizes"][c] for c in feat_info["cat_features"]]

    splits = meta["split"].to_numpy(dtype=str)
    va_idx_all = np.flatnonzero(splits == "val")
    n_tv = int(va_idx_all.max()) + 1
    assert np.all(splits[:n_tv] != "test") and np.all(splits[:n_tv] != "monitor")

    X_num_tv = np.load(fed_proc_dir / "X_num.npy")[:n_tv]
    X_cat_tv = np.load(fed_proc_dir / "X_cat.npy")[:n_tv]
    y_tv = np.load(fed_proc_dir / "y.npy")[:n_tv]
    bank_ids_tv = meta["bank_id"].to_numpy(dtype=np.int8)[:n_tv]
    splits_tv = splits[:n_tv]

    g_v1 = np.load(proc_dir / "graph_v1.npz")
    pooled_eval = {
        "x_num": torch.from_numpy(np.ascontiguousarray(X_num_tv, dtype=np.float32)).to(device),
        "x_cat": torch.from_numpy(np.ascontiguousarray(X_cat_tv, dtype=np.int64)).to(device),
        "va_idx_t": torch.from_numpy(va_idx_all).to(device),
        "y_va_np": y_tv[va_idx_all],
        "va_bank_ids": bank_ids_tv[va_idx_all],
        "sampler": CausalNeighborSampler(
            torch.from_numpy(np.ascontiguousarray(g_v1["nbr"][:n_tv], dtype=np.int64)).to(device),
            torch.from_numpy(np.ascontiguousarray(g_v1["etype"][:n_tv], dtype=np.int64)).to(device),
            torch.from_numpy(np.ascontiguousarray(g_v1["mask"][:n_tv], dtype=bool)).to(device),
            torch.from_numpy(np.ascontiguousarray(g_v1["log_dt"][:n_tv], dtype=np.float32)).to(device),
            fanouts=FANOUTS,
        ),
    }

    clients = [
        load_bank_client_data(
            bank_id=bid,
            X_num_tv=X_num_tv,
            X_cat_tv=X_cat_tv,
            y_tv=y_tv,
            splits_tv=splits_tv,
            graph_bank_path=fed_proc_dir / f"graph_bank_{bid}.npz",
            n_tv=n_tv,
            device=device,
            fanouts=FANOUTS,
        )
        for bid in range(5)
    ]
    g_pw, total_pos, total_neg = compute_global_pos_weight(clients)
    print(
        f"Loaded 5 bank clients (train={[c.n_train for c in clients]}, "
        f"total_pos={total_pos}, total_neg={total_neg}, global_pos_weight={g_pw:.4f})",
        flush=True,
    )

    p2_df = pd.read_csv(fed_rep_dir / "p2_summary.csv")
    cent_pr = float(p2_df[(p2_df["setting"] == "centralized") & (p2_df["model"] == "CausalGAT")]["pooled_pr_auc_mean"].iloc[0])
    local_pr = float(p2_df[(p2_df["setting"] == "local_only_mean_over_banks") & (p2_df["model"] == "CausalGAT")]["pooled_pr_auc_mean"].iloc[0])

    all_round_rows: list[dict[str, Any]] = []
    run_rows: list[dict[str, Any]] = []

    for e_val in LOCAL_EPOCHS_LIST:
        print(f"\n=== P3 FedAvg E={e_val} (5 banks, 3 seeds) ===", flush=True)
        for seed in SEEDS:
            res = run_fedavg_single_seed(
                clients=clients,
                pooled_eval=pooled_eval,
                vocab_sizes=vocab_sizes,
                num_features=int(X_num_tv.shape[1]),
                local_epochs=e_val,
                seed=seed,
                max_rounds=MAX_ROUNDS,
                patience=PATIENCE,
                save_ckpt_path=ckpt_dir / f"fedavg_E{e_val}_s{seed}.pt",
            )
            all_round_rows.extend(res["round_rows"])
            r_summary: dict[str, Any] = {
                "local_epochs": int(e_val),
                "seed": int(seed),
                "global_pos_weight": float(res["global_pos_weight"]),
                "best_round": int(res["best_round"]),
                "rounds_run": int(res["rounds_run"]),
                "pooled_val_pr_auc": float(res["best_metrics"]["pr_auc"]),
                "pooled_val_roc_auc": float(res["best_metrics"]["roc_auc"]),
                "pooled_val_rec1fpr": float(res["best_metrics"]["recall_at_1pct_fpr"]),
                "mean_sec_per_round": float(res["mean_sec_per_round"]),
                "peak_gpu_mb": float(res["peak_gpu_mb"]),
                "peak_ram_mb": float(res["peak_ram_mb"]),
            }
            for bid in range(5):
                r_summary[f"bank_{bid}_val_pr_auc"] = float(res["best_per_bank_pr"][bid])
            run_rows.append(r_summary)

    rounds_df = pd.DataFrame(all_round_rows)
    runs_df = pd.DataFrame(run_rows)

    summary_rows: list[dict[str, Any]] = []
    for e_val in LOCAL_EPOCHS_LIST:
        sub = runs_df[runs_df["local_epochs"] == e_val]
        pr_m = float(sub["pooled_val_pr_auc"].mean())
        pr_s = float(sub["pooled_val_pr_auc"].std(ddof=1))
        roc_m = float(sub["pooled_val_roc_auc"].mean())
        roc_s = float(sub["pooled_val_roc_auc"].std(ddof=1))
        rec_m = float(sub["pooled_val_rec1fpr"].mean())
        rec_s = float(sub["pooled_val_rec1fpr"].std(ddof=1))
        srow: dict[str, Any] = {
            "setting": f"FedAvg_E{e_val}",
            "local_epochs": int(e_val),
            "pooled_val_pr_auc_mean": pr_m,
            "pooled_val_pr_auc_std": pr_s,
            "pooled_val_roc_auc_mean": roc_m,
            "pooled_val_roc_auc_std": roc_s,
            "pooled_val_rec1fpr_mean": rec_m,
            "pooled_val_rec1fpr_std": rec_s,
            "gap_vs_centralized": pr_m - cent_pr,
            "gap_vs_local_only": pr_m - local_pr,
            "best_round_mean": float(sub["best_round"].mean()),
            "sec_per_round_mean": float(sub["mean_sec_per_round"].mean()),
            "peak_gpu_mb_max": float(sub["peak_gpu_mb"].max()),
            "peak_ram_mb_max": float(sub["peak_ram_mb"].max()),
        }
        for bid in range(5):
            srow[f"bank_{bid}_val_pr_auc_mean"] = float(sub[f"bank_{bid}_val_pr_auc"].mean())
        summary_rows.append(srow)

    summary_df = pd.DataFrame(summary_rows)
    payload = {
        "device": str(device),
        "simulation_backend": "plain PyTorch (framework-independent client/server functions)",
        "global_pos_weight": g_pw,
        "total_pos_train": total_pos,
        "total_neg_train": total_neg,
        "optimizer_reset_each_round": True,
        "p2_references": {
            "centralized_gat_val_pr_auc": cent_pr,
            "local_only_gat_pooled_val_pr_auc": local_pr,
        },
        "hyperparams": {
            "d_model": D_MODEL,
            "n_layers": N_LAYERS,
            "n_heads": N_HEADS,
            "n_etypes": N_ETYPES,
            "dropout": DROPOUT,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "batch_size": BATCH_SIZE,
            "max_rounds": MAX_ROUNDS,
            "patience": PATIENCE,
            "grad_clip": GRAD_CLIP,
            "fanouts": list(FANOUTS),
            "seeds": list(SEEDS),
        },
        "summary": summary_rows,
    }

    if save_outputs:
        fed_rep_dir.mkdir(parents=True, exist_ok=True)
        rounds_df.to_csv(fed_rep_dir / "p3_fedavg_rounds.csv", index=False)
        runs_df.to_csv(fed_rep_dir / "p3_fedavg_runs.csv", index=False)
        summary_df.to_csv(fed_rep_dir / "p3_fedavg_summary.csv", index=False)
        (fed_rep_dir / "p3_fedavg_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        _plot_fedavg_curves(rounds_df, cent_pr, local_pr, fed_rep_dir / "p3_fedavg_curves.png")

    print("\n=== P3 FedAvg Per-Seed Runs ===")
    print(runs_df.to_string(index=False))
    print("\n=== P3 FedAvg Summary vs P2 ===")
    print(summary_df.to_string(index=False))
    return payload


if __name__ == "__main__":
    run_p3_fedavg(save_outputs=True)
