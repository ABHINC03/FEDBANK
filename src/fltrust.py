"""Phase 2 P5 Byzantine attacks, FLTrust server aggregation, and coordinate-wise median.

Why this module exists:
- Evaluates robustness of federated CausalGAT (mild `bank_id` split, `v1-fed`,
  val only) under 1 and 2 malicious banks out of 5 across three attacks:
  `label_flip`, `sign_flip_scaled` (-5x client update), and `random_noise`.
- Implements FLTrust using a clean server-held root dataset taken strictly from
  the earliest 2,000 `train` rows (removed from every client's training data):
  each round, the server takes one reference step `g0` on the root data,
  computes `trust_i = ReLU(cosine(g_i, g0))`, rescales each client update `g_i`
  to `||g0||`, and aggregates via trust-weighted average.
- Also provides coordinate-wise median aggregation as an optional Byzantine
  baseline alongside FedAvg and FLTrust.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.fed_client import (
    BankClientData,
    ClientUpdate,
    compute_global_pos_weight,
    compute_state_delta_norm,
    load_bank_client_data,
)
from src.fed_server import (
    BATCH_SIZE,
    D_MODEL,
    DROPOUT,
    FANOUTS,
    GRAD_CLIP,
    LR,
    MAX_ROUNDS,
    N_ETYPES,
    N_HEADS,
    N_LAYERS,
    PATIENCE,
    SEEDS,
    WEIGHT_DECAY,
    evaluate_pooled_and_per_bank,
    fedavg_aggregate,
)
from src.io import load_config, resolve_path
from src.model import CausalGAT
from src.sampler import CausalNeighborSampler


ROOT_SIZE = 2000
SIGN_FLIP_SCALE = -5.0
NOISE_SCALE_MULT = 5.0


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _float_keys(state: dict[str, torch.Tensor]) -> list[str]:
    return [k for k, v in state.items() if v.is_floating_point()]


def _state_diff_to_vec(
    local_state: dict[str, torch.Tensor],
    global_state: dict[str, torch.Tensor],
    keys: list[str],
) -> torch.Tensor:
    parts = [
        (local_state[k].detach().cpu().to(torch.float64) - global_state[k].detach().cpu().to(torch.float64)).reshape(-1)
        for k in keys
    ]
    return torch.cat(parts, dim=0)


def _apply_vec_to_state(
    global_state: dict[str, torch.Tensor],
    delta_vec: torch.Tensor,
    keys: list[str],
) -> dict[str, torch.Tensor]:
    out = {k: v.detach().cpu().clone() for k, v in global_state.items()}
    offset = 0
    for k in keys:
        ref = global_state[k]
        numel = ref.numel()
        chunk = delta_vec[offset : offset + numel].reshape(ref.shape).to(ref.dtype)
        out[k] = ref.detach().cpu() + chunk
        offset += numel
    return out


def fltrust_aggregate(
    global_state: dict[str, torch.Tensor],
    client_states: list[dict[str, torch.Tensor]],
    root_state: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Aggregate client updates via FLTrust (ReLU cosine trust + norm rescaling to ||g0||)."""
    assert len(client_states) >= 1
    keys = _float_keys(global_state)
    g0 = _state_diff_to_vec(root_state, global_state, keys)
    g0_norm = float(torch.linalg.vector_norm(g0).item())

    trusts: list[float] = []
    raw_cosines: list[float] = []
    raw_norms: list[float] = []
    normalized_updates: list[torch.Tensor] = []

    for st in client_states:
        gi = _state_diff_to_vec(st, global_state, keys)
        gi_norm = float(torch.linalg.vector_norm(gi).item())
        raw_norms.append(gi_norm)
        if gi_norm <= 1e-12 or g0_norm <= 1e-12:
            raw_cosines.append(0.0)
            trusts.append(0.0)
            normalized_updates.append(torch.zeros_like(g0))
            continue
        cos_val = float(torch.dot(gi, g0).item() / (gi_norm * g0_norm))
        trust_val = max(0.0, cos_val)
        raw_cosines.append(cos_val)
        trusts.append(trust_val)
        normalized_updates.append(gi * (g0_norm / gi_norm))

    trust_sum = float(sum(trusts))
    if trust_sum <= 1e-12:
        agg_state = {k: v.detach().cpu().clone() for k, v in global_state.items()}
    else:
        g_agg = torch.zeros_like(g0)
        for t_val, gi_n in zip(trusts, normalized_updates):
            if t_val > 0.0:
                g_agg.add_(gi_n, alpha=t_val / trust_sum)
        agg_state = _apply_vec_to_state(global_state, g_agg, keys)

    info = {
        "g0_norm": g0_norm,
        "trust_scores": trusts,
        "raw_cosines": raw_cosines,
        "raw_update_norms": raw_norms,
        "trust_sum": trust_sum,
    }
    return agg_state, info


def coord_median_aggregate(
    global_state: dict[str, torch.Tensor],
    client_states: list[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Coordinate-wise median aggregation over client state deltas."""
    assert len(client_states) >= 1
    out = {k: v.detach().cpu().clone() for k, v in global_state.items()}
    for k, gv in global_state.items():
        if gv.is_floating_point():
            gv_cpu = gv.detach().cpu().to(torch.float32)
            deltas = torch.stack([st[k].detach().cpu().to(torch.float32) - gv_cpu for st in client_states], dim=0)
            med_delta = torch.median(deltas, dim=0).values
            out[k] = (gv_cpu + med_delta).to(gv.dtype)
    return out


def compute_root_update(
    global_state: dict[str, torch.Tensor],
    model_factory: Any,
    root_x_num: torch.Tensor,
    root_x_cat: torch.Tensor,
    root_y_t: torch.Tensor,
    root_idx_t: torch.Tensor,
    root_sampler: CausalNeighborSampler,
    global_pos_weight: float,
    lr: float = LR,
    weight_decay: float = WEIGHT_DECAY,
    grad_clip: float = GRAD_CLIP,
    use_amp: bool = True,
    device: torch.device | None = None,
) -> dict[str, torch.Tensor]:
    """Compute one server optimizer step on the clean root dataset (gradient-accumulated cleanly)."""
    dev = root_x_num.device if device is None else device
    amp_enabled = bool(use_amp and dev.type == "cuda")

    model = model_factory().to(dev)
    model.load_state_dict({k: v.to(dev) for k, v in global_state.items()})
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([global_pos_weight], dtype=torch.float32, device=dev)
    )
    optimizer.zero_grad(set_to_none=True)

    # Accumulate across chunks of 1024 so 1 single optimizer step covers all root rows cleanly in < 700 MB VRAM.
    n_root = len(root_idx_t)
    chunk = 1024
    for start in range(0, n_root, chunk):
        end = min(start + chunk, n_root)
        b_nodes = root_idx_t[start:end]
        b_y = root_y_t[start:end]
        in_nodes, blocks = root_sampler.sample_blocks(b_nodes)
        weight = float(end - start) / float(n_root)
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            logits = model(root_x_num[in_nodes], root_x_cat[in_nodes], blocks)
            loss = criterion(logits, b_y) * weight
        loss.backward()

    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def apply_byzantine_attack(
    global_state: dict[str, torch.Tensor],
    honest_state: dict[str, torch.Tensor],
    attack_type: str,
    rng_seed: int,
) -> dict[str, torch.Tensor]:
    """Apply update-level poisoning (`sign_flip_scaled`, `random_noise`) on a malicious client."""
    if attack_type == "sign_flip_scaled":
        out: dict[str, torch.Tensor] = {}
        for k, gv in global_state.items():
            if gv.is_floating_point():
                gv_c = gv.detach().cpu().to(torch.float32)
                hv_c = honest_state[k].detach().cpu().to(torch.float32)
                out[k] = (gv_c + SIGN_FLIP_SCALE * (hv_c - gv_c)).to(gv.dtype)
            else:
                out[k] = honest_state[k].detach().cpu().clone()
        return out

    if attack_type == "random_noise":
        gen = torch.Generator(device="cpu").manual_seed(int(rng_seed))
        keys = _float_keys(global_state)
        base_norm = float(torch.linalg.vector_norm(_state_diff_to_vec(honest_state, global_state, keys)).item())
        target_norm = max(base_norm, 1.0) * NOISE_SCALE_MULT
        raw_parts = [torch.randn(global_state[k].shape, generator=gen, dtype=torch.float32) for k in keys]
        raw_norm = math.sqrt(sum(float(torch.sum(p * p).item()) for p in raw_parts))
        scale = target_norm / max(raw_norm, 1e-12)
        out = {k: v.detach().cpu().clone() for k, v in global_state.items()}
        for k, p in zip(keys, raw_parts):
            out[k] = (global_state[k].detach().cpu().to(torch.float32) + p * scale).to(global_state[k].dtype)
        return out

    return honest_state


def _client_train_step_with_optional_flip(
    global_state: dict[str, torch.Tensor],
    client: BankClientData,
    model_factory: Any,
    global_pos_weight: float,
    flip_labels: bool,
    round_seed: int,
    device: torch.device,
) -> ClientUpdate:
    from src.fed_client import client_train_local

    if not flip_labels:
        return client_train_local(
            global_state=global_state,
            client=client,
            model_factory=model_factory,
            local_epochs=1,
            global_pos_weight=global_pos_weight,
            lr=LR,
            weight_decay=WEIGHT_DECAY,
            batch_size=BATCH_SIZE,
            grad_clip=GRAD_CLIP,
            round_seed=round_seed,
            use_amp=device.type == "cuda",
            device=device,
        )

    flipped_client = BankClientData(
        bank_id=client.bank_id,
        x_num=client.x_num,
        x_cat=client.x_cat,
        y_tr_t=1.0 - client.y_tr_t,
        tr_idx_t=client.tr_idx_t,
        n_train=client.n_train,
        n_pos=client.n_neg,
        n_neg=client.n_pos,
        sampler=client.sampler,
    )
    return client_train_local(
        global_state=global_state,
        client=flipped_client,
        model_factory=model_factory,
        local_epochs=1,
        global_pos_weight=global_pos_weight,
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        batch_size=BATCH_SIZE,
        grad_clip=GRAD_CLIP,
        round_seed=round_seed,
        use_amp=device.type == "cuda",
        device=device,
    )


def _load_bank_client_excluding_root(
    bank_id: int,
    X_num_tv: np.ndarray,
    X_cat_tv: np.ndarray,
    y_tv: np.ndarray,
    splits_tv: np.ndarray,
    graph_bank_path: Path,
    n_tv: int,
    root_global_set: set[int],
    device: torch.device,
) -> BankClientData:
    """Load bank client strictly excluding server root rows from client training."""
    bg = np.load(graph_bank_path)
    gids = bg["global_node_ids"]
    gids_tv = gids[gids < n_tv]
    n_b_tv = len(gids_tv)

    b_splits = splits_tv[gids_tv]
    in_root = np.array([int(g) in root_global_set for g in gids_tv], dtype=bool)
    b_tr_local = np.flatnonzero((b_splits == "train") & (~in_root))
    y_tr_np = y_tv[gids_tv[b_tr_local]]

    bnbr = torch.from_numpy(np.ascontiguousarray(bg["nbr"][:n_b_tv], dtype=np.int64)).to(device)
    bet = torch.from_numpy(np.ascontiguousarray(bg["etype"][:n_b_tv], dtype=np.int64)).to(device)
    bmk = torch.from_numpy(np.ascontiguousarray(bg["mask"][:n_b_tv], dtype=bool)).to(device)
    bdt = torch.from_numpy(np.ascontiguousarray(bg["log_dt"][:n_b_tv], dtype=np.float32)).to(device)

    return BankClientData(
        bank_id=int(bank_id),
        x_num=torch.from_numpy(np.ascontiguousarray(X_num_tv[gids_tv], dtype=np.float32)).to(device),
        x_cat=torch.from_numpy(np.ascontiguousarray(X_cat_tv[gids_tv], dtype=np.int64)).to(device),
        y_tr_t=torch.from_numpy(np.ascontiguousarray(y_tr_np, dtype=np.float32)).to(device),
        tr_idx_t=torch.from_numpy(b_tr_local).to(device),
        n_train=int(len(b_tr_local)),
        n_pos=int(y_tr_np.sum()),
        n_neg=int(len(y_tr_np) - int(y_tr_np.sum())),
        sampler=CausalNeighborSampler(bnbr, bet, bmk, bdt, fanouts=FANOUTS),
    )


def run_p5_byzantine_fltrust(save_outputs: bool = True) -> dict[str, Any]:
    """Run P5: 0/1/2 malicious banks x 3 attacks x (FedAvg, FLTrust, CoordMedian) on mild bank_id split."""
    cfg = load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_dir"])
    fed_proc_dir = proc_dir / "v1_fed"
    fed_art_dir = resolve_path(cfg["paths"]["artifacts_dir"]) / "v1_fed"
    fed_rep_dir = resolve_path(cfg["paths"]["reports_dir"]) / "fed"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    meta = pd.read_parquet(proc_dir / "meta.parquet")
    feat_info = json.loads((fed_art_dir / "features.json").read_text(encoding="utf-8"))
    vocab_info = json.loads((fed_art_dir / "vocab.json").read_text(encoding="utf-8"))
    vocab_sizes = [vocab_info["vocab_sizes"][c] for c in feat_info["cat_features"]]

    splits = meta["split"].to_numpy(dtype=str)
    tr_idx_all = np.flatnonzero(splits == "train")
    va_idx_all = np.flatnonzero(splits == "val")
    n_tv = int(va_idx_all.max()) + 1
    assert np.all(splits[:n_tv] != "test") and np.all(splits[:n_tv] != "monitor")

    X_num_tv = np.load(fed_proc_dir / "X_num.npy")[:n_tv]
    X_cat_tv = np.load(fed_proc_dir / "X_cat.npy")[:n_tv]
    y_tv = np.load(fed_proc_dir / "y.npy")[:n_tv]
    bank_ids_tv = meta["bank_id"].to_numpy(dtype=np.int8)[:n_tv]
    splits_tv = splits[:n_tv]
    dts_tv = meta["TransactionDT"].to_numpy(dtype=np.int64)[:n_tv]

    # Root set: earliest 2,000 train rows, strictly removed from client training data.
    root_idx = tr_idx_all[:ROOT_SIZE]
    root_global_set = set(int(i) for i in root_idx.tolist())
    root_info = {
        "n_rows": int(len(root_idx)),
        "global_idx_start": int(root_idx[0]),
        "global_idx_end": int(root_idx[-1]),
        "dt_start": int(dts_tv[root_idx[0]]),
        "dt_end": int(dts_tv[root_idx[-1]]),
        "fraud_count": int(y_tv[root_idx].sum()),
        "fraud_rate": float(y_tv[root_idx].mean()),
        "removed_per_bank": {
            str(b): int((bank_ids_tv[root_idx] == b).sum()) for b in range(5)
        },
    }
    print(f"P5 root set: {json.dumps(root_info)}", flush=True)

    g_v1 = np.load(proc_dir / "graph_v1.npz")
    x_num_t = torch.from_numpy(np.ascontiguousarray(X_num_tv, dtype=np.float32)).to(device)
    x_cat_t = torch.from_numpy(np.ascontiguousarray(X_cat_tv, dtype=np.int64)).to(device)
    pooled_sampler = CausalNeighborSampler(
        torch.from_numpy(np.ascontiguousarray(g_v1["nbr"][:n_tv], dtype=np.int64)).to(device),
        torch.from_numpy(np.ascontiguousarray(g_v1["etype"][:n_tv], dtype=np.int64)).to(device),
        torch.from_numpy(np.ascontiguousarray(g_v1["mask"][:n_tv], dtype=bool)).to(device),
        torch.from_numpy(np.ascontiguousarray(g_v1["log_dt"][:n_tv], dtype=np.float32)).to(device),
        fanouts=FANOUTS,
    )
    root_idx_t = torch.from_numpy(root_idx).to(device)
    root_y_t = torch.from_numpy(np.ascontiguousarray(y_tv[root_idx], dtype=np.float32)).to(device)
    va_idx_t = torch.from_numpy(va_idx_all).to(device)
    y_va_np = y_tv[va_idx_all]
    va_bank_ids = bank_ids_tv[va_idx_all]

    clients = [
        _load_bank_client_excluding_root(
            bid, X_num_tv, X_cat_tv, y_tv, splits_tv,
            fed_proc_dir / f"graph_bank_{bid}.npz", n_tv, root_global_set, device,
        )
        for bid in range(5)
    ]
    assert sum(c.n_train for c in clients) + len(root_idx) == len(tr_idx_all)
    global_pw, tot_pos, tot_neg = compute_global_pos_weight(clients)
    print(f"Clients after removing root: train={[c.n_train for c in clients]}, global_pw={global_pw:.4f}", flush=True)

    def _make_model() -> CausalGAT:
        return CausalGAT(
            num_features=int(X_num_tv.shape[1]),
            vocab_sizes=vocab_sizes,
            d_model=D_MODEL,
            n_layers=N_LAYERS,
            n_heads=N_HEADS,
            n_etypes=N_ETYPES,
            dropout=DROPOUT,
        )

    scenarios = [
        ("honest", []),
        ("label_flip", [0]),
        ("label_flip", [0, 1]),
        ("sign_flip_scaled", [0]),
        ("sign_flip_scaled", [0, 1]),
        ("random_noise", [0]),
        ("random_noise", [0, 1]),
    ]
    aggregators = ["FedAvg", "FLTrust", "CoordMedian"]

    run_rows: list[dict[str, Any]] = []
    trust_rows: list[dict[str, Any]] = []

    for attack_name, mal_banks in scenarios:
        n_mal = len(mal_banks)
        mal_set = set(mal_banks)
        for agg_name in aggregators:
            print(f"\n=== P5: agg={agg_name} attack={attack_name} n_mal={n_mal} mal={mal_banks} ===", flush=True)
            for seed in SEEDS:
                _set_seed(seed)
                global_model = _make_model().to(device)
                global_state = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()}

                best_pr = -1.0
                best_round = 0
                best_metrics: dict[str, float] = {}
                no_improve = 0
                r_times: list[float] = []
                last_metrics: dict[str, float] = {}

                for rnd in range(1, MAX_ROUNDS + 1):
                    t0 = time.perf_counter()
                    client_states: list[dict[str, torch.Tensor]] = []
                    client_weights: list[float] = []

                    for client in clients:
                        is_mal = client.bank_id in mal_set
                        r_seed = seed * 10000 + rnd * 100 + client.bank_id
                        upd = _client_train_step_with_optional_flip(
                            global_state=global_state,
                            client=client,
                            model_factory=_make_model,
                            global_pos_weight=global_pw,
                            flip_labels=(is_mal and attack_name == "label_flip"),
                            round_seed=r_seed,
                            device=device,
                        )
                        st = upd.state_dict
                        if is_mal and attack_name in ("sign_flip_scaled", "random_noise"):
                            st = apply_byzantine_attack(global_state, st, attack_name, r_seed + 777)
                        client_states.append(st)
                        client_weights.append(float(client.n_train))

                    if agg_name == "FedAvg":
                        global_state = fedavg_aggregate(client_states, client_weights)
                    elif agg_name == "CoordMedian":
                        global_state = coord_median_aggregate(global_state, client_states)
                    else:
                        root_state = compute_root_update(
                            global_state=global_state,
                            model_factory=_make_model,
                            root_x_num=x_num_t,
                            root_x_cat=x_cat_t,
                            root_y_t=root_y_t,
                            root_idx_t=root_idx_t,
                            root_sampler=pooled_sampler,
                            global_pos_weight=global_pw,
                            use_amp=use_amp,
                            device=device,
                        )
                        global_state, t_info = fltrust_aggregate(global_state, client_states, root_state)
                        trow: dict[str, Any] = {
                            "attack": attack_name,
                            "n_malicious": n_mal,
                            "seed": seed,
                            "round": rnd,
                            "g0_norm": t_info["g0_norm"],
                            "trust_sum": t_info["trust_sum"],
                        }
                        for b in range(5):
                            trow[f"trust_b{b}"] = t_info["trust_scores"][b]
                            trow[f"cos_b{b}"] = t_info["raw_cosines"][b]
                            trow[f"norm_b{b}"] = t_info["raw_update_norms"][b]
                        trust_rows.append(trow)

                    global_model.load_state_dict({k: v.to(device) for k, v in global_state.items()})
                    pm, _ = evaluate_pooled_and_per_bank(
                        global_model, pooled_sampler, x_num_t, x_cat_t,
                        va_idx_t, y_va_np, va_bank_ids, batch_size=2048, use_amp=use_amp,
                    )
                    if use_amp:
                        torch.cuda.synchronize(device)
                    r_times.append(time.perf_counter() - t0)
                    last_metrics = pm

                    if pm["pr_auc"] > best_pr + 1e-5:
                        best_pr = float(pm["pr_auc"])
                        best_round = rnd
                        best_metrics = pm
                        no_improve = 0
                    else:
                        no_improve += 1
                        if no_improve >= PATIENCE:
                            break

                print(
                    f"  [{agg_name} | {attack_name} k={n_mal} s={seed}] "
                    f"best_r={best_round}/{len(r_times)} PR={best_metrics['pr_auc']:.4f} "
                    f"ROC={best_metrics['roc_auc']:.4f} Rec@1%={best_metrics['recall_at_1pct_fpr']:.4f} "
                    f"last_PR={last_metrics['pr_auc']:.4f}",
                    flush=True,
                )
                run_rows.append(
                    {
                        "aggregator": agg_name,
                        "attack": attack_name,
                        "n_malicious": n_mal,
                        "mal_banks": str(mal_banks),
                        "seed": seed,
                        "best_round": best_round,
                        "rounds_run": len(r_times),
                        "pooled_val_pr_auc": float(best_metrics["pr_auc"]),
                        "pooled_val_roc_auc": float(best_metrics["roc_auc"]),
                        "pooled_val_rec1fpr": float(best_metrics["recall_at_1pct_fpr"]),
                        "last_round_pr_auc": float(last_metrics["pr_auc"]),
                        "mean_sec_per_round": float(np.mean(r_times)),
                    }
                )

            if save_outputs:
                fed_rep_dir.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(run_rows).to_csv(fed_rep_dir / "p5_runs.csv", index=False)
                if trust_rows:
                    pd.DataFrame(trust_rows).to_csv(fed_rep_dir / "p5_fltrust_trust_scores.csv", index=False)

    runs_df = pd.DataFrame(run_rows)
    trust_df = pd.DataFrame(trust_rows)
    summary_df = (
        runs_df.groupby(["attack", "n_malicious", "aggregator"], sort=False)
        .agg(
            pr_auc_mean=("pooled_val_pr_auc", "mean"),
            pr_auc_std=("pooled_val_pr_auc", "std"),
            roc_auc_mean=("pooled_val_roc_auc", "mean"),
            rec1fpr_mean=("pooled_val_rec1fpr", "mean"),
            last_pr_mean=("last_round_pr_auc", "mean"),
            best_round_mean=("best_round", "mean"),
        )
        .reset_index()
    )

    if save_outputs:
        summary_df.to_csv(fed_rep_dir / "p5_summary.csv", index=False)
        (fed_rep_dir / "p5_summary.json").write_text(
            json.dumps(
                {
                    "root_set": root_info,
                    "sign_flip_scale": SIGN_FLIP_SCALE,
                    "noise_scale_mult": NOISE_SCALE_MULT,
                    "global_pos_weight_no_root": global_pw,
                    "summary": summary_df.to_dict(orient="records"),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    print("\n=== P5 Summary ===")
    print(summary_df.to_string(index=False))
    return {"root_set": root_info, "summary": summary_df.to_dict(orient="records")}


if __name__ == "__main__":
    run_p5_byzantine_fltrust(save_outputs=True)
