# Causal Entity Graph Report (`v1`)

Every edge points strictly from an earlier transaction (`TransactionDT[src] < TransactionDT[dst]`).
Slot `0` is always a self-loop (`etype=4`, `mask=True`, `log_dt=0.0`).

## Train-Only Graph Statistics (`273,000` train nodes)
- Total entity edges (non-self): **2,017,896**
- Mean / p95 incoming entity degree: **7.39** / **18.0**
- Isolated train node share: **0.2119** (21.19%)
- Train base fraud rate: **0.0333**
- Overall edge homophily `P(y_src == y_dst)`: **0.9744**
- Overall `P(y_src=1 | y_dst=1)`: **0.5325** (**15.99x** base rate)
- Generic device keys (>1% of train) blocked: **2** (`Windows|chrome 63.0|1920x1080, iOS Device|mobile safari 11.0|1334x750`)

| Edge Type | Key | Max In | Train Edges | Nodes w/ Edge | Homophily | `P(src=1 | dst=1)` | Lift vs Base |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 (`uid`) | uid | 10 | 479,868 | 48.19% | 0.9889 | 0.8430 | 25.32x |
| 1 (`card1_addr1`) | card1_addr1 | 5 | 951,566 | 78.81% | 0.9684 | 0.3444 | 10.34x |
| 2 (`device_id31_id33`) | device_id31_id33 | 5 | 0 | 0.00% | N/A | N/A | N/A |
| 3 (`pemail_addr1_card1`) | pemail_addr1_card1 | 5 | 586,462 | 54.92% | 0.9722 | 0.4471 | 13.43x |

## Edge-Type Ablation (`train -> val`, 1-hop Causal GAT Probe, 3 seeds)

| Config | Kept Types | Val PR-AUC (mean ± std) | Val ROC-AUC | Val Rec@1%FPR |
|---|---|---:|---:|---:|
| `all_types_0123` | `0,1,2,3` | 0.5173 ± 0.0052 | 0.8730 | 0.4430 |
| `drop_type0_uid` | `1,2,3` | 0.5174 ± 0.0087 | 0.8735 | 0.4392 |
| `drop_type1_card_addr` | `0,2,3` | 0.5170 ± 0.0028 | 0.8722 | 0.4391 |
| `drop_type2_device` | `0,1,3` | 0.5225 ± 0.0089 | 0.8752 | 0.4467 |
| `drop_type3_pemail` | `0,1,2` | 0.5180 ± 0.0019 | 0.8720 | 0.4396 |
| `self_only_no_edges` | `` | 0.5223 ± 0.0060 | 0.8787 | 0.4424 |

## Final Kept Edge Types & Honest Assessment
- Active edge types retained in `graph_v1.npz`: `[0, 1, 3]` (`uid`, `card1_addr1`, `pemail_addr1_card1`).
- **Device edge drop (`0.5225 ± 0.0089` vs `0.5173 ± 0.0052`):** Within seed variation (`+0.0052 < std 0.0089`); `Type 2` (`device_id31_id33`) was dropped by the automated threshold against `all_types_0123`'s std (`0.0052`), and it also had the lowest node coverage (`14.23%`) and lift (`9.80x`).
- **No-edge probe (`self_only_no_edges`):** Scored **`0.5223 ± 0.0060`** (`ROC-AUC 0.8787`), so entity edges showed **no measurable gain on `val` PR-AUC** over self-only in this 1-hop probe.

