# Improve P4 Summary (`improve-p4-gnn-dp`)

**Branched from:** `phase2-fed` (`262c058`; PR #2 untouched)  
**Scope:** Low-dimensional client-level DP-FedAvg strictly for **`CausalGAT`** (`v1-fed` `mild bank_id`, fixed `T` rounds, zero `val` early stopping, 3 seeds `42/43/44`, zero `test`/`monitor` access, `src/model.py` unmodified).

> **Privacy Scope & Assumptions:** Bank-level DP protects a **bank's participation** (not individual transactions). `ε_central` (`σ√5`, `δ=1e-5`, `q=1`) **assumes secure aggregation**; `ε_local` (`σ`) applies when the server inspects individual updates. Public warm-start uses a clean server-held `latest` root set strictly excluded from bank training (`ε=0` bank privacy cost).

## 1. Key Results (`v1-fed` `val`, 3 Seeds, Fixed Rounds)

| Root Set | Mode (`d` trainable) | `T` | `σ` | `C` | `ε_central`* | `ε_local` | Val PR-AUC | ROC-AUC | Rec@1%FPR |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,000 | `root_only_warm` (`0`) | 0 | 0.0 | — | `0.00` | `0.00` | `0.2558 ± 0.0261` | `0.6847` | `0.2351` |
| 2,000 | `head` (`129`) | 10 | 0.7 | 0.15 | `10.86` | `30.53` | `0.2686 ± 0.0200` | `0.7688` | `0.2243` |
| 2,000 | `head` (`129`) | 10 | 1.0 | 0.15 | `7.08` | `19.05` | `0.2504 ± 0.0320` | `0.7443` | `0.2161` |
| 5,000 | **`root_only_warm`** (`0`, ref) | 0 | 0.0 | — | `0.00` | `0.00` | `0.3472 ± 0.0112` | `0.7549` | `0.2991` |
| 5,000 | `full` (`445,717`, control) | 10 | 1.0 | 4.50 | `7.08` | `19.05` | **`0.0413 ± 0.0089`** | `0.5400` | `0.0058` |
| 5,000 | `head` (`129`, non-DP) | 10 | 0.0 | 0.15 | ∞ | ∞ | `0.3693 ± 0.0236` | `0.8191` | `0.3218` |
| 5,000 | **`head` (`129`)** | **5** | **0.7** | 0.15 | **`7.16`** | `19.30` | **`0.3532 ± 0.0105`** | `0.7859` | `0.3069` |
| 5,000 | **`head` (`129`)** | **5** | **0.5** | 0.15 | **`10.73`** | `30.11` | **`0.3663 ± 0.0078`** | `0.7998` | `0.3119` |
| 5,000 | **`head` (`129`)** | **10** | **0.5** | 0.15 | **`16.51`** | `48.75` | **`0.3565 ± 0.0082`** | **`0.8162`** | **`0.3220`** |
| 5,000 | `head` (`129`) | 10 | 0.7 | 0.15 | `10.86` | `30.53` | `0.3454 ± 0.0151` | `0.8066` | `0.3184` |
| 5,000 | `head` (`129`) | 10 | 1.0 | 0.15 | `7.08` | `19.05` | `0.3217 ± 0.0259` | `0.7827` | `0.3070` |

*Dimensional scaling ablation (Iter 1, `r=2000, T=10, σ=1.0, ε_c=7.08`): `full (445,717)` `0.0413` → `last_ffn_head (66,305)` `0.1304` → `norm2_head (385)` `0.1917` → `head (129)` `0.2146` (`91.4%` of non-DP ceiling `0.2348`).*

## 2. Target Assessment
- **`ε_central ≤ 20` with `CausalGAT` val PR-AUC `≥ 0.35`:** **PASS** on all 3 targeted settings:
  - `T=5, σ=0.7` (`ε_c = 7.16`): **`0.3532 ± 0.0105`**
  - `T=5, σ=0.5` (`ε_c = 10.73`): **`0.3663 ± 0.0078`** (**`+0.0191` PR-AUC, `+0.0449` ROC-AUC** over `root_only_warm` `0.3472 / 0.7549`!)
  - `T=10, σ=0.5` (`ε_c = 16.51`): **`0.3565 ± 0.0082`** (**`+0.0613` ROC-AUC, `+0.0229` Rec@1%FPR** over `root_only_warm`!)
- Full `445,717`-param control with the exact same `5,000`-row warm-start still collapsed to **`0.0413`**, proving the gain comes from **`√d` noise reduction** (`667.6 → 11.4`, `59×` smaller noise norm), not warm-start alone.
- **Files added:** `src/p4_gnn_dp.py`, `src/p4_gnn_dp_iter2.py`, `src/p4_gnn_dp_check.py`, `tests/test_p4_gnn_dp.py` (`2/2` passed), `reports/improve_p4/p4_*.csv`, `summary.md`.
