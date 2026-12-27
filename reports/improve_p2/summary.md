# Improve P2 Summary (`improve-p2-gnn-noniid`)

**Branched from:** `phase2-fed` (`262c058`; PR #2 untouched)  
**Scope:** Personalized **`CausalGAT`** on `feature_ProductCD` (`cut graph`, `val` only, 3 seeds `42/43/44`, zero `test`/`monitor` access, `src/model.py` unmodified). Reuses saved `artifacts/checkpoints/p7/p4_FedProx_mu0.3_cut_s*.pt` and `p4_local_b*_s*.pt` checkpoints.

## 1. Results (`ProductCD` Cut Graph, `val` Only, 3 Seeds)

*Targets: pooled val PR-AUC **`≥ 0.50`** AND bank-weighted val PR-AUC **`≥ 0.31`**, recovering minority banks `C` (`0.7906` local) and `S` (`0.6194` local).*

| Method | Models/Bank | Pooled PR-AUC | Bank-Weighted PR-AUC | Pooled ROC | Rec@1% | `W` | `C` | `H` | `R` | `S` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `LocalOnly` *(P4 ref)* | 1 | `0.1782 ± 0.0299` | — | — | — | `0.2421` | `0.7906` | `0.7075` | `0.8049` | `0.6194` |
| `FedProx μ=0.3` *(baseline)* | 1 | `0.4935 ± 0.0098` | `0.2775 ± 0.0064` | `0.8699` | `0.4079` | `0.1720` | `0.7495` | `0.6849` | `0.8276` | `0.5784` |
| `FedProx + FT_head (3ep)` | 1 | `0.4997 ± 0.0059` | `0.2809 ± 0.0070` | `0.8697` | `0.4110` | `0.1726` | `0.7729` | `0.6898` | `0.8306` | `0.5823` |
| `FedPer μ=0.3` *(shared trunk + local head)* | 1 | **`0.5124 ± 0.0016`** | `0.2803 ± 0.0027` | **`0.8804`** | `0.4194` | `0.1693` | `0.7801` | `0.7025` | **`0.8385`** | `0.6347` |
| `FedProx + FT_full (3ep, lr=3e-4)` | 1 | **`0.5206 ± 0.0046`** | `0.2996 ± 0.0077` | `0.8725` | `0.4418` | `0.1918` | `0.7864` | `0.7066` | `0.8314` | `0.6573` |
| `LogitMix (α=0.25)` | 2 | `0.5256 ± 0.0052` | `0.3116 ± 0.0056` | `0.8807` | `0.4378` | `0.2064` | `0.7804` | `0.7127` | `0.8386` | `0.6913` |
| `LogitMix (α=0.4, priorcal)` | 2 | `0.5381 ± 0.0020` | `0.3260 ± 0.0091` | **`0.8843`** | `0.4515` | `0.2225` | `0.7892` | `0.7209` | `0.8379` | **`0.6974`** |
| **`LogitMix (α=0.5)`** | 2 | **`0.5400 ± 0.0051`** | **`0.3325 ± 0.0104`** | `0.8775` | `0.4585` | `0.2301` | **`0.7927`** | **`0.7231`** | `0.8349` | **`0.6880`** |
| **`LogitMix (α=0.6)`** | 2 | **`0.5417 ± 0.0053`** | **`0.3369 ± 0.0105`** | `0.8745` | **`0.4599`** | **`0.2358`** | **`0.7949`** | `0.7225` | `0.8303` | `0.6725` |

## 2. Target Assessment & Trade-offs
- **Both targets EXCEEDED** by **`LogitMix (α=0.5–0.6)`**: pooled val **`0.5417`** (`+0.0482` vs `FedProx μ=0.3`, beating even target `0.50` by `+0.0417`) and bank-weighted val **`0.3369`** (`+0.0594` vs `FedProx μ=0.3`, beating target `0.31` by `+0.0269`). At `α=0.5`, **every high-fraud/minority bank (`C, H, R, S`) beats BOTH `FedProx` AND `LocalOnly`** (`C: 0.7927`, `H: 0.7231`, `R: 0.8349`, `S: 0.6880`).
- **Single-model caveat:** `LogitMix` stores two models per bank (global `FedProx` + local `CausalGAT`). If a strict single-model footprint per bank is required, **`FedProx + FT_full (3ep, lr=3e-4)`** gets **`0.5206`** pooled / **`0.2996`** bank-weighted (`C: 0.7864, S: 0.6573`), and **`FedPer μ=0.3`** gets **`0.5124 ± 0.0016`** pooled (`ROC 0.8804`, `6×` tighter std).
- **Files added:** `src/p2_gnn_personalize.py`, `tests/test_p2_gnn_personalize.py` (`2/2` passed), `reports/improve_p2/p2_{runs,summary}.csv`, `summary.md`.
