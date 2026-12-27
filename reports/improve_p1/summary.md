# Improve P1 Summary (`improve-p1-drift-tabular`)

**Branched from:** `phase2-fed` (`262c058`; PR #2 untouched)  
**Scope:** Strictly **`CausalGAT`** signal & temporal drift refinement (`v1-fed` `train → val` only, 3 seeds `42/43/44`, zero `test`/`monitor` access, `src/model.py` unmodified). `LightGBM` and `BaselineMLP` kept strictly as benchmarks.

## 1. Results vs Baseline (`v1-fed` val, 3 seeds)

| Mode | Config | Edges | `λ` | Val PR-AUC | ROC-AUC | Rec@1%FPR | `slice 0 → slice 4` (drop) |
|---|---|---|---:|---:|---:|---:|---:|
| Ref | `BaselineMLP` (P2) | — | `0.0` | `0.5372 ± 0.0074` | `0.8743` | `0.4635` | — |
| Cent | `full_0_1_3` *(baseline `CausalGAT`)* | `[0,1,3]` | `0.0` | `0.5348 ± 0.0033` | `0.8812` | `0.4630` | `0.6467 → 0.4265` (`-0.2203`) |
| Cent | `self_only` | `[]` | `0.0` | `0.5368 ± 0.0018` | `0.8760` | `0.4604` | `0.6385 → 0.4287` (`-0.2098`) |
| Cent | `uid_only` | `[0]` | `0.0` | `0.5371 ± 0.0068` | `0.8800` | `0.4698` | `0.6405 → 0.4306` (`-0.2099`) |
| Cent | `uid_only_rec0.5` | `[0]` | `0.5` | `0.5436 ± 0.0087` | `0.8759` | `0.4741` | `0.6339 → 0.4448` (**`-0.1890`**) |
| Cent | `full_rec1.0` | `[0,1,3]` | `1.0` | `0.5446 ± 0.0087` | `0.8816` | `0.4741` | `0.6507 → 0.4353` (`-0.2154`) |
| Cent | **`full_rec1.5`** | `[0,1,3]` | `1.5` | **`0.5466 ± 0.0035`** | `0.8780` | **`0.4790`** | `0.6606 → 0.4359` (`-0.2247`) |
| Cent | `full_rec2.0` | `[0,1,3]` | `2.0` | `0.5442 ± 0.0034` | `0.8751` | `0.4723` | `0.6516 → 0.4463` (`-0.2053`) |
| Cent | `ResCausalGAT_lam0.0` | `[0,1,3]` | `0.0` | `0.5379 ± 0.0070` | **`0.8844`** | `0.4624` | `0.6491 → 0.4270` (`-0.2221`) |
| Cent | **`ResCausalGAT_lam1.5`** | `[0,1,3]` | `1.5` | **`0.5464 ± 0.0034`** | `0.8811` | `0.4753` | `0.6616 → 0.4416` (`-0.2201`) |
| Fed | `FedAvg E=1` (P3 ref) | `[0,1,3]` | `0.0` | `0.5313 ± 0.0093` | `0.8729` | `0.4545` | — |
| Fed | `FedAvg_E1_rec1.5` | `[0,1,3]` | `1.5` | `0.5301 ± 0.0115` | `0.8767` | `0.4594` | `0.6435 → 0.3970` (`-0.2465`) |
| Fed | `FedAvgM_b0.7_full_rec0.0` | `[0,1,3]` | `0.0` | `0.5286 ± 0.0068` | `0.8746` | `0.4582` | `0.6362 → 0.4052` (`-0.2310`) |
| Fed | **`FedAvg_ResCausalGAT_lam0.0`** | `[0,1,3]` | `0.0` | **`0.5330 ± 0.0016`** | **`0.8845`** | `0.4526` | `0.6461 → 0.4048` (`-0.2413`) |

## 2. Target Assessment
- **Beat `CausalGAT` baseline (`0.5348`) & `BaselineMLP` (`0.5372`) on `val`:** **PASS** (`0.5466 ± 0.0035` PR-AUC, `+0.0118` over `CausalGAT`, `+0.0094` over `BaselineMLP`, `+0.0160` Rec@1%FPR).
- **Stretch target `≥ 0.550` val PR-AUC:** **Close (`0.5466`, `-0.0034`)** — stopped cleanly to avoid overfitting `val`.
- **Federated `FedAvg E=1` improvement:** `ResCausalGAT` reached **`0.5330 ± 0.0016` PR-AUC** (`6×` tighter std vs P3 `0.5313 ± 0.0093`) and **`0.8845` ROC-AUC** (`+0.0116` over P3 `0.8729` and `+0.0102` over centralized `BaselineMLP`).
- **Drift / late-slice PR-AUC:** `uid_only_rec0.5` cut late-slice drop `-0.2203 → -0.1890`; `full_rec2.0` raised `slice 4` from `0.4265 → 0.4463` (`+0.0198`). Note: recency weighting hurt `FedAvg E=1` (`0.5301`) due to higher per-bank gradient variance under round-wise AdamW resets.

## 3. Files Added (Simple & Concentric)
- `src/p1_gnn_refine.py` (edge-type pruning, exponential recency weights, 5-slice chronological `val` drift)
- `src/p1_gnn_iter2.py` (stronger recency sweep + federated `FedAvg E=1` check)
- `src/p1_gnn_iter3.py` (`pos_weight` check + `FedAvgM` server momentum)
- `src/p1_res_gat.py` (`ResCausalGAT` wrapper with encoder-to-head skip, `src/model.py` untouched)
- `tests/test_p1_gnn_refine.py`
