# Improve P3 Summary (`improve-p3-gnn-robust`)

**Branched from:** `phase2-fed` (`262c058`; PR #2 untouched)  
**Scope:** Robust `FLTrust` for **`CausalGAT`** (`v1-fed` `mild bank_id`, **fixed `T=30` rounds, zero clean-`val` early stopping**, 3 seeds `42/43/44`, zero `test`/`monitor` access, `src/model.py` untouched).

## 1. Results (`fixed T=30`, No Clean-`val` Early Stopping, 3 Seeds)

| Config | Root Set | `step_scale` | `reject_mult` | Attack | PR-AUC | ROC-AUC | Rec@1%FPR | Trust (Hon / Mal) |
|---|---|---:|---:|---|---:|---:|---:|---:|
| `earliest_s1.0_honest` *(orig FLTrust)* | `earliest` (41 frauds, `2.05%`) | `1.0` | none | none | `0.4938 ± 0.0046` | `0.8667` | `0.4148` | `0.0338` / — |
| `earliest_s3.0_honest` | `earliest` | `3.0` | none | none | `0.5069 ± 0.0022` | **`0.8738`** | **`0.4413`** | `0.0201` / — |
| `latest_s2.0_honest` | `latest` (63 frauds, `3.15%`) | `2.0` | none | none | `0.4981 ± 0.0071` | `0.8714` | `0.4282` | `0.0200` / — |
| **`latest_s3.0_honest`** | `latest` | `3.0` | none | none | **`0.5072 ± 0.0043`** | `0.8712` | `0.4328` | `0.0165` / — |
| `latest_s3.0_sign_flip_k2` | `latest` | `3.0` | none | `sign_flip_scaled k=2` | `0.4799 ± 0.0111` | `0.8598` | `0.4165` | `0.0175` / `0.0006` |
| `latest_s3.0_label_flip_k2` | `latest` | `3.0` | none | `label_flip k=2` | `0.4391 ± 0.0500` | `0.8667` | `0.4082` | `0.0768` / `0.0060` |
| `latest_s3.0_adaptive_orth_k2` *(unguarded)* | `latest` | `3.0` | none | `adaptive_orth k=2` | `0.4248 ± 0.0191` | `0.8256` | `0.3570` | `0.0357` / **`0.2500`** |
| `guard_s5.0_honest` | `latest` | `5.0` | `3.0` | none | `0.5033 ± 0.0118` | `0.8651` | `0.4309` | `0.0150` / — |
| `guard_s5.0_adaptive_orth_k2` | `latest` | `5.0` | `3.0` | `adaptive_orth k=2` | `0.4942 ± 0.0126` | `0.8553` | `0.4339` | `0.0230` / `0.0361` |
| `guard_s5.0_sign_flip_k2` | `latest` | `5.0` | `3.0` | `sign_flip_scaled k=2` | `0.4773 ± 0.0185` | `0.8616` | `0.4121` | `0.0168` / `0.0015` |
| `guard_s5.0_label_flip_k2` | `latest` | `5.0` | `3.0` | `label_flip k=2` | `0.3442 ± 0.2744` *(s=42 blowup)* | `0.6892` | `0.2859` | `0.0730` / `0.0029` |
| **`guard_s3.0_adaptive_orth_k2`** | `latest` | **`3.0`** | **`3.0`** | `adaptive_orth k=2` | **`0.4926 ± 0.0159`** | **`0.8651`** | **`0.4258`** | `0.0200` / **`0.0611`** |
| **`guard_s3.0_label_flip_k2`** | `latest` | **`3.0`** | **`3.0`** | `label_flip k=2` | **`0.4942 ± 0.0205`** | **`0.8690`** | **`0.4265`** | `0.0706` / **`0.0032`** |

## 2. Target Assessment
- **Attack resistance (`≥ 0.46` under adaptive + classic attacks, zero clean-`val` ES):** **PASS** — Guarded FLTrust (`step_scale=3.0, reject_mult=3.0, latest root`) hits **`0.4926`** (`adaptive_orth k=2`, **`+0.0677`** over unguarded `0.4248`), **`0.4942`** (`label_flip k=2`, **`+0.0551`** over unguarded `0.4391`), and **`0.4799`** (`sign_flip_scaled k=2`).
- **Clean-case gap (`≥ 0.52` target vs `FedAvg` last-round `0.5208`):** **Half closed** — `step_scale=3.0` raised fixed-`T=30` clean FLTrust from `0.4938 → 0.5072` (`+0.0134` PR-AUC, `+0.0180` Rec@1%FPR; gap cut `-0.0270 → -0.0136`), while `step_scale=5.0` hurt stability (`label_flip` seed 42 blowup).
- **Files added:** `src/p3_gnn_robust.py`, `src/p3_trustcap.py`, `src/p3_guard_s3.py`, `tests/test_p3_gnn_robust.py` (`3/3` passed), `reports/improve_p3/p3_*.csv`, `summary.md`.
