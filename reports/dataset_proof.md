# Dataset Proof (`v1`)

Evaluated on chronological `train` (273,000 rows) -> `val` (58,500 rows) across 3 seeds `(42, 43, 44)`.
Primary metric: **PR-AUC** (with ROC-AUC and Recall@1%FPR). Test and monitor were never touched.

## Ablation Table (mean ± std across 3 seeds)

| ID | Feats (Num+Cat) | LightGBM PR-AUC | LightGBM ROC-AUC | LightGBM Rec@1%FPR | MLP PR-AUC | MLP ROC-AUC | MLP Rec@1%FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `D0_baseline_median` | 430 (390+40) | 0.5491 ± 0.0023 | 0.8894 ± 0.0006 | 0.4711 ± 0.0003 | 0.5194 ± 0.0043 | 0.8693 ± 0.0025 | 0.4331 ± 0.0064 |
| `D1_plus_engineered` | 444 (404+40) | 0.5574 ± 0.0026 | 0.8967 ± 0.0008 | 0.4717 ± 0.0024 | 0.5261 ± 0.0029 | 0.8695 ± 0.0045 | 0.4444 ± 0.0008 |
| `D2_plus_missing_flags` | 485 (445+40) | 0.5519 ± 0.0043 | 0.8958 ± 0.0007 | 0.4695 ± 0.0078 | 0.5227 ± 0.0051 | 0.8636 ± 0.0036 | 0.4459 ± 0.0076 |
| `D3_plus_log_std_clip5` | 485 (445+40) | 0.5852 ± 0.0043 | 0.9118 ± 0.0016 | 0.5076 ± 0.0031 | 0.5201 ± 0.0017 | 0.8741 ± 0.0044 | 0.4367 ± 0.0055 |
| `X2_paper_robust_winsor1_99` | 485 (445+40) | 0.5788 ± 0.0042 | 0.9113 ± 0.0007 | 0.4976 ± 0.0037 | 0.5164 ± 0.0026 | 0.8646 ± 0.0035 | 0.4392 ± 0.0043 |
| `D4_plus_v_pruning` | 419 (379+40) | 0.5886 ± 0.0048 | 0.9138 ± 0.0021 | 0.5050 ± 0.0093 | 0.5209 ± 0.0050 | 0.8737 ± 0.0026 | 0.4383 ± 0.0119 |
| `D5_K38` | 38 (28+10) | 0.5616 ± 0.0068 | 0.9042 ± 0.0011 | 0.4689 ± 0.0096 | 0.4982 ± 0.0030 | 0.8639 ± 0.0029 | 0.4186 ± 0.0119 |
| `D5_K48` | 48 (37+11) | 0.5674 ± 0.0014 | 0.9094 ± 0.0010 | 0.4733 ± 0.0088 | 0.5088 ± 0.0059 | 0.8707 ± 0.0019 | 0.4296 ± 0.0076 |
| `D5_K64` | 64 (53+11) | 0.5751 ± 0.0011 | 0.9095 ± 0.0015 | 0.4820 ± 0.0087 | 0.5223 ± 0.0036 | 0.8739 ± 0.0008 | 0.4429 ± 0.0069 |
| `D5_K100` | 100 (88+12) | 0.5770 ± 0.0034 | 0.9121 ± 0.0015 | 0.4898 ± 0.0024 | 0.5323 ± 0.0055 | 0.8697 ± 0.0021 | 0.4596 ± 0.0091 |
| `D5_all_tc_filtered` | 389 (355+34) | 0.5888 ± 0.0056 | 0.9132 ± 0.0029 | 0.5056 ± 0.0032 | 0.5224 ± 0.0051 | 0.8740 ± 0.0016 | 0.4400 ± 0.0071 |
| `X1_knn_imputation` | 100 (88+12) | 0.5719 ± 0.0026 | 0.9112 ± 0.0013 | 0.4704 ± 0.0081 | 0.5312 ± 0.0028 | 0.8716 ± 0.0032 | 0.4600 ± 0.0021 |

## Gate Decisions & Close-out Corrections
- **Bug notice on original `D0`–`D2` rows above:** Original `D0` (`0.5491 / 0.5194`), `D1` (`0.5574 / 0.5261`), and `D2` (`0.5519 / 0.5227`) were affected by a `z_clip=5.0` bug when `apply_scaling=False` (clipping unscaled raw values at `±5.0`). Corrected unclipped `D0`–`D2` reruns (saved in `reports/closeout/d0_d2_old_vs_corrected.csv`, `v1` unchanged):
  - `D0_baseline_median_corrected`: LGB PR-AUC `0.5835 ± 0.0048` | MLP PR-AUC `0.3848 ± 0.0228` (`ROC 0.8399`)
  - `D1_plus_engineered_corrected`: LGB PR-AUC `0.5881 ± 0.0024` | MLP PR-AUC `0.3990 ± 0.0026` (`ROC 0.8460`)
  - `D2_plus_missing_flags_corrected`: LGB PR-AUC `0.5869 ± 0.0012` | MLP PR-AUC `0.4031 ± 0.0019` (`ROC 0.8489`)
- **Why `D3` (`log1p + StandardScaler + ±5`) was kept:** Against the original (raw-clipped) `D2` (`0.5227`), `D3` (`0.5201 ± 0.0017`) did **not** improve the MLP on PR-AUC (`-0.0026`), though it raised MLP ROC-AUC (`0.8636 → 0.8741`), lowered seed std (`0.0051 → 0.0017`), and avoided unscaled magnitudes. Against the corrected unclipped `D2` (`0.4031 ± 0.0019`), `D3` improved the MLP by **`+0.1170` PR-AUC**.
- **`D0` vs Final (`D5_K100` / `v1`):** On MLP, `D5_K100` (`0.5323 ± 0.0055`) improves over corrected `D0` (`0.3848`) by `+0.1475` PR-AUC (and over old `D0` `0.5194` by `+0.0129`). On LightGBM with M3's fixed 300-tree (`lr=0.05`) judge, `D5_K100` (`0.5770 ± 0.0034`) is `-0.0065` below corrected `D0` (`0.5835 ± 0.0048`) while cutting features `4.3×` (`430 → 100`); with M5's `val` early-stopped LightGBM (`lr=0.03`), `v1` reaches `0.5890 ± 0.0022`.
- **D3 vs X2 (paper RobustScaler + 1/99 winsor):** MLP PR-AUC `0.5201 ± 0.0017` vs `0.5164 ± 0.0026`.
- **K-sweep winner:** `D5_K100` (`100` features: `88` numeric/flags + `12` categorical embeddings).
- **Time-consistency filter (`AUC < 0.50` removal):** `helped=False` (LGB `0.5886 → 0.5888`, MLP `0.5209 → 0.5224`).
- **X1 (KNN imputation vs median):** `keep_knn=False` (MLP `0.5323 ± 0.0055` vs KNN `0.5312 ± 0.0028`).
- **Pooled-train fitting note:** All `v1` preprocessing, vocabularies, scaling, V-pruning, and feature selection were fitted on **pooled `train` data (`273,000` rows)**, **not per bank** (Phase 2 must refit/aggregate per `bank_id` from `clean_unscaled.parquet`).

## Frozen `v1` Recipe
1. Chronological sort `(TransactionDT, TransactionID)` and positional split (`273k / 58.5k / 58.5k / 200.54k`).
2. Causal engineered history features (`amt_log`, `amt_cents` float64, `amt_is_round`, cyclical time, non-pooling `uid` past stats, `has_identity`, `email_match`, `missing_key_count`).
3. Train-only cleaning (`±inf -> NaN`, constant/duplicate drop) and encoding (`log1p(train freq)` for high-card, `0=missing / 1=unseen / 2..` embeddings for 40 low-card + numeric `id_` code columns).
4. Train-only blockwise V-column pruning (`|r| >= 0.95` inside missingness groups).
5. Imputation: `median` + deduplicated missing-pattern flags + `log1p` (non-neg skew > 2) + StandardScaler + `±5` clip (binary flags unscaled).
6. Feature selection: `D5_K100` (`88` numeric + `12` categorical).

