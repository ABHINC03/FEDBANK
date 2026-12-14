# FEDBANK Phase 1 Close-out Summary

**Status:** Close-out Complete (C1–C8 + Test Hardening) — **Frozen model/data at `phase1-v1` (`bed5e75`), Phase 2 not started**  
**Branch:** `reboot-phase1`  
**Frozen Phase 1 Commit ID (`phase1-v1` tag):** `bed5e75cd25f8d2e4a1fc047fe6e56ceb0db72c9` (`bed5e75`)  
**Commit Message (`phase1-v1`):** `Phase 1 reboot: dataset v1, causal graph, GAT/MLP/LightGBM results`  
**Annotated Tag:** `phase1-v1` (`"Frozen Phase 1"`)  
**Pull Request (unmerged):** https://github.com/ABHINC03/FEDBANK/pull/1 (`main` <- `reboot-phase1`)  

> [!NOTE]
> `reports/closeout/summary.md` and strengthened causality/leakage tests (`tests/test_graph.py`, `tests/test_leakage.py`) were committed in a follow-up commit on `reboot-phase1` without touching `src/`, `v1`, `graph_v1`, or moving tag `phase1-v1`.

---

## 1. Close-out Checklist Results (C1–C7)

| Step | Scope | Outcome | Key Evidence / Artifacts |
|---|---|---|---|
| **C1** | Legacy preservation audit | **PASS** | Old scripts, notebooks, specs, and results archived under `legacy/` (and old caches under `legacy/data_old/`). Verified `0` missing files against both `main` (`36` D paths) and prior `HEAD` (`86` D paths); confirmed presence of `legacy/scripts/graph/edges_cluster.py`, `legacy/results/multiseed_benchmarks.csv`, `legacy/results/phase1_metrics.csv`, and `legacy/scripts/graph/edges_temporal.py`. |
| **C2** | Pytest leakage, causality, dataset & graph audit | **PASS** | Original `13` tests passed; after pre-C4 regression test addition, `.\.venv\Scripts\python.exe -m pytest -v tests/` ran **`14 passed in 19.10s`** (0 skipped, 0 relaxed assertions). |
| **C3** | LightGBM M3 vs M5 & D1→D3 investigation | **PASS** | Explained M3 (`0.5770`, `n_estimators=300, lr=0.05`) vs M5 (`0.5890`, `n_estimators=1500, lr=0.03, early_stopping=50`) gap (`reports/closeout/c3_reruns.csv`). Uncovered `z_clip=5.0` bug affecting unscaled `D0/D1/D2` in M3. |
| **Pre-C4** | `z_clip` fix, `v1` hash proof & M3 rerun (`val` only) | **PASS** | Added `apply_scaling` guard in `src/transform.py` + `test_z_clip_not_applied_when_scaling_disabled` in `tests/test_dataset.py`. Regenerated `v1` to an isolated temp directory and verified all 6 SHA-256 hashes identical (`reports/closeout/v1_reproducibility_check.json`). Reran unclipped `D0/D1/D2` on `val` seeds `42,43,44` (`reports/closeout/d0_d2_old_vs_corrected.csv`). Keep/drop decisions unchanged. |
| **C4** | Written claim corrections | **PASS** | Updated `reports/graph_report.md`, `reports/dataset_proof.md`, `reports/PROCESS_LOG.md`, and `README.md` to reflect corrected findings (GAT did not beat MLP/no-edge probe on PR-AUC; accuracy plateaus mask fraud PR-AUC drift; models are not drift-robust). |
| **C5** | Environment lock & reproducibility hashes | **PASS** | Froze `125` packages into `requirements.lock.txt`, updated `requirements.txt`, documented M1–M5 commands (marking M6 frozen/already run) in `README.md`, and recorded `v1` / `graph_v1` hashes in `reports/closeout/reproducibility_hashes.json`. |
| **C6** | Safe-to-push hygiene & privacy audit | **PASS** | Expanded `.gitignore` (`artifacts/checkpoints/`, `*.npy`, `*.npz`, `*.parquet`, `.pytest_cache/`, `legacy/data_old/`, `legacy/artifacts/*.npz`, `legacy/phase1-report/**/*.{pdf,zip}`, `legacy/phase1-report/overleaf_latest/`, `legacy/phase1-report/scratch/`). Verified `0` forbidden data/checkpoint files, `0` secret hits, clean active notebooks (`<REPO_ROOT>` placeholder), `13` summary CSVs only (`reports/`), and `254` staged files (max `1627.6 KiB`). |
| **C7** | Commit, push, tag & open PR | **PASS** | Committed `bed5e75`, pushed `reboot-phase1`, pushed annotated tag `phase1-v1`, and opened unmerged PR #1 into `main`. |

---

## 2. Reproducibility & Verification Summary

### 2.1 Frozen Hashes (`reports/closeout/reproducibility_hashes.json`)
- `config_sha256`: `e481db72cba4451a1fbe2ffae8755d8dbbea388fb7432156b6c48491023acb2d`
- `v1_data_sha256`: `0eaa5d763058536bf2201fca55f1fcafc978c00b60b047be4c34d1394e3236fe`
- `graph_v1_arrays_sha256`: `c0ef2b76526c00242b314ebc63dc10b2a1b888872e3bfa8f09fe73eb7a8b6ce6`
- `graph_v1_file_sha256`: `1cff0b38c2a530999bbb1982b4a2b3bae759fe48ae7b1898cb273fbbb55d3a7c`

### 2.2 Frozen `v1` Byte-Identity After `src/transform.py` Fix (`reports/closeout/v1_reproducibility_check.json`)
All 6 regenerated artifacts (`X_num.npy`, `X_cat.npy`, `y.npy`, `transforms.json`, `vocab.json`, `features.json`) matched frozen `v1` SHA-256 checksums (`"identical": true`).

### 2.3 Corrected M3 (`D0–D2`) Findings (`val`, seeds `42, 43, 44`)
- **Clipped bug (`z_clip=5.0` on unscaled raw values):** LightGBM PR-AUC `0.5491` (`D0`) / `0.5574` (`D1`) / `0.5519` (`D2`); MLP PR-AUC `0.5194` / `0.5261` / `0.5227`.
- **Corrected unclipped (`apply_scaling=False`):** LightGBM PR-AUC **`0.5835`** (`D0`) / **`0.5881`** (`D1`) / **`0.5869`** (`D2`); MLP PR-AUC `0.3848` / `0.3990` / `0.4031`.
- **Conclusion:** Raw unscaled clipping artificially hurt LightGBM on `D0–D2`; once fixed, `D0 -> D3` (`0.5852`) is flat on LightGBM, while `log1p` + `StandardScaler` + `z_clip` remains critical for MLP (`0.3848 -> 0.5201`). Frozen `v1` selection decisions stay unchanged.

### 2.4 Frozen Model Benchmarks (`val`, Single-Pass `test`, 50-Window `monitor`)
All models evaluated on frozen `v1` + `graph_v1` across seeds `42, 43, 44` (`mean ± std`):

| Split | Model | PR-AUC | ROC-AUC | Recall@1%FPR | F1 (@val thr) | BalAcc | Acc |
|---|---|---|---|---|---|---|---|
| **`val` (M5)** | **LightGBM** | **`0.5890 ± 0.0022`** | **`0.9168 ± 0.0005`** | **`0.5023 ± 0.0027`** | **`0.5671`** | **`0.7536`** | **`0.9714`** |
| **`val` (M5)** | **BaselineMLP** | `0.5374 ± 0.0070` | `0.8743 ± 0.0041` | `0.4648 ± 0.0127` | `0.5326` | `0.7260` | `0.9706` |
| **`val` (M5)** | **CausalGAT** | `0.5337 ± 0.0069` | `0.8780 ± 0.0067` | `0.4645 ± 0.0182` | `0.5336` | `0.7269` | `0.9707` |
| **`test` (M6)** | **LightGBM** | **`0.5360 ± 0.0017`** (`0.5408` ens) | **`0.9029 ± 0.0011`** | **`0.4248 ± 0.0024`** | **`0.5040`** | **`0.7107`** | **`0.9685`** |
| **`test` (M6)** | **BaselineMLP** | `0.4909 ± 0.0080` (`0.5092` ens) | `0.8567 ± 0.0040` | `0.3886 ± 0.0056` | `0.4626` | `0.6803` | `0.9684` |
| **`test` (M6)** | **CausalGAT** | `0.4847 ± 0.0049` (`0.5038` ens) | `0.8670 ± 0.0112` | `0.3795 ± 0.0099` | `0.4575` | `0.6771` | `0.9682` |
| **`monitor` (50-win mean)** | **LightGBM** | `0.4914` | `0.8868` | `0.4011` | — | `0.6983` | `0.9676` |
| **`monitor` (50-win mean)** | **BaselineMLP** | `0.4675` | `0.8532` | `0.3821` | — | `0.6673` | `0.9706` |
| **`monitor` (50-win mean)** | **CausalGAT** | `0.4658` | `0.8671` | `0.3813` | — | `0.6950` | `0.9660` |

### 2.5 Latest Test Run (`.\.venv\Scripts\python.exe -m pytest -v -rs tests/` -> `18 passed in 40.58s`, 0 skipped)
- `tests/test_causality.py`: 3/3 passed (`test_causality_delete_and_alter_future_rows`, `test_uid_does_not_pool_unknowns_and_amt_cents_float64`, `test_causality_on_real_data_prefix`)
- `tests/test_dataset.py`: 5/5 passed (`test_m4_cardinality_and_no_winsor_collapse_synthetic`, `test_bank_id_is_deterministic_hashlib`, `test_real_m2_outputs_integrity_and_information`, `test_frozen_v1_export_integrity`, `test_z_clip_not_applied_when_scaling_disabled`)
- `tests/test_graph.py`: 6/6 passed (`test_strict_temporal_causality_and_same_timestamp_isolation`, `test_generic_device_block_uses_train_only`, `test_real_graph_v1_strict_causality_and_integrity`, `test_sampler_and_gat_isolated_node_non_nan`, `test_gat_model_level_causality_future_features`, `test_real_graph_v1_sampler_and_gat_causality`)
- `tests/test_leakage.py`: 4/4 passed (`test_train_only_fit_ignores_val_test_monitor`, `test_label_independence_shuffle_isfraud`, `test_corrupting_eval_rows_and_labels_does_not_change_ranking_or_selection`, `test_real_v1_eval_corruption_leaves_selection_and_ranking_identical`)

---

## 3. Open Issues & Handover Constraints

1. **PR #1 awaiting merge decision:** https://github.com/ABHINC03/FEDBANK/pull/1 (`reboot-phase1` -> `main`) is intentionally left open and unmerged.
2. **Graph architecture vs tabular baselines:** `CausalGAT` did not outperform matched `BaselineMLP` on `val` or `test` PR-AUC, and `LightGBM` outperformed both; `no_uid_only_t1_t3` entity edges (`card1_addr1`, `pemail_addr1_card1`) appear to dilute fraud signal. Any GAT architecture or `V`-feature revisions belong on a separate branch judged on `val` only (e.g., as `v2`).
3. **Severe temporal concept drift:** All three frozen models lose ~`0.17–0.18` PR-AUC between early (`0..9`) and late (`40..49`) `monitor` windows (LightGBM `0.5859 -> 0.4187`, MLP `0.5633 -> 0.3829`, CausalGAT `0.5570 -> 0.3799`), while calibrated accuracy remains ~`96.1–97.1%`. None of the Phase 1 models are drift-robust.
4. **Legacy archival paths:** Files under `legacy/` preserve historical `/home/abhin` and `Users\Abhin` paths from pre-reboot scripts/reports; active code and notebooks use relative paths / `<REPO_ROOT>`.
5. **Freeze rule:** Do not re-run `--stage m6` or re-evaluate `test`/`monitor` on `v1`.
