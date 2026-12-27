# FedBank — Phase 1 Reboot (IEEE-CIS Fraud Detection)

Clean, strictly causal, native-Windows Phase 1 implementation on branch `reboot-phase1`: raw data audit → leak-free tabular preprocessing (`v1`) → causal entity graph → centralized 3-layer GAT vs MLP vs LightGBM + 50-window temporal drift monitoring.

*(Legacy WSL/RAPIDS/PyG scripts, specs, and earlier artifacts are preserved untouched under `legacy/`.)*

---

## 1. Environment Setup (Native Windows PowerShell, Python 3.11 + CUDA)

```powershell
# Python 3.11 virtual environment
uv venv .venv --python 3.11 --seed
.\.venv\Scripts\Activate.ps1

# Install direct dependencies (includes PyTorch 2.6.0+cu126 index)
pip install -r requirements.txt
# Or reproduce exact pinned package versions:
# pip install -r requirements.lock.txt

# Verify CUDA
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Verified on: **Python 3.11.16**, **PyTorch `2.6.0+cu126`**, **NVIDIA GeForce RTX 4050 Laptop GPU (6 GB)**, **15.61 GiB RAM** (`v_block_size: 50`).

---

## 2. Repository Layout

```text
config.yaml                         # Relative paths, seed=42, split sizes, runtime/feature settings
requirements.txt                    # Direct dependencies + PyTorch CUDA 12.6 wheel index
requirements.lock.txt               # Full pip freeze lockfile (125 pinned packages)
src/
  io.py                             # Load raw CSVs, id-xx -> id_xx, float32 numerics, nullable strings
  split.py                          # Sort (TransactionDT, TransactionID); positional 273k/58.5k/58.5k/200.54k split
  features.py                       # Causal engineered features, non-pooling uid, hashlib bank_id, cleaning
  encode.py                         # Train-only high-card log1p(freq) + 40 low-card/code vocabularies (0=missing, 1=unseen)
  transform.py                      # Train-only missing-pattern flags, median fill, skew log1p, StandardScaler + ±5 clip
  select.py                         # Blockwise V-pruning (|r|>=0.95), train time-ordered LightGBM ranking, M3 proof & v1 export
  metrics.py                        # PR-AUC (primary), ROC-AUC, Recall@1%FPR, val threshold selectors
  graph.py                          # Strictly causal entity graph (dt_src < dt_dst), train-only stats, edge ablation
  sampler.py                        # Pure-PyTorch 3-hop neighbor sampler (fanout [10, 5, 3], most recent first)
  model.py                          # 3-layer 4-head CausalGAT (128-dim, LayerNorm, dropout 0.3) & matched BaselineMLP
  train.py                          # Sanity checks, pos_weight ablation, 3-seed val comparison (m5), single-pass test+drift (m6)
tests/
  test_leakage.py                   # Train-only invariance & shuffled-label independence
  test_causality.py                 # Future-row deletion/mutation causality & non-pooling uid checks
  test_dataset.py                   # Integrity, M4 retention, cardinalities, frozen v1 SHA-256 & z_clip guard checks
  test_graph.py                     # Same-second isolation, dt_src < dt_dst, device cap, 3-hop sampler & isolated-node GAT
notebooks/
  01_data_audit.ipynb               # Raw column audit -> reports/data_audit.csv
  02_dataset_proof.ipynb            # D0->D5 + X1/X2 ablation gate -> reports/dataset_proof.md & frozen v1
  03_gat_train.ipynb                # M5 training telemetry & 3-model comparison plots
data/
  raw/                              # train_transaction.csv, train_identity.csv (gitignored)
  interim/                          # merged_split.parquet, m2_transformed.npz, m5_val_preds.npz (gitignored)
  processed/                        # Frozen v1: X_num.npy, X_cat.npy, y.npy, meta.parquet, clean_unscaled.parquet, graph_v1.npz (gitignored)
artifacts/                          # features.json, transforms.json, vocab.json, graph_meta.json, m5/m6 summaries, checkpoints/
reports/                            # PROCESS_LOG.md, data_audit.csv, dataset_proof.md, graph_report.md, closeout/, m5/m6 CSVs & PNGs
legacy/                             # Archived pre-reboot files (not imported)
```

---

## 3. Run Order (Raw CSVs → M5; M6 Already Run)

Place `train_transaction.csv` and `train_identity.csv` in `data/raw/`, then run M1 through M5 in order:

```powershell
# M1: Load, sort, split (saves data/interim/merged_split.parquet)
.\.venv\Scripts\python.exe -u -m src.split

# M1 Audit: Execute raw column audit (saves reports/data_audit.csv)
.\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace notebooks/01_data_audit.ipynb

# M2: Causal features, train-only transforms, V-pruning, train-only ranking
.\.venv\Scripts\python.exe -u -m src.select

# M3: Execute dataset proof & freeze v1 (data/processed/* + artifacts/*)
.\.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace notebooks/02_dataset_proof.ipynb

# M4: Build causal entity graph & edge-type ablation
.\.venv\Scripts\python.exe -u -m src.graph

# M5: Sanity checks, pos_weight ablation, 3-seed LightGBM vs MLP vs CausalGAT on val
.\.venv\Scripts\python.exe -u -m src.train --stage m5

# Run verification suite (14 tests)
.\.venv\Scripts\python.exe -m pytest -v tests/
```

> **M6 status — ALREADY RUN (do not re-run):** Single-pass `test` evaluation (`58,500` rows) and the `50`-window `monitor` drift curve (`150,000` rows) were executed once via `python -u -m src.train --stage m6` using frozen `val` thresholds and saved under `reports/m6_*.{csv,png}` and `artifacts/m6_summary.json`.

### Recorded `v1` & `graph_v1` Hashes (SHA-256)
- **`config.yaml` (`config_sha256`):** `e481db72cba4451a1fbe2ffae8755d8dbbea388fb7432156b6c48491023acb2d`
- **Dataset `v1` combined arrays (`data_sha256`):** `0eaa5d763058536bf2201fca55f1fcafc978c00b60b047be4c34d1394e3236fe`
  - `X_num.npy`: `9584a9aef3a861935b16d25812db4fe7d523046134d1f89e2dfdf7bd5b5c20e3`
  - `X_cat.npy`: `7ff9e94741dd7a79c60583fc862c3a6531741cebb27394b29b67ef263e758d91`
  - `y.npy`: `a9f60eb78d0ac386e5cb2ac4daaaabfaab40e64dac67aeb4ebaeca1bb11a78b5`
  - `features.json`: `cd49f8f4ca1376c0de9c74e6eb0fa88e4f8810fadc6ec051575276f9b85745e9`
  - `transforms.json`: `d002f3d9e0ec742f9cb8bcdebe046adec199761e3b6529860c5483972032d031`
  - `vocab.json`: `e0916c374e00fa3ba39984bab98287a8dc70a24993fbbba7bde57e3c4412ab7c`
- **Graph `v1` (`graph_v1.npz`):**
  - Combined arrays (`nbr`, `etype`, `mask`, `log_dt`, `active_types`): `c0ef2b76526c00242b314ebc63dc10b2a1b888872e3bfa8f09fe73eb7a8b6ce6`
  - Archive file (`graph_v1.npz`): `1cff0b38c2a530999bbb1982b4a2b3bae759fe48ae7b1898cb273fbbb55d3a7c`

---

## 4. Summary of Results (Frozen `v1`)

### Dataset `v1` & Causal Graph (`graph_v1.npz`)
- **Dataset `v1` (`D5_K100`):** `590,540` rows (`train 273,000` / `val 58,500` / `test 58,500` / `monitor 200,540`), `100` features (`88` scaled numerics + deduplicated missing-pattern flags, `12` categorical embeddings including `M4`). **Fitted on pooled `train` data (`273,000` rows), not per bank** (Phase 2 must refit/aggregate per `bank_id` using `clean_unscaled.parquet`).
- **Dataset proof (`train → val`, 3 seeds):**
  - Corrected unclipped `D0` (`0.5835` LGB / `0.3848` MLP) → `D2` (`0.5869` LGB / `0.4031` MLP) → `D3` (`0.5852` LGB / `0.5201` MLP) → `D4` (`0.5886` LGB / `0.5209` MLP) → `D5_K100` (`0.5770` LGB at fixed 300 trees / **`0.5323` MLP**). *(Note: in the original M3 table, `D0`–`D2` had `z_clip=5.0` accidentally active when unscaled, so `D3` appeared not to improve MLP over clipped `D2` `0.5227`; `D3` was kept for standardization and gains `+0.1170` PR-AUC over corrected unclipped `D2`. On M3's 300-tree judge, `D5_K100` is `-0.0065` below corrected `D0` on LightGBM while cutting features `4.3×`, and reaches `0.5890` under M5 early stopping.)*
  - `D3` beat paper `RobustScaler + 1/99 winsor` (`X2` MLP `0.5164` vs `D3` `0.5201`), and `median` beat `KNNImputer` (`X1` MLP `0.5312` vs `0.5323`).
- **Causal graph (`[0, 1, 3]`):** `uid`, `card1+addr1`, `P_emaildomain+addr1+card1` (`2,017,896` train edges, `21.19%` isolated, `15.99x` fraud lift; 2 generic >1% train device keys blocked). Removing `Type 2` device edges (`0.5225 ± 0.0089` vs `0.5173 ± 0.0052`) was **within seed variation (`std 0.0089`)**, and the **no-edge GAT probe (`self_only_no_edges`) scored `0.5223 ± 0.0060`**, so entity edges showed **no measurable gain on `val` PR-AUC**.

### 3-Seed Validation & Single-Pass Test Results (`mean ± std` across seeds `42, 43, 44`)

| Model | Val PR-AUC | Val ROC-AUC | Val Rec@1%FPR | Test PR-AUC | Test ROC-AUC | Test Rec@1%FPR | Test Acc (`val` thr) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **LightGBM** | **0.5890 ± 0.0022** | **0.9168 ± 0.0005** | **0.5023 ± 0.0027** | **0.5360 ± 0.0017** | **0.9029 ± 0.0011** | **0.4248 ± 0.0024** | **0.9685 ± 0.0005** |
| **BaselineMLP** | 0.5374 ± 0.0070 | 0.8743 ± 0.0041 | 0.4648 ± 0.0127 | 0.4909 ± 0.0080 | 0.8567 ± 0.0040 | 0.3886 ± 0.0056 | 0.9684 ± 0.0018 |
| **CausalGAT** | 0.5337 ± 0.0069 | 0.8780 ± 0.0067 | 0.4645 ± 0.0182 | 0.4847 ± 0.0049 | 0.8670 ± 0.0112 | 0.3795 ± 0.0099 | 0.9682 ± 0.0028 |

- **`CausalGAT` did not beat `BaselineMLP` on PR-AUC** (`0.5337` vs `0.5374` val; `0.4847` vs `0.4909` test), and **LightGBM beat both** across all splits.
- **3-seed ensemble Test PR-AUC:** LightGBM `0.5408` (`ROC 0.9053`), BaselineMLP `0.5092` (`ROC 0.8704`), CausalGAT `0.5038` (`ROC 0.8825`).
- **50-Window Monitor Drift (`window_id 0..49`, `150,000` rows, 3-seed ensembles):**
  - Mean PR-AUC / ROC-AUC / Rec@1%FPR / Acc: LightGBM `0.4914 / 0.8868 / 0.4011 / 0.9676`, BaselineMLP `0.4675 / 0.8532 / 0.3821 / 0.9706`, CausalGAT `0.4658 / 0.8671 / 0.3813 / 0.9660`.
  - Under late temporal drift (`windows 40–49` vs `0–9`), `CausalGAT` lost less ROC-AUC (`-0.0242`, `0.8781 → 0.8540`) than `BaselineMLP` (`-0.0446`, `0.8760 → 0.8314`), **but its PR-AUC fell about as much (`-0.1771` vs `-0.1803`)**, so `CausalGAT` is **not** drift-robust. LightGBM remained strongest across all windows.


---

## 5. Intentional Departures from Menezes & Filho (IEEE Access 2025)
1. **Median + deduplicated missing flags** instead of KNN imputation (verified in M3: median beat KNN on both LightGBM and MLP).
2. **`log1p` + StandardScaler + `±5` clip** instead of RobustScaler + 1%/99% winsorizing (verified in M3: `D3` beat `X2` and prevented sparse-column collapse).
3. **Experimental K-sweep (`K=100` selected)** instead of forcing `K=38` (`K=38` lost `0.034` MLP PR-AUC).
4. **Strictly causal entity edges (`dt_src < dt_dst`)** instead of bidirectional similarity/cluster/anomaly edges (eliminates future leakage and non-guaranteed `V140`/`V261` dependencies).
5. **Class weighting (`pos_weight = sqrt(neg/pos) = 5.388`)** instead of SMOTE (avoids inventing synthetic neighbor edges).
6. **4 attention heads (32 dims/head, LayerNorm)** instead of BatchNorm, preparing cleanly for Phase 2 federated aggregation.

For a detailed step-by-step walkthrough of every milestone and diagnostic, see [`reports/PROCESS_LOG.md`](reports/PROCESS_LOG.md).

---

## 6. Phase 2 — Federated Core (`phase2-fed`)

Builds on frozen Phase 1 (`v1` / `graph_v1`, unmodified) to evaluate 5-bank federated preprocessing (`v1-fed`), `FedAvg`, strong non-IID (`ProductCD` + `FedProx`), Byzantine attacks / `FLTrust`, client-level DP on `CausalGAT`, optional record-level Opacus DP-SGD on `BaselineMLP`, and pre-registered single-pass `test` + 50-window `monitor` evaluation. Full results and limitations: [`reports/fed/summary.md`](reports/fed/summary.md).

### Separate Opacus Environment (Optional Record-Level DP on `BaselineMLP` Only)
`.venv` is kept untouched. Record-level Opacus DP-SGD runs in an isolated `.venv-opacus`:

```powershell
uv venv .venv-opacus --python 3.11 --seed
uv pip install --python .\.venv-opacus\Scripts\python.exe -r requirements-opacus.txt
```

### Phase 2 Run Order (P0 → P7)

```powershell
# P0: Federated preprocessing (v1-fed) & LightGBM check
.\.venv\Scripts\python.exe -m src.fed_stats

# P1: Bank split stats & per-bank strictly causal graphs
.\.venv\Scripts\python.exe -m src.fed_bank_graph

# P2: Non-federated centralized & local-only baselines on v1-fed (val only)
.\.venv\Scripts\python.exe -m src.fed_baselines

# P3: Plain-PyTorch FedAvg (E=1, E=3; Flower/Ray crashed on Windows smoke test)
.\.venv\Scripts\python.exe -m src.fed_server

# P4: Strong non-IID splits (Dirichlet label skew & ProductCD cut-graph + FedProx + oracle)
.\.venv\Scripts\python.exe -m src.fed_noniid
.\.venv\Scripts\python.exe -m src.fed_p4_followup

# P5: Byzantine attacks (label_flip, sign_flip_scaled, random_noise), FLTrust & CoordMedian
.\.venv\Scripts\python.exe -m src.fltrust

# P6: Client-level DP-FedAvg + DP+FLTrust (CausalGAT) & optional record-level Opacus (BaselineMLP)
.\.venv\Scripts\python.exe -m src.fed_dp
.\.venv-opacus\Scripts\python.exe -m src.fed_dp_mlp_opacus

# P7: Pre-registered final evaluation (val repro checks -> single-pass test + 50-window monitor)
.\.venv\Scripts\python.exe -m src.fed_p7_eval --phase train
.\.venv\Scripts\python.exe -m src.fed_p7_eval --phase eval
.\.venv-opacus\Scripts\python.exe -m src.fed_p7_opacus_eval

# Full test suite (Phase 1 + Phase 2)
.\.venv\Scripts\python.exe -m pytest -v -rs tests/
```

### Phase 2 Simplifications
- **Simulated banks** (`card1` hash `bank_id`, Dirichlet skew, `ProductCD` mapping) rather than real multi-institution silos.
- **Pooled feature selection** (`v1` `K=100` list and `V`-pruning reused in `v1-fed`).
- **Simulated trusted root set** (earliest `2,000` train rows removed from bank data for `FLTrust`).
- **Plain PyTorch simulation loop** instead of Flower (no real network/cryptographic secure aggregation; `ε_central` assumes secure aggregation).
- **Non-adaptive attacks & fixed attacker banks**; clean pooled `val` used for `best_round` selection (except fixed-round DP runs).
- **Bank-level vs record-level DP:** bank-level DP protects bank participation; Opacus record-level DP protects individual transactions and applies **only** to `BaselineMLP`, not `CausalGAT`.
- **`test` and `monitor` were already evaluated once in Phase 1 (`m6`)**; all P7 choices were pre-registered on `val`.
