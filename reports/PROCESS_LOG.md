# FEDBANK Phase 1 Reboot — Process & Experiment Log

> Living technical walkthrough documenting every step, design decision, bug fixed from the legacy pipeline, and empirically verified result on branch `reboot-phase1`.

---

## Overview & Reboot Rules
The previous pipeline (`legacy/`) suffered from silent schema/encoding bugs (e.g., `M4` values `M0/M1/M2` mapped to `-1` via a T/F table; 16 sparse columns collapsed by 1%/99% winsorizing; IQR scaling clipping spiky ratios; raw integer codes treated as Euclidean magnitudes; bidirectional graph edges leaking future transactions; hard-coded Linux/WSL RAPIDS paths).

Under `FEDBANK_REBOOT.md`, Phase 1 was rebuilt natively on Windows (`PyTorch 2.6.0+cu126` on RTX 4050 6 GB, CPU pandas/NumPy/scikit-learn/LightGBM) with strict rules:
1. All parameters, vocabularies, scalers, and pruning/selection rules fitted **on `train` only** (`273,000` rows).
2. Strict chronological causality (`TransactionDT`, tie-broken by `TransactionID`) across both feature engineering and graph edges.
3. No `WSL`, no `RAPIDS`, no `PyTorch Geometric`; `seed = 42` everywhere; relative paths via `pathlib`.

---

## Milestone 1 (M1): Environment, Legacy Archive, Load, Split & Raw Audit
**Files:** `config.yaml`, `src/io.py`, `src/split.py`, `notebooks/01_data_audit.ipynb`, `reports/data_audit.csv`

1. **Workspace & Environment:**
   - Created git branch `reboot-phase1`, archived old `scripts/`, `notebooks/`, `artifacts/`, `reports/`, `configs/`, `results/`, `tests/`, `phase1-report/`, and old `.md` specs into `legacy/` (with `legacy/data_old/` gitignored), and moved `train_transaction.csv` + `train_identity.csv` into `data/raw/`.
   - Created `.venv` with CPython `3.11.16`, `torch==2.6.0+cu126` (verified `CUDA True` on `NVIDIA GeForce RTX 4050 Laptop GPU`), and CPU data/ML packages.
   - Checked system RAM: `15.61 GiB` (`< 16 GiB`), enabling blockwise `V`-column processing (`v_block_size: 50`).
2. **Load & Schema Normalization (`src/io.py`):**
   - Left-joined `train_transaction.csv` and `train_identity.csv` on `TransactionID` (`validate="one_to_one"`), asserting `590,540` rows and unique IDs.
   - Normalized `id-xx` → `id_xx`, kept `TransactionID`/`TransactionDT` as `int64` and `isFraud` as `int8`, loaded numeric features as `float32`, and loaded string categoricals as nullable `string` dtype so nulls remain `pd.NA` (never `"nan"`).
3. **Chronological Split (`src/split.py`):**
   - Sorted deterministically by `(TransactionDT, TransactionID)` and split by position with zero timestamp overlap:
     - `train`: `273,000` rows (`9,091` fraud, `0.033300`, `DT 86,400–6,630,813`)
     - `val`: `58,500` rows (`2,115` fraud, `0.036154`, `DT 6,630,815–8,142,133`)
     - `test`: `58,500` rows (`2,164` fraud, `0.036991`, `DT 8,142,140–9,775,254`)
     - `monitor`: `200,540` rows (`7,293` fraud, `0.036367`, `DT 9,775,289–15,811,131`; first `150,000` assigned to `50` drift windows of `3,000` rows `window_id 0..49`, rest `-1`)
4. **Raw Audit (`notebooks/01_data_audit.ipynb` → `reports/data_audit.csv`):**
   - Audited all `434` columns (dtype, missing %, unique count, top-value share, train→val PSI).
   - Explicitly classified numeric `id_` columns: `id_01–id_11` kept as continuous/count numerics; `id_13, id_14, id_17–id_22, id_24–id_26, id_32` classified as discrete categorical codes (`categorical_numeric_id_code`).
   - Verified `M4` retained 3 distinct values (`M0`/`M1`/`M2`, `50.46%` missing) and identified `V107` as strictly constant (`1.0`) on `train`.

---

## Milestone 2 (M2): Causal Features, Encodings, Transforms & Leakage Tests
**Files:** `src/features.py`, `src/encode.py`, `src/transform.py`, `src/select.py`, `tests/test_{leakage,causality,dataset}.py`, `reports/feature_ranking.csv`

1. **Causal Engineered Features (`src/features.py`):**
   - Built `amt_log`, `amt_cents` (computed in `float64` to avoid float32 ULP drift), `amt_is_round`, cyclical `hour_sin/cos` and `dow_sin/cos` (offsets from `TransactionDT` origin).
   - Built client entity key `uid = card1_card2_card3_card5_addr1_(day - D1)`. Rows missing `card1`, `addr1`, or `D1` receive unique per-row keys `__UNIQ_<TransactionID>` (never pooled). `uid` is used only for causal history and graph edges, never as a model feature.
   - Computed strictly past-only `uid` history (`uid_prior_count`, `uid_first_seen`, `uid_log_time_since_prev`, `uid_amt_to_prior_mean`) in a single chronological pass, plus `has_identity`, `email_match`, and `missing_key_count`.
   - Computed deterministic `bank_id = sha256(card1 or TransactionID) % 5` (unused in Phase 1; reserved for Phase 2 federated splits).
2. **Train-Only Cleaning, Encoding & Numeric Transforms (`src/encode.py`, `src/transform.py`):**
   - Replaced `±inf → NaN` and dropped train-constant (`V107`) and exact-duplicate (`0`) columns.
   - Encoded 9 high-cardinality columns (`card1..addr2`, email domains, `DeviceInfo`) via `log1p(train frequency)` and 40 low-cardinality/numeric-code categoricals via embedding indices (`0=missing`, `1=unseen`, `2..=train values`, keeping `M4` at `vocab_size=5`).
   - Deduplicated missing indicators by exact train missingness mask (`miss_pat_*`), imputed continuous columns with train median, applied `log1p` to non-negative columns with train skew `> 2`, and standardized with train mean/std + `±5` clipping (leaving binary flags unscaled).
3. **Train-Only V Pruning & Time-Ordered Ranking (`src/select.py`):**
   - Grouped `V` columns by train missingness pattern (`14` groups) and pruned pairs with `|r| >= 0.95` blockwise (`272` kept, `66` dropped → `379` numeric + `40` categorical = `419` features).
   - Ranked features using 3 expanding time-ordered folds inside `train` (permutation PR-AUC drop on each later holdout; mean fold PR-AUC `0.6225`), plus a 60%→20% single-feature ROC-AUC consistency screen (`30 / 419` flagged `< 0.50` as removal candidates).
4. **Section 6 Verification (`pytest`):**
   - All `9 / 9` tests in `test_leakage.py`, `test_causality.py`, and `test_dataset.py` passed (train-only refit invariance, `isFraud`-shuffle independence, future-row deletion/mutation causality, no `NaN/inf`, no collapsed columns, exact train cardinalities & `M4` preservation).

---

## Milestone 3 (M3): Dataset Proof & Freezing `v1`
**Files:** `src/metrics.py`, `notebooks/02_dataset_proof.ipynb`, `reports/dataset_proof.md`, `reports/closeout/d0_d2_old_vs_corrected.csv`, `data/processed/*`, `artifacts/{features,transforms,vocab}.json`

Evaluated `D0 → D5 + X1 + X2` on `train → val` across 3 seeds `(42, 43, 44)` with **LightGBM** and **SmallMLPJudge** (embeddings + LayerNorm). **Pooled-train note:** All `v1` preprocessing, vocabularies, scaling, V-pruning, and feature selection were fitted on **pooled `train` data (`273,000` rows)**, **not per bank** (Phase 2 will refit/aggregate per `bank_id` using `clean_unscaled.parquet`).

- **Bug found & corrected in close-out (`D0`–`D2`):** Original M3 `D0` (`0.5491 / 0.5194`), `D1` (`0.5574 / 0.5261`), and `D2` (`0.5519 / 0.5227`) were affected by a `z_clip=5.0` guard bug when `apply_scaling=False` (clipping unscaled raw values at `±5.0`). With the guard fixed (`z_clip=None` when unscaled, `v1` SHA-256 unchanged), corrected `train → val` scores (`reports/closeout/d0_d2_old_vs_corrected.csv`) are:
  - `D0_corrected`: LGB `0.5835 ± 0.0048`, MLP `0.3848 ± 0.0228` (`ROC 0.8399`)
  - `D1_corrected`: LGB `0.5881 ± 0.0024`, MLP `0.3990 ± 0.0026` (`ROC 0.8460`)
  - `D2_corrected`: LGB `0.5869 ± 0.0012`, MLP `0.4031 ± 0.0019` (`ROC 0.8489`)
- **`D3` (`+log1p + StandardScaler + ±5 clip`, `0.5852` LGB / `0.5201` MLP):** Against the original raw-clipped `D2` (`0.5227`), `D3` did **not** improve the MLP (`0.5227 → 0.5201`), and was kept for standard scaling (`ROC 0.8636 → 0.8741`, lower std `0.0051 → 0.0017`). Against corrected unclipped `D2` (`0.4031`), `D3` improved the MLP by **`+0.1170` PR-AUC**.
- **vs Paper Scaling (`X2`: RobustScaler + 1/99 winsorizing):** `D3` beat `X2` on both LightGBM (`0.5852` vs `0.5788`) and MLP (`0.5201` vs `0.5164`).
- **V-pruning (`D4`, 419 feats) & K Sweep (`D5`):** `D4` (`0.5886 / 0.5209`); `K=38` (`0.5616 / 0.4982`), `K=48` (`0.5674 / 0.5088`), `K=64` (`0.5751 / 0.5223`), **`K=100` (`0.5770 ± 0.0034` / `0.5323 ± 0.0055`)**. `D5_K100` (`88` numeric/flags + `12` categoricals) gave peak MLP PR-AUC (`+0.1475` over corrected `D0`) with `4.3×` fewer features, though under M3's fixed 300-tree (`lr=0.05`) LightGBM judge it is `-0.0065` below corrected `D0` (`0.5835`); under M5's `val` early-stopped LightGBM (`lr=0.03`), `v1` reaches `0.5890 ± 0.0022`.
- **Imputation (`X1`: KNN vs Median) & Time-Consistency Filter:** Median beat `KNNImputer` (`n_neighbors=5`, 1,000 train reference rows) on both LightGBM (`0.5770` vs `0.5719`) and MLP (`0.5323` vs `0.5312`); dropping the 30 `AUC < 0.50` features did not exceed 1 std.
- **Frozen `v1` Export:** Exported `X_num.npy` `[590540, 88]`, `X_cat.npy` `[590540, 12]`, `y.npy` `[590540]`, `meta.parquet`, `clean_unscaled.parquet`, and SHA-256-hashed `artifacts/{features,transforms,vocab}.json`.

---

## Milestone 4 (M4): Causal Entity Graph
**Files:** `src/graph.py`, `tests/test_graph.py`, `reports/graph_report.md`, `reports/graph_ablation.csv`, `data/processed/graph_v1.npz`, `artifacts/graph_meta.json`

1. **Strict Temporal Causality (`src/graph.py`):**
   - Built fixed-width neighbor tensors (`nbr[590540, 26]`, `etype[590540, 26]`, `mask[590540, 26]`, `log_dt[590540, 26]`) in pure NumPy/PyTorch.
   - Grouped transactions by identical `TransactionDT` and queried all nodes in a batch before committing any node in that batch, guaranteeing `TransactionDT[src] < TransactionDT[dst]` strictly for every edge (zero same-second leakage).
   - Slot `0` is always a self-loop (`etype=4`, `mask=True`, `log_dt=0.0`) so isolated nodes never produce `NaN` in softmax attention.
   - Skipped missing key components and blocked generic device keys exceeding `1%` of `train` (`Windows|chrome 63.0|1920x1080`, `iOS Device|mobile safari 11.0|1334x750`).
2. **Edge-Type Ablation (`train -> val`, 3 seeds, 1-hop Causal GAT Probe):**
   - `all_types_0123`: PR-AUC `0.5173 ± 0.0052`, ROC-AUC `0.8730`, Rec@1%FPR `0.4430`
   - `drop_type0_uid`: PR-AUC `0.5174 ± 0.0087`
   - `drop_type1_card_addr`: PR-AUC `0.5170 ± 0.0028`
   - `drop_type2_device` (`[0, 1, 3]`): PR-AUC `0.5225 ± 0.0089`, ROC-AUC `0.8752`, Rec@1%FPR `0.4467`. Note: `0.5225` vs `0.5173` (`+0.0052`) is **within seed variation (`std 0.0089`)** — it was dropped by the pipeline threshold against `all_types_0123`'s std (`0.0052`), and Type 2 also had the lowest coverage (`14.23%`) and lift (`9.80x`).
   - `drop_type3_pemail`: PR-AUC `0.5180 ± 0.0019`
   - **`self_only_no_edges`:** PR-AUC **`0.5223 ± 0.0060`**, ROC-AUC `0.8787` — **edges showed no measurable gain on `val` PR-AUC** over the no-edge probe.
3. **Final Graph `v1` (`[0, 1, 3]`):**
   - `2,017,896` train entity edges (`mean_in_degree = 7.39`, `p95 = 18.0`, `21.19%` isolated), overall edge homophily `0.9744`, `P(y_src=1 | y_dst=1) = 0.5325` (`15.99x` base rate).
   - Type 0 (`uid`): `479,868` edges, `25.32x` lift; Type 1 (`card1_addr1`): `951,566` edges, `10.34x` lift; Type 3 (`pemail_addr1_card1`): `586,462` edges, `13.43x` lift.

---

## Milestone 5 (M5): Causal GAT Training & 3-Model Comparison (`val`)
**Files:** `src/sampler.py`, `src/model.py`, `src/train.py`, `notebooks/03_gat_train.ipynb`, `reports/m5_*.csv`, `reports/m5_*.png`, `artifacts/m5_summary.json`

1. **Architecture & Sampler (`src/sampler.py`, `src/model.py`):**
   - Built pure-PyTorch 3-hop `CausalNeighborSampler` with fanout `[10, 5, 3]` (most recent first) and `torch.unique` subgraph compaction.
   - Built `CausalGAT`: `NodeInputEncoder` (scaled numerics + categorical embeddings → `128`), 3 `CausalGATLayer`s (`4` heads × `32` dims, residual + `LayerNorm`, dropout `0.3`, edge-type + `log_dt` attention conditioning, `-1e4` fp16-safe mask), single logit head. Peak VRAM: `600–604 MB` at `batch_size=1024`.
   - Built matched-capacity `BaselineMLP` (same `NodeInputEncoder` + 3 residual LayerNorm blocks, dropout `0.3`).
2. **Sanity Checks (`src/train.py`):**
   - **Overfit 2,000 train nodes** (`batch_size=256`, `lr=1e-3`, 85 epochs): `final_loss = 0.0939`, `PR-AUC = 0.9246`, `ROC-AUC = 0.9569`, `Acc = 0.9840` (`1.0000` PR-AUC at `dropout=0.0` in 60 epochs).
   - **Shuffled train labels** (8 epochs): epoch-8 `val PR-AUC = 0.0679` (near `val` fraud rate `0.0362`; `Rec@1%FPR = 0.0217`), confirming no label leakage.
3. **`pos_weight` Ablation (`val`, seed `42`):**
   - `pw = 1.0`: PR-AUC `0.5283`, ROC-AUC `0.8774`, Rec@1%FPR `0.4582`
   - **`pw = sqrt(neg/pos) = 5.3879`:** PR-AUC **`0.5307`**, ROC-AUC **`0.8815`**, Rec@1%FPR **`0.4652`** (selected)
   - `pw = neg/pos = 29.030`: PR-AUC `0.5265`, ROC-AUC `0.8753`, Rec@1%FPR `0.4577`
4. **3-Seed Comparison on Frozen `v1` (`val`, seeds `42, 43, 44`, mean ± std):**
   - **LightGBM:** PR-AUC **`0.5890 ± 0.0022`**, ROC-AUC **`0.9168`**, Rec@1%FPR **`0.5023`**, F1 **`0.5671`**, BalAcc **`0.7536`**, Acc **`0.9714`**
   - **BaselineMLP:** PR-AUC `0.5374 ± 0.0070`, ROC-AUC `0.8743`, Rec@1%FPR `0.4648`, F1 `0.5326`, BalAcc `0.7260`, Acc `0.9706`
   - **CausalGAT:** PR-AUC `0.5337 ± 0.0069`, ROC-AUC `0.8780`, Rec@1%FPR `0.4645`, F1 `0.5336`, BalAcc `0.7269`, Acc `0.9707`
5. **Honest Assessment & Edge-Slice Diagnosis (`val` 3-seed ensembles):**
   - **`CausalGAT` (`0.5337`) did not beat `BaselineMLP` (`0.5374`) on `val` PR-AUC, and `LightGBM` (`0.5890`) beat both.**
   - Slice analysis on `val`:
     - `isolated_deg0` (`8,909` nodes, `9.41%` fraud): LGB `0.7876`, MLP `0.7737`, GAT `0.7707`
     - `has_uid_edge` (`32,513` nodes, `2.83%` fraud): LGB `0.4454`, MLP `0.3775`, GAT `0.3789` (MLP already uses engineered `uid` velocity/amount features)
     - `no_uid_only_t1_t3` (`17,078` nodes, `2.09%` fraud): LGB `0.4382`, MLP `0.4240`, GAT `0.4137` (`-0.0103` drop: Type 1 `card1+addr1` and Type 3 `P_emaildomain+addr1+card1` pool broader legitimate cardholders/webmail domains and dilute fraud signals).

---

## Milestone 6 (M6): Single-Pass Test Evaluation, 50-Window Drift Curve & README
**Files:** `src/train.py` (`--stage m6`), `reports/m6_test_results.csv`, `reports/m6_test_per_seed.csv`, `reports/m6_drift_windows.csv`, `reports/m6_drift_curve.png`, `artifacts/m6_summary.json`, `README.md`

1. **Single-Pass Test Evaluation (`58,500` rows, thresholds frozen on `val`):**
   - **LightGBM:** PR-AUC **`0.5360 ± 0.0017`** (ensemble `0.5408`), ROC-AUC **`0.9029 ± 0.0011`**, Rec@1%FPR **`0.4248 ± 0.0024`**, F1 `0.5040`, BalAcc `0.7107`, Acc `0.9685`
   - **BaselineMLP:** PR-AUC `0.4909 ± 0.0080` (ensemble `0.5092`), ROC-AUC `0.8567 ± 0.0040`, Rec@1%FPR `0.3886 ± 0.0056`, F1 `0.4626`, BalAcc `0.6803`, Acc `0.9684`
   - **CausalGAT:** PR-AUC `0.4847 ± 0.0049` (ensemble `0.5038`), ROC-AUC `0.8670 ± 0.0112`, Rec@1%FPR `0.3795 ± 0.0099`, F1 `0.4575`, BalAcc `0.6771`, Acc `0.9682` (`CausalGAT` did not beat `BaselineMLP` on PR-AUC, and `LightGBM` beat both).
2. **50-Window Temporal Drift (`monitor` windows `0..49`, `150,000` rows, 3-seed ensembles):**
   - **Mean across 50 windows (PR-AUC / ROC-AUC / Rec@1%FPR / Acc):**
     - `LightGBM`: `0.4914` (`0.1873–0.7436`) / `0.8868` / `0.4011` / `0.9676`
     - `BaselineMLP`: `0.4675` (`0.1946–0.7139`) / `0.8532` / `0.3821` / `0.9706`
     - `CausalGAT`: `0.4658` (`0.1993–0.7197`) / `0.8671` / `0.3813` / `0.9660`
   - **Early (`0..9`) vs Late (`40..49`) Drift:**
     - `CausalGAT` lost less ROC-AUC (`-0.0242`, `0.8781 → 0.8540`) than `BaselineMLP` (`-0.0446`, `0.8760 → 0.8314`), **but its PR-AUC fell about as much (`-0.1771`, `0.5570 → 0.3799` vs MLP `-0.1803`, `0.5633 → 0.3829`; Recall@1%FPR `-0.1254` vs `-0.1305`), and LightGBM also dropped `-0.1672` (`0.5859 → 0.4187`). Neither GAT nor the other models are drift-robust.**
     - Calibrated Accuracy stayed flat near `96.1–97.1%` throughout despite the `~0.17–0.18` PR-AUC drop, demonstrating why accuracy alone masks fraud-detection degradation.
3. **Documentation:** Updated `README.md` with the native Windows setup, repo structure, runbook, observed metrics, and documented departures from Menezes & Filho (IEEE Access 2025).

