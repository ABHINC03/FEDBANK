# FEDBANK Phase 2 Final Summary (`phase2-fed`)

**Branch:** `phase2-fed` (from `main` at `653c820`, tag `phase1-v1` at `bed5e75`)  
**Dataset:** `v1-fed` (`data_sha256`: `519799233216c4f1e40741e98dede9f09b2a2877c8056364cf52c53e1b3c38c9`; frozen `v1` and `graph_v1` unchanged)  
**Seeds:** `42, 43, 44` (`mean ± std`) | **Thresholds:** F1-optimal and `1% FPR` fitted strictly on `val` per checkpoint and seed  
**Test / Monitor Reuse Notice:** The `test` (`58,500` rows) and `monitor` (`50` chronological windows, `150,000` rows) splits were **already seen once in Phase 1 (`m6`)**. All Phase 2 P7 configurations were **pre-registered on validation before P7 ran**, with zero post-hoc changes after seeing `test` or `monitor`.

---

## 1. Final Benchmark Table (Phase 1 vs Phase 2 P7)

All Phase 2 neural rows use `CausalGAT` on `v1-fed` unless labeled `BaselineMLP`. `val` PR-AUC reproduction checks passed within `0.0000` diff on every retrained `ProductCD`, Byzantine (`P5`), `DP-FedAvg` (`σ=0.01, 1.0`), and Opacus `FedAvg-MLP` configuration (`σ=0.0` `fp32` matched prior AMP `0.5207` at `0.5194`, diff `-0.0012`).

| Setting | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Test Rec@1%FPR | Test F1 (@val thr) | Test Acc (@val thr) |
|---|---:|---:|---:|---:|---:|---:|
| **Phase 1 `LightGBM` (`v1`, ref)** | `0.5890 ± 0.0022` | `0.5360 ± 0.0017` | `0.9029 ± 0.0011` | `0.4248 ± 0.0024` | `0.5040` | `0.9685` |
| **Phase 1 `BaselineMLP` (`v1`, ref)** | `0.5374 ± 0.0070` | `0.4909 ± 0.0080` | `0.8567 ± 0.0040` | `0.3886 ± 0.0056` | `0.4626` | `0.9684` |
| **Phase 1 `CausalGAT` (`v1`, ref)** | `0.5337 ± 0.0069` | `0.4847 ± 0.0049` | `0.8670 ± 0.0112` | `0.3795 ± 0.0099` | `0.4575` | `0.9682` |
| **Centralized `BaselineMLP` (`v1-fed`, P2)** | `0.5372 ± 0.0074` | `0.4914 ± 0.0080` | `0.8567 ± 0.0035` | `0.3892 ± 0.0084` | `0.4624` | `0.9682` |
| **Centralized `CausalGAT` (`v1-fed`, P2)** | `0.5348 ± 0.0033` | `0.4882 ± 0.0009` | `0.8688 ± 0.0063` | `0.3823 ± 0.0063` | `0.4587` | `0.9680` |
| **Local-only `CausalGAT` mean pooled (mild `bank_id`, P2)** | `0.4532 ± 0.0043` | `0.4154 ± 0.0078` | `0.8153 ± 0.0136` | `0.3364 ± 0.0024` | `0.4109` | `0.9673` |
| **Local-only `CausalGAT` mean own-bank (mild `bank_id`, P2)** | `0.5281 ± 0.0034` | `0.4339 ± 0.0059` | `0.8311 ± 0.0087` | `0.3499 ± 0.0102` | `0.4224` | — |
| **`FedAvg E=1` (mild `bank_id`, P3)** | `0.5313 ± 0.0093` | `0.4816 ± 0.0060` | `0.8608 ± 0.0060` | `0.3778 ± 0.0083` | `0.4617` | `0.9670` |
| **`ProductCD` `FedAvg E=1` (cut graph, P4)** | `0.4479 ± 0.0216` | `0.3916 ± 0.0447` | `0.8328 ± 0.0125` | `0.3071 ± 0.0391` | `0.3918` | `0.9636` |
| **`ProductCD` `FedProx μ=0.3` (cut graph, P4)** | `0.4935 ± 0.0098` | `0.4501 ± 0.0018` | `0.8638 ± 0.0010` | `0.3506 ± 0.0021` | `0.4352` | `0.9652` |
| **`FLTrust` honest `k=0` (root=2k, P5)** | `0.5015 ± 0.0031` | `0.4696 ± 0.0074` | `0.8679 ± 0.0020` | `0.3660 ± 0.0101` | `0.4403` | `0.9707` |
| **`sign_flip_scaled k=2`: `FedAvg` (P5)** | `0.0611 ± 0.0163` | `0.0619 ± 0.0175` | `0.6261 ± 0.0736` | `0.0035 ± 0.0046` | `0.1335` | `0.8339` |
| **`sign_flip_scaled k=2`: `FLTrust` (P5)** | `0.4987 ± 0.0059` | `0.4624 ± 0.0172` | `0.8605 ± 0.0047` | `0.3637 ± 0.0185` | `0.4478` | `0.9658` |
| **`sign_flip_scaled k=2`: `CoordMedian` (P5)** | `0.4337 ± 0.0142` | `0.4044 ± 0.0210` | `0.8430 ± 0.0048` | `0.3173 ± 0.0115` | `0.4005` | `0.9662` |
| **`label_flip k=2`: `FedAvg` (P5)** | `0.3603 ± 0.0070` | `0.3397 ± 0.0217` | `0.8641 ± 0.0021` | `0.3241 ± 0.0492` | `0.4240` | `0.9618` |
| **`label_flip k=2`: `FLTrust` (P5)** | `0.5012 ± 0.0064` | `0.4648 ± 0.0122` | `0.8621 ± 0.0046` | `0.3677 ± 0.0107` | `0.4492` | `0.9657` |
| **`label_flip k=2`: `CoordMedian` (P5)** | `0.3395 ± 0.0319` | `0.3290 ± 0.0226` | `0.8612 ± 0.0078` | `0.3078 ± 0.0257` | `0.4260` | `0.9639` |
| **Client-DP `CausalGAT` `σ=0.0` clip-only (`ε=∞`, P6)** | `0.5194 ± 0.0108` | `0.4804 ± 0.0017` | `0.8598 ± 0.0037` | `0.3806 ± 0.0086` | `0.4618` | `0.9686` |
| **Client-DP `CausalGAT` `σ=0.01` (`ε_c=31,170.72`*, `ε_l=152,645.68`)** | `0.5082 ± 0.0014` | `0.4664 ± 0.0086` | `0.8711 ± 0.0040` | `0.3626 ± 0.0111` | `0.4441` | `0.9677` |
| **Client-DP `CausalGAT` `σ=1.0` (`ε_c=13.77`*, `ε_l=39.79`)** | `0.0511 ± 0.0129` | `0.0518 ± 0.0128` | `0.5822 ± 0.0715` | `0.0000 ± 0.0000` | `0.1239` | `0.5696` |
| **Opacus `FedAvg-MLP` non-DP (`T=20, ε=∞`, P6)** | `0.5181 ± 0.0005` | `0.4851 ± 0.0139` | `0.8562 ± 0.0041` | `0.3894 ± 0.0178` | `0.4673` | `0.9686` |
| **Opacus `FedAvg-MLP` `nm=1.0` (`ε=3.90 / 4.20 / 4.47`†)** | `0.4217 ± 0.0020` | `0.3929 ± 0.0046` | `0.8419 ± 0.0068` | `0.3024 ± 0.0036` | `0.3852` | `0.9653` |
| **Opacus `FedAvg-MLP` `nm=2.0` (`ε=1.32 / 1.42 / 1.51`†)** | `0.3890 ± 0.0029` | `0.3625 ± 0.0050` | `0.8368 ± 0.0070` | `0.2845 ± 0.0058` | `0.3674` | `0.9625` |

*\*`ε_central` (`σ√5`, `δ=1e-5`, `q=1`, `T=30`) **assumes secure aggregation** so the server never sees individual bank updates. Bank-level DP protects a bank's participation, **not** individual customers or transactions.*  
*†Record-level Opacus DP-SGD (`min / mean / max` per-bank `ε` at `δ=1e-5`, `T=20`, Poisson sampling, `max_grad_norm=1.0`) protects **individual transactions** within each bank and is **not** applied to `CausalGAT` because neighbor sampling breaks the per-record privacy assumption.*

> **Note on `DP-FedAvg` `σ=0.0` (clip-only):** `σ=0.0` (`0.5207` AMP in P6 / `0.5194` `fp32` in P7 val) matches P5 honest `FedAvg` last-round (`0.5208`); the ~`0.011` gap vs P3 `FedAvg E=1` (`0.5313`) is **last-round vs best-round**, not clipping.

---

## 2. Definition of "Bank-Weighted" & Per-Bank Test Tables

- **Bank-weighted metric definition:** For a split partitioned into banks `b ∈ {0..4}` with test row counts `n_b` (`N = Σ_b n_b`), the bank-weighted score is `Σ_b (n_b / N) × metric(y_b, p_b)` — each bank's own-bank metric averaged by its share of test rows. Unlike **pooled** scoring (which ranks all `N` rows globally and rewards cross-bank score calibration), bank-weighted scoring measures within-bank ranking quality only.
- On `ProductCD` (`cut graph`) test: `FedAvg E=1` bank-weighted PR-AUC is **`0.2528 ± 0.0175`** vs `FedProx μ=0.3` **`0.2572 ± 0.0015`** (both substantially lower than pooled `0.3916` / `0.4501` because `W` holds `80.9%` of test rows at a `2.21%` fraud rate).

### 2.1 Local-Only `CausalGAT` per Bank (Mild `bank_id`, P2 Checkpoints)
| Bank | Val Rows | Test Rows | Test Base Rate | Own-Bank Test PR-AUC | Pooled Test PR-AUC |
|---:|---:|---:|---:|---:|---:|
| 0 | 12,801 | 12,647 | `0.0337` | `0.3488 ± 0.0022` | `0.4069 ± 0.0142` |
| 1 | 11,737 | 11,793 | `0.0369` | `0.4442 ± 0.0208` | `0.4225 ± 0.0113` |
| 2 | 10,160 | 10,384 | `0.0407` | `0.5087 ± 0.0102` | `0.4306 ± 0.0108` |
| 3 | 10,407 | 10,293 | `0.0429` | `0.5029 ± 0.0118` | `0.4204 ± 0.0115` |
| 4 | 13,395 | 13,383 | `0.0327` | `0.3650 ± 0.0064` | `0.3966 ± 0.0197` |

### 2.2 `ProductCD` (Cut Graph) Side-by-Side Own-Bank Test PR-AUC
| Bank | `ProductCD` | Test Rows | Test Base Rate | `FedAvg E=1` (cut) | `FedProx μ=0.3` (cut) | `LocalOnly` (own-bank) |
|---:|---|---:|---:|---:|---:|---:|
| 0 | `W` | 47,299 | `0.0221` | `0.1617 ± 0.0114` | `0.1524 ± 0.0017` | `0.1593 ± 0.0093` |
| 1 | `C` | 7,027 | `0.1114` | `0.6574 ± 0.0312` | `0.7089 ± 0.0031` | `0.7595 ± 0.0092` |
| 2 | `H` | 1,447 | `0.1064` | `0.6578 ± 0.0381` | `0.6972 ± 0.0086` | `0.6487 ± 0.0086` |
| 3 | `R` | 1,880 | `0.0617` | `0.6678 ± 0.0991` | `0.7829 ± 0.0163` | `0.7721 ± 0.0048` |
| 4 | `S` | 847 | `0.0779` | `0.3698 ± 0.0792` | `0.4409 ± 0.0105` | `0.6451 ± 0.0790` |

---

## 3. 50-Window Monitor Drift (Single Pass, 3-Seed Ensembles)

Evaluated chronologically over `window_id 0..49` (`3,000` rows each, `150,000` total rows) using ensemble `val` thresholds. Plot: [`p7_monitor_drift.png`](p7_monitor_drift.png).

| Model | Mean PR-AUC | Early (0–9) | Late (40–49) | PR Drop | Mean ROC-AUC | ROC Drop (0–9 → 40–49) | Mean Rec@1%FPR | Mean BalAcc | Mean Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 1 `CausalGAT` (`v1`, ref) | `0.4658` | `0.5570` | `0.3799` | `-0.1771` | `0.8671` | `-0.0242` (`0.8781→0.8540`) | `0.3813` | `0.6950` | `0.9660` |
| Centralized `CausalGAT` (`v1-fed`) | `0.4662` | `0.5604` | `0.3849` | `-0.1755` | `0.8702` | `-0.0248` (`0.8817→0.8569`) | `0.3786` | `0.6625` | `0.9706` |
| `FedAvg E=1` (mild `bank_id`) | `0.4609` | `0.5492` | `0.3772` | `-0.1720` | `0.8622` | `-0.0227` (`0.8726→0.8499`) | `0.3816` | `0.6966` | `0.9655` |

`FedAvg E=1` tracks `Centralized CausalGAT` closely across all 50 chronological drift windows (`0.4609` vs `0.4662` mean PR-AUC), and suffers the same temporal concept drift (`-0.1720` PR-AUC from windows `0–9` to `40–49`).

---

## 4. Key Takeaways

1. **Federated preprocessing (`v1-fed`, P0) matches pooled `v1`:** exact on frequencies, vocabularies, `X_cat`, missing patterns, and moments given pooled medians; LightGBM `val` `0.5912` vs `0.5890`; `Centralized CausalGAT` test `0.4882` vs Phase 1 `0.4847`.
2. **Mild `bank_id` `FedAvg E=1` nearly matches centralized:** test `0.4816 ± 0.0060` (`-0.0067` vs centralized, `+0.0662` vs local-only pooled `0.4154`).
3. **Strong non-IID (`ProductCD`, P4):** the drop comes from feature/label client drift rather than cut cross-bank edges (oracle uncut-edge ablation `0.4272` vs cut `0.4479`). `FedProx μ=0.3` improves test pooled PR-AUC from `0.3916 ± 0.0447` to `0.4501 ± 0.0018` (`+0.0584`, `25×` tighter std).
4. **Byzantine defense (P5):** `FLTrust` neutralizes both `sign_flip_scaled k=2` (`FedAvg 0.0619 → FLTrust 0.4624` test) and `label_flip k=2` (`FedAvg 0.3397 → FLTrust 0.4648` test), at the cost of a small clean-case gap (`0.4696` vs `0.4816` `FedAvg`) and reliance on a clean root dataset.
5. **Privacy trade-off (P6):** client-level DP on a `445,717`-parameter GAT with only `5` banks (`q=1`) collapses sharply between `σ=0.01` (`0.4664` test, `ε_c=31,170.72`) and `σ=1.0` (`0.0518` test, `ε_c=13.77`). By contrast, record-level Opacus DP-SGD on `BaselineMLP` retains `0.3929` test PR-AUC at `ε_max=4.47` and `0.3625` at `ε_max=1.51`.
6. **Model-family reality check:** consistent with Phase 1, `CausalGAT` does **not** outperform `BaselineMLP` (`0.4882` vs `0.4914` test) or `LightGBM` (`0.5360` test).

---

## 5. Limitations

1. **Simulated banks:** Banks are partitioned synthetically from IEEE-CIS (`hashlib` hash of `card1` for the mild setting, Dirichlet card draw for label skew, and `ProductCD` mapping for feature skew) rather than real independent institutions. On `bank_id`, all 3 active edge types include `card1`, so cross-bank edge loss is artificially `0.0%`.
2. **Feature selection on pooled data:** `v1-fed` reuses the `K=100` feature list and `V`-column pruning selected on pooled `train` data in Phase 1 (`v1`).
3. **Simulated trusted root set:** `FLTrust` assumes the server holds a clean, representative `2,000`-row root dataset (`idx 0..1999`, `41` frauds), removed from bank training sets. Real deployments require carefully curated, drift-updated clean server data.
4. **Non-adaptive attacks and fixed attacker banks:** Only static, non-adaptive attacks (`label_flip`, `sign_flip_scaled`, `random_noise`) on fixed bank IDs (`{0}` or `{0, 1}`) were tested; colluding, stealthy, or FLTrust-aware adaptive attacks were not evaluated.
5. **Model selection on clean validation:** Early stopping and `best_round` selection (including inside the Byzantine `P5` runs) used clean pooled validation PR-AUC. Only the `DP-FedAvg` (`T=30`) and Opacus `FedAvg-MLP` (`T=20`) runs disabled validation early stopping.
6. **Bank-level vs record-level DP:** Client-level `DP-FedAvg` protects **bank participation** (not individual customers) and suffers severe dimension/noise collapse with `M=5` banks (`q=1`). Record-level Opacus DP-SGD protects **individual transactions** but applies only to `BaselineMLP`, not `CausalGAT` (neighbor sampling violates per-record independence).
7. **Plain PyTorch simulation loop instead of Flower:** `flwr==1.47.0` / `ray==2.56.0` on Windows emitted repeated `(raylet) Windows fatal exception: access violation` crashes during P3 testing, so P3–P7 use a framework-independent pure-PyTorch simulation loop (no networking, no secure-aggregation cryptography implemented — `ε_central` assumes secure aggregation).
8. **Prior Phase 1 evaluation of `test` and `monitor`:** Both `test` and `monitor` were already evaluated once in Phase 1 (`m6`). All P7 settings were pre-registered on `val` before running P7, with no post-hoc tuning.
