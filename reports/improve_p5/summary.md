# Improve P5 Summary (`improve-p5-gnn-fed-infra`)

**Branched from:** `phase2-fed` (`262c058`; PR #2 untouched)  
**Scope:** Infrastructure & realism fixes for federated **`CausalGAT`** (`v1-fed` `val` only, 3 seeds `42/43/44`, zero `test`/`monitor` access, `src/model.py` unmodified).

## 1. Federated Feature Ranking (Zero Raw Rows Shared)
| Config | Method | Numeric Features | Val PR-AUC | ROC-AUC | Rec@1%FPR | Diff vs `all88` |
|---|---|---:|---:|---:|---:|---:|
| `v1_fed_all88` *(ref)* | Pooled `v1` ranking | 88 | `0.5348 ± 0.0033` | `0.8812` | `0.4630` | `0.0000` |
| `fed_cohen_top70` | Exact federated Cohen's `|d|` | 70 | `0.5255 ± 0.0096` | `0.8734` | `0.4575` | `-0.0093` |
| **`fed_gat_enc_top70`** | **GNN-native encoder-col L2 norm** | 70 | **`0.5279 ± 0.0025`** | **`0.8791`** | `0.4528` | **`-0.0069`** |

- Univariate Cohen's `|d|` dropped non-linear heavy-tailed features (`TransactionAmt`, `amt_log`, `card1_freq`, `addr1_freq`). GNN-native encoder-column L2 norm (averaged across the 5 banks after 2 local epochs, zero raw data shared) **kept all four**, cut seed std **`4×`** (`0.0096 → 0.0025`), and narrowed the drop to **`-0.0069`** while removing **20.5%** of numeric features.

## 2. Realistic Cross-Bank Cut-Graph Split (`hash(card2)`)
| Edge Type | Total Edges | Removed Cross-Bank | Loss Share |
|---|---:|---:|---:|
| `uid` | 1,412,405 | 0 | `0.00%` |
| `card1_addr1` | 2,253,221 | 21,870 | `0.97%` |
| `device_id31_id33` | 0 | 0 | `0.00%` |
| `pemail_addr1_card1` | 1,517,302 | 15,263 | `1.01%` |
| **TOTAL** | **5,182,928** | **37,133** | **`0.72%`** |

- Bank sizes (`train`): `b0=65,159 (3.57%)`, `b1=60,423 (3.19%)`, `b2=76,173 (3.65%)`, `b3=42,394 (2.12%)`, `b4=28,851 (4.02%)`.
- **`FedAvg E=1` on `card2_hash_cut`:** PR-AUC **`0.5314 ± 0.0047`**, ROC **`0.8696`**, Rec@1% **`0.4604`** (matches `mild bank_id` `0.5313 ± 0.0093` with **`2×` tighter std**).

## 3. Pairwise Additive-Masking `SecAgg` Verification (Real Round-1 `CausalGAT` Updates)
- **`max_abs_err_vs_plaintext`:** **`3.725e-09`** *(target `< 1e-5`: **PASS**)*
- **`masked_to_raw_norm_ratio`:** **`502.2×`** *(completely obscures every individual client update from the server while masks cancel exactly upon summation).*

## 4. Files Added
- `src/p5_fed_infra.py`, `src/p5_fed_feat_gat.py`, `tests/test_p5_fed_infra.py` (`3/3` passed), `reports/improve_p5/p5_*.{csv,json}`, `summary.md`.
