# FEDBANK Experiment Protocol: Canonical Baselines, Threshold Selection, and Evaluation Integrity

**Document Version:** 1.0  
**Date:** 2026-10-19  
**Status:** Canonical Reference Protocol  
**Repository Branch:** `fix/graph-evaluation-and-ablation`  
**Target Environment:** Linux (Ubuntu/WSL2), Python 3.11.16, CUDA 12.6, RTX 4050 Laptop GPU (6 GB VRAM)

---

## 1. Principles of Evaluation Integrity

To avoid metric inflation, feature leakage, and false claims of GNN superiority, FEDBANK adheres to the following principles:

1. **Chronological Realism:**
   Transactions arrive strictly in time order. Splits are partitioned along the time axis ($t_{\text{train}} < t_{\text{val}} < t_{\text{test}} < t_{\text{monitor}}$). No random k-fold or shuffling across the time boundary is permitted.
2. **Train-Only Parameter Fitting:**
   All scalers (StandardScaler, RobustScaler), missing-value imputers (KNN Imputer), frequency tables, KMeans cluster centers, and anomaly feature parameters must be computed strictly on the training partition.
3. **Strict Validation-Only Model Selection & Early Stopping:**
   Hyperparameter choices, layer configurations, and checkpoint selection use validation AUPRC. The test partition is strictly a holdout set evaluated once on the final frozen checkpoint.
4. **Frozen Decision Threshold:**
   Decision thresholds for binary classification (maximizing $F_1$) are selected strictly on the validation set:
   $$\tau^* = \arg\max_{\tau} F_1(\mathbf{y}_{\text{val}}, \mathbf{\hat{p}}_{\text{val}} \ge \tau)$$
   $\tau^*$ is then applied frozen to the test set: $\mathbf{\hat{y}}_{\text{test}} = \mathbb{I}(\mathbf{\hat{p}}_{\text{test}} \ge \tau^*)$. Test-set threshold searching is strictly forbidden.
5. **Multi-Seed Stability:**
   Shortlisted architectures are evaluated across multiple seeds ($S = [42, 43, 44]$), and both individual runs and mean $\pm$ standard deviation are reported.

---

## 2. Dataset Partitioning & Schema Definition

### 2.1 Chronological Splits
| Split | Node Count ($N$) | Time Range ($t_{\min} \to t_{\max}$) | Purpose |
| :--- | :--- | :--- | :--- |
| **Train** | 273,000 | Day 0 to Day ~127 | Model optimization, feature statistics, KMeans fitting |
| **Validation** | 58,500 | Day ~127 to Day ~154 | Early stopping, threshold selection, hyperparameter tuning |
| **Test** | 58,500 | Day ~154 to Day ~182 | Final out-of-time evaluation |
| **Monitor** | 200,540 | Day ~182 to Day ~240 | Temporal drift monitoring (50 contiguous chronological windows) |
| **Total** | **590,540** | Day 0 to Day ~240 | 100% of IEEE-CIS dataset rows accounted for |

### 2.2 Feature Contract (Track A - Selected Features)
- **Feature Count:** Exactly 48 columns conforming to `fedbank_schema_v1.json`.
- **Data Type:** `torch.float32` / `float32`. Zero non-finite values (NaN/inf).
- **Prohibited Attributes:** High-cardinality raw IDs, target labels (`isFraud`), split markers, and timestamp proxies (`transaction_month`, `transaction_year`) are strictly excluded from node feature matrices.

---

## 3. Evaluated Model Architectures

All neural architectures share identical hidden dimension (128), layer count (3), normalization (LayerNorm only, NO BatchNorm for federation compatibility), and dropout rate (0.3).

| Architecture | Model Family | Key Structural Characteristic | Input Features |
| :--- | :--- | :--- | :--- |
| **LightGBM (Tuned)** | Gradient Boosted Decision Tree | GBDT tabular baseline. Tuned with early stopping on validation AUPRC (unweighted, max_depth=8, num_leaves=63, lr=0.03). | 48 Tabular Features |
| **Tabular MLP** | Fully-Connected Neural Network | 3 layers, LayerNorm, ReLU, Dropout 0.3. Direct neural comparison without graph connectivity. | 48 Tabular Features |
| **GCN** | Graph Convolutional Network | 3 layers of `GCNConv`, LayerNorm, ReLU, Dropout 0.3. Uniform neighborhood convolution. | 48 Tabular Features + Graph Edges |
| **GraphSAGE** | Sample and Aggregate Network | 3 layers of `SAGEConv` (mean aggregation), LayerNorm, ReLU, Dropout 0.3. Inductive neighborhood sampling. | 48 Tabular Features + Graph Edges |
| **GAT (Baseline)** | Graph Attention Network | 3 layers of `GATConv` (4 heads $\times$ 32 dims = 128 hidden), LayerNorm, ELU, Dropout 0.3. No skip connections. | 48 Tabular Features + Graph Edges |
| **ResidualGAT (Repaired)** | Graph Attention Network + Residuals | 3 layers of `GATConv` (4 heads $\times$ 32 dims) + LayerNorm + Linear projection shortcut ($48 \to 128$) on layer 1 and identity shortcuts on layers 2–3. Prevents tabular over-smoothing. | 48 Tabular Features + Graph Edges |
| **ResidualGAT (No-Edges)** | Isolated Node Graph Baseline | Identical ResidualGAT architecture evaluated with empty edge index `(2, 0)` to measure exact marginal value of graph structure. | 48 Tabular Features |

---

## 4. Hyperparameter Tuning & Protocol

### 4.1 LightGBM Protocol
- Early stopping monitored on: `average_precision` (validation AUPRC).
- Stopping rounds: 30.
- Maximum trees: 500.
- Class weighting findings: Unweighted (`scale_pos_weight = 1.0`) produces optimal AUPRC (0.5210 Val / 0.4240 Test). Extreme positive weighting (e.g. 29.0) causes severe probability calibration degradation (Test AUPRC 0.2528) due to early gradient saturation.

### 4.2 GNN Training Protocol
- Optimizer: `AdamW` (learning rate: $1 \times 10^{-3}$, weight decay: $1 \times 10^{-4}$).
- Minibatch Sampler: `NeighborLoader` with sample sizes $[10, 5, 2]$ for training, evaluated strictly on seed nodes (`batch_size = 2048`).
- Loss Function: Binary Cross-Entropy with Logits (`pos_weight = n_neg / n_pos`). For focal experiments: $\alpha$-balanced Focal Loss ($\alpha = 0.25$, $\gamma = 2.0$) without redundant double-weighting.
- Early Stopping: Monitored on validation AUPRC with patience = 4 epochs. Checkpoint with highest validation AUPRC is restored.

---

## 5. Metrics Suite

1. **AUPRC (Area Under Precision-Recall Curve):** Primary metric for fraud detection under extreme class imbalance (~3.5% positive prevalence).
2. **ROC-AUC:** Secondary metric measuring ranking quality across all false positive rates.
3. **Threshold-Frozen F1 Score:** $F_1 = 2 \cdot \frac{P \cdot R}{P + R}$ evaluated at the validation-selected decision threshold.
4. **Recall at 1% FPR:** Fraud detection rate when allowing at most 1 false alarm per 100 genuine transactions.
5. **Top-1% and Top-5% Precision:** Fraction of true frauds among the highest risk transactions flagged.

---

## 6. Output Artifacts & Verification Files
- Metrics Table: `results/canonical_benchmarks.csv`
- Epoch Histories: `results/training_histories.csv`
- Best Checkpoints: `results/checkpoints/`
- Audit Record: `reports/agent_audit.md`
