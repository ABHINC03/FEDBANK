# FEDBANK Phase 1 Audit Report: Graph Construction, Model Architectures, and Evaluation Integrity

**Date:** 2026-10-19  
**Auditor:** Lead ML Engineer & Code Auditor (Antigravity AI)  
**Branch:** `fix/graph-evaluation-and-ablation` (branched from `feature/graph-gnn` at `e1c5d01`)  
**Repository Root:** `/home/abhin/mainproject/FEDBANK`  
**Execution Environment:** Linux (Ubuntu/WSL2), Python 3.11.16, CUDA 12.6, NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM)  
**Status:** Audit Complete. No destructive changes made. All user files preserved.

---

## 1. Environment & Workspace Verification

### 1.1 Git Status & Branch Verification
- **Active Branch:** `fix/graph-evaluation-and-ablation`
- **Base Commit:** `e1c5d01` (head of `feature/graph-gnn`)
- **Untracked files:** `FEDBANK_ANTIGRAVITY_STRICT_PROMPT.md` (task specification, preserved untracked)
- **Git Safety Rule Compliance:** `main` branch is untouched. Dedicated repair branch active. No uncommitted user code overwritten.

### 1.2 Python & Dependency Stack
| Dependency | Version | Status / Notes |
| :--- | :--- | :--- |
| **Python** | 3.11.16 | Active interpreter: `/home/abhin/miniconda3/envs/fedbank/bin/python` |
| **PyTorch** | 2.6.0+cu126 | CUDA operational (`torch.cuda.is_available() == True`, Device: RTX 4050) |
| **PyG (torch_geometric)** | 2.8.1 | Fully functional with PyTorch 2.6 |
| **LightGBM** | 4.7.0 | Installed & operational |
| **XGBoost** | 3.2.0 | Installed & operational |
| **scikit-learn** | 1.9.1 | Installed & operational |
| **cuDF / CuPy** | 26.06.01 / 14.2.0 | RAPIDS tabular preprocessing completed & verified |
| **cuML** | Incompatible ABI | `libcusolver.so.11: undefined symbol: cublasSetEnvironmentMode`. CPU fallback (`MiniBatchKMeans`) is operational and verified. |

### 1.3 Data Artifacts Present Locally
- **Processed Tabular Splits (`data/processed/`):** All 12 Parquet files exist (Train: 273,000, Val: 58,500, Test: 58,500, Monitor: 200,540 rows across Track A 48 features, Track B 27 PCA features, and metadata).
- **Graph Files (`data/graphs/`):** `train_graph.pt`, `val_graph.pt`, `test_graph.pt`, `monitor_graph.pt`, `kmeans.joblib`, `anomaly_stats.json`.
- **Pre-existing Metric Outputs (`results/`):** `phase1_metrics.csv`, `phase1_metrics.json`, `gnn_ablations.csv`, `multiseed_benchmarks.csv`.

---

## 2. Files Inspected

1. `FEDBANK_ANTIGRAVITY_STRICT_PROMPT.md` (authoritative task specification)
2. `FEDBANK_graph_and_model_spec.md` & `FEDBANK_preprocessing_spec.md`
3. `FEDBANK_SCHEMA_v1.md` & `fedbank_schema_v1.json`
4. `configs/graph.yaml` & `configs/gnn.yaml`
5. `scripts/preprocess/s1_split.py` & `scripts/preprocess/config.py`
6. `scripts/graph/prepare_node_features.py`
7. `scripts/graph/build_graph.py`
8. `scripts/graph/edges_temporal.py`
9. `scripts/graph/edges_similarity.py`
10. `scripts/graph/edges_cluster.py`
11. `scripts/graph/edges_anomaly.py`
12. `scripts/graph/validate_graph.py`
13. `scripts/model/models.py`
14. `scripts/model/trainer.py`
15. `scripts/model/metrics.py`
16. `scripts/model/run_phase1_pipeline.py`
17. `scripts/model/run_phase1_diagnostics.py`
18. `scripts/model/tune_lightgbm.py`

---

## 3. Confirmed Bugs and Exact Locations

### Bug 1: Edge Configuration Flags Ignored
- **File & Lines:** `scripts/graph/build_graph.py` lines 201–247 (monitor split) and lines 278–323 (standard split).
- **Evidence:** Edge builder functions (`build_similarity_edges`, `build_temporal_edges`, `build_cluster_edges`, `build_anomaly_edges`) are called unconditionally. In both paths, configuration values `s_cfg.get("enabled", True)`, `t_cfg.get("enabled", True)`, `c_cfg.get("enabled", True)`, and `a_cfg.get("enabled", True)` from `configs/graph.yaml` are never checked. Setting an edge family to `enabled: false` does not prevent edge generation.
- **Impact:** Ablations via configuration are completely broken. All edge families are always constructed.

### Bug 2: Edge Overlap Semantics Corrupt Ablations
- **File & Lines:** `scripts/graph/build_graph.py` lines 102–115 & `scripts/model/run_phase1_pipeline.py` lines 431–444.
- **Evidence:** `merge_and_deduplicate_edges` collapses multiple edges between the same node pair into a single edge with `edge_type = amin(edge_types)`. Similarity is type 0, temporal is type 1, cluster is type 2, anomaly is type 3.
  If an edge pair belongs to both similarity (type 0) and temporal (type 1), its merged type is 0.
  In `run_phase1_pipeline.py` line 432, similarity ablation is performed via `non_sim_mask = (train_graph.edge_type != 0)`. This drops all overlapping temporal edges! Conversely, ablating temporal edges (`edge_type != 1`) retains temporal edges that also had similarity.
- **Impact:** Published ablation metrics in `results/gnn_ablations.csv` confound edge types.

### Bug 3: Temporal Edge Degree Doubling and Causality Inversion
- **File & Lines:** `scripts/graph/edges_temporal.py` lines 50–63 and lines 83–85.
- **Evidence:** Lines 50–63 connect each node forward in time to up to `max_per_node` successors ($t_{\text{dst}} \ge t_{\text{src}}$). Then, lines 83–85 concatenate reverse edges: `final_src = np.concatenate([dedup_src, dedup_tgt])`, `final_tgt = np.concatenate([dedup_tgt, dedup_src])`.
- **Impact:**
  1. The node degree can reach $2 \times \text{max\_per\_node}$ (up to 10 directed edges when `max_per_node = 5`).
  2. For causal/online evaluation, reversing edges creates edges from future transactions into past transactions ($t_{\text{src}} > t_{\text{dst}}$), causing future-to-past information leakage during GNN neighborhood aggregation.

### Bug 4: Monitor Window Partitioning `-1` Sentinel Leak
- **File & Lines:** `scripts/preprocess/s1_split.py` lines 64–66 & `scripts/graph/build_graph.py` lines 183–195.
- **Evidence:** The monitor set contains 200,540 rows. `s1_split.py` calculates `row_in_monitor // 3000`, and masks windows $\ge 50$ to `-1` (covering $200,540 - 150,000 = 50,540$ rows).
  `build_graph.py` line 184 computes `window_ids = np.unique(bundle.window_id)`. This array is `[-1, 0, 1, ..., 49]`. It creates 51 subgraphs, where subgraph 0 has 50,540 rows with `window_id = -1`.
  `run_phase1_pipeline.py` line 357 iterates through `enumerate(monitor_subgraphs)` and evaluates `monitor_subgraphs[0]` as window 0, corrupting the drift curve!
- **Impact:** The drift analysis is evaluated on an invalid sentinel window of 50k rows, distorting temporal drift slopes and violating the 50-window contract.

### Bug 5: Focal Loss `alpha` Parameter Ignored
- **File & Lines:** `scripts/model/trainer.py` lines 27–41.
- **Evidence:**
  ```python
  class FocalLoss(nn.Module):
      def __init__(self, alpha: float = 0.25, gamma: float = 2.0, pos_weight: Optional[torch.Tensor] = None):
          super().__init__()
          self.alpha = alpha
          self.gamma = gamma
          self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")

      def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
          bce_loss = self.bce(logits, targets)
          probs = torch.sigmoid(logits)
          p_t = probs * targets + (1 - probs) * (1 - targets)
          focal_weight = (1.0 - p_t) ** self.gamma
          return (focal_weight * bce_loss).mean()
  ```
  `self.alpha` is accepted and stored, but never used in `forward()`.
  Furthermore, `trainer.py` lines 129–133 passes `pos_weight = n_neg / n_pos` into `FocalLoss(alpha=0.25, ...)` simultaneously, compounding class imbalance weights.
- **Impact:** Model trained with `loss: "focal"` does not implement standard $\alpha$-balanced focal loss.

### Bug 6: GAT Over-Smoothing / Missing Residual Connections
- **File & Lines:** `scripts/model/models.py` lines 101–159.
- **Evidence:** Standard `GAT` applies successive attention convolutions (`x = conv(x, edge_index)`) with no skip connections. On tabular features (48 normalized continuous/frequency features), GNN message aggregation without residual shortcuts washes out transaction-specific features.
  In `results/gnn_ablations.csv`, 3-layer GAT without skip achieves only 0.243 AUPRC, while 3-layer GAT with skip achieved 0.338 AUPRC (+0.095 AUPRC).
- **Impact:** Current baseline GAT is underperforming its potential due to feature over-smoothing.

### Bug 7: Metrics Suite Edge-Case Crashes
- **File & Lines:** `scripts/model/metrics.py` lines 48–50, 75.
- **Evidence:** `roc_auc_score(y_true, y_prob)` raises `ValueError` if `y_true` contains only one class (e.g. 0 fraud instances in a small temporal monitor window). In addition, empty arrays or `NaN` inputs raise uncaught exceptions.
- **Impact:** Entire batch evaluation or monitor pipeline halts unexpectedly on single-class windows.

### Bug 8: Missing Diagnostic Tracking in Trainer
- **File & Lines:** `scripts/model/trainer.py` lines 207–219.
- **Evidence:** `history` records omit `learning_rate`, `best_epoch`, early stopping counter, and train AUPRC/ROC-AUC.
- **Impact:** Training history cannot fully diagnose learning rate decay or early stopping dynamics.

---

## 4. Suspected Issues & Hypotheses Requiring Experiments

1. **Hypothesis H1 (LightGBM Validation Early Stopping Tuning):**
   - In `results/phase1_metrics.csv`, LightGBM has Test AUPRC = 0.2527. Retuning using `eval_metric="average_precision"`, tuning `scale_pos_weight` (1.0 vs $\sqrt{w}$ vs $w$) and `learning_rate` on validation data will produce a much stronger baseline (~0.35–0.45 AUPRC).
2. **Hypothesis H2 (Causal Graph Message Passing):**
   - Restricting temporal edges to strictly backward in time ($t_{\text{neighbor}} \le t_{\text{target}}$) prevents future information leakage in validation and test evaluation.
3. **Hypothesis H3 (Entity / Fingerprint Graph Relations):**
   - Transaction graph constructed purely on cosine feature similarity and temporal proximity lacks domain entity structure (e.g. shared card fingerprint / email domain). Feature similarity alone may create homophily on non-fraud clusters while missing coordinated fraud rings.
4. **Hypothesis H4 (Tabular MLP vs GNN Expressiveness):**
   - GNN models without clean graph topology may struggle to outperform tabular MLP (0.377 AUPRC). Graph structure must be proven beneficial via strict ablation vs isolated-node baseline.

---

## 5. Existing Functionality That Must Be Preserved

1. **Tabular Preprocessing Contract (S0–S10):**
   - 48 selected features for Track A (`fedbank_schema_v1.json`).
   - Float32 data type, zero NaNs/infs, strict train-only fitting for scalers, imputers, and encoders.
   - Chronological split boundaries: Train (273,000), Val (58,500), Test (58,500), Monitor (200,540).
2. **Federation-Ready Model Constraints:**
   - LayerNorm only across all architectures (GCN, GraphSAGE, GAT, TabularMLP). No BatchNorm, preserving compatibility with Federated Averaging (FedAvg).
3. **NeighborLoader Minibatch Evaluation:**
   - Seed-node evaluation slicing (`batch_logits[:batch_size]`) to prevent sampled context nodes from leaking into metric calculations.
4. **Validation-Selected Thresholds:**
   - Decision threshold selected on validation data maximizing F1, applied unchanged to test evaluation.

---

## 6. Prioritized Implementation Plan

```
Phase 2: Correctness Fixes
│
├── 1. scripts/graph/build_graph.py
│   ├── Honor `enabled` flags for similarity, temporal, cluster, anomaly in standard & monitor paths.
│   ├── Return empty tensors torch.empty((2, 0), dtype=torch.long) when family is disabled.
│   └── Implement multi-family edge tracking to support clean ablations.
│
├── 2. scripts/graph/edges_temporal.py
│   ├── Enforce true degree cap (per-node degree ≤ max_per_node).
│   └── Add `causal` mode parameter (past-only neighbors) for online/leak-free evaluation.
│
├── 3. scripts/preprocess/s1_split.py & scripts/graph/build_graph.py
│   ├── Exclude or re-bin monitor rows so exactly 50 chronological windows are formed with no -1 sentinel leak.
│   └── Ensure row counts and fraud counts per window are explicit.
│
├── 4. scripts/model/trainer.py & scripts/model/metrics.py
│   ├── Implement proper alpha-balanced Focal Loss: alpha_t * (1 - p_t)^gamma * BCE.
│   ├── Update metrics.py to return NaN with documented status for single-class targets.
│   └── Add learning_rate, best_epoch, and early-stopping counter to trainer records.
│
├── 5. scripts/model/models.py
│   └── Implement `ResidualGAT` with projection skip connections, keeping baseline `GAT` intact.
│
Phase 3: Testing Suite
│   ├── tests/test_graph_switches.py
│   ├── tests/test_temporal_causality.py
│   ├── tests/test_monitor_windows.py
│   ├── tests/test_focal_loss.py
│   ├── tests/test_residual_gat.py
│   └── Stage A, B, C verification runs.
│
Phase 4: Fair Baselines & Evaluation
│   ├── Run Tuned LightGBM baseline on identical splits.
│   ├── Compare MLP, GCN, GraphSAGE, GAT, ResidualGAT, and Edge Ablations.
│   └── Record epoch histories and validation-selected thresholds.
│
Phase 5: Reporting & Deliverables
    ├── Update reports/experiment_protocol.md.
    ├── Generate machine-readable result files (results/canonical_benchmarks.csv).
    └── Produce final audit and verification summary.
```

---

## 7. Required Tests per Fix

| Fix Area | Test Target | Test Description |
| :--- | :--- | :--- |
| **Edge Switches** | `test_edge_flags` | Disable each family independently in `graph.yaml`; verify edge tensor shape is `(2, 0)` for disabled families and counts are accurately reported. |
| **Edge Overlap** | `test_edge_overlap_ablation` | Verify that removing similarity edges does not purge temporal edges between the same node pairs. |
| **Temporal Edges** | `test_temporal_degree_and_causality` | Verify maximum degree $\le \text{max\_per\_node}$ in final graph. In causal mode, verify $t_{\text{src}} \le t_{\text{dst}}$ for all directed edges. |
| **Monitor Windows** | `test_monitor_window_coverage` | Verify all monitor rows belong to valid window IDs $0 \le \text{wid} < 50$. Verify no `-1` reaches graph construction. |
| **Focal Loss** | `test_focal_loss_formula` | Verify numerical equality against explicit reference formula $\alpha_t (1 - p_t)^\gamma \text{BCE}(p, y)$ on synthetic logits. |
| **Residual GAT** | `test_residual_gat_shapes_and_gradients` | Verify forward output shape `(N,)`, backward gradient flow through skip and conv paths, and empty-edge handling. |
| **Metric Suite** | `test_metrics_single_class` | Verify `compute_metrics` returns `roc_auc: np.nan` without raising exceptions when `y_true` has only class 0. |

---
*Report generated and verified against codebase on branch `fix/graph-evaluation-and-ablation`.*
