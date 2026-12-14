# FEDBANK — Strict Antigravity Agent Instructions
## Repository-wide bug fixing, model improvement, and verification plan

You are the coding agent working on the public repository:

- Repository: `https://github.com/ABHINC03/FEDBANK`
- Main branch: `main` is stable and must remain untouched.
- Main work area: `feature/graph-gnn`
- Related preprocessing branch: `feat/rapids-preprocessing`
- Project: FEDBANK, an imbalanced transaction-fraud detection project with chronological splits, graph construction, GNN baselines, and a future federated-learning path.

Your task is to **inspect, fix, test, and document** the issues described below. Do not merely provide suggestions. Make carefully scoped code changes, run the tests that are possible in the current environment, and report what could not be run.

---

# 0. Non-negotiable rules

1. **Inspect before editing.** Read the repository instructions, current branch, git status, README, preprocessing specification, graph specification, schema JSON, training code, graph builders, diagnostics, and all relevant tests before changing files.
2. **Do not work directly on `main`.** Confirm the active branch. Use a dedicated branch such as `fix/graph-evaluation-and-ablation`. Never force-push, reset away user work, or commit directly to `main`.
3. **Preserve unrelated user changes.** Run `git status --short` first. Do not overwrite, revert, delete, or reformat unrelated files. Do not use destructive git commands.
4. **Preserve the current data contract.** Do not silently change the chronological train/validation/test split, 48-feature schema, column order, dtypes, missing-value contract, federated schema version, or model input dimension. If a schema change is truly necessary, propose it separately and document migration implications.
5. **No fabricated results.** Never claim a test, training run, GPU run, or benchmark passed unless it was actually executed. Distinguish `PASS`, `FAIL`, `BLOCKED`, and `NOT RUN`.
6. **No test-set tuning.** Use validation data for model selection, early stopping, hyperparameter selection, and threshold selection. Evaluate the test set only for a finalized configuration. If test results have already influenced iteration, disclose that limitation and preserve a clean future holdout if possible.
7. **No leakage.** Do not use labels, future transactions, future-derived aggregates, test statistics, or test labels to construct training features, select features, fit transforms, fit graph models, select thresholds, or choose checkpoints. Every feature/edge must be available at the prediction time represented by the experiment.
8. **Do not weaken tests to make them pass.** Fix implementation defects or explain why a test is invalid. Add regression tests for every confirmed bug.
9. **Do not fabricate data or results.** If actual parquet files, graph tensors, checkpoints, or GPU dependencies are missing, write tests using small synthetic fixtures and mark full-data experiments as blocked.
10. **Do not commit datasets, credentials, `.env` files, raw transactions, private identifiers, model checkpoints, or large generated graph files.** Check `.gitignore` before generating artifacts.
11. **Keep changes modular and minimal.** Avoid unrelated refactors, wholesale rewrites, or changing multiple experimental variables in one comparison.
12. **Run tests after the final code change**, not only before it. Review the final diff and ensure no secrets or generated data were accidentally staged.
13. If a bug cannot be confirmed from the code, describe it as a hypothesis and add a diagnostic rather than presenting it as a proven defect.
14. Do not silently change dependencies or introduce new heavy dependencies. Explain and test any dependency change.
15. Do not merge branches or open/merge a PR without explicit user authorization.

---

# 1. Initial repository audit

Before editing, record:

- Current branch and commit hash.
- `git status --short`.
- Available branches and relevant recent commits.
- Python version and active interpreter.
- Availability of PyTorch, PyTorch Geometric, scikit-learn, LightGBM, XGBoost, CUDA, and RAPIDS dependencies.
- Whether the real processed data, graph files, configs, checkpoints, and result CSVs exist locally.
- Which tests are already present and which are missing.

Inspect at least these files if present:

- `README.md`
- `FEDBANK_preprocessing_spec.md`
- `FEDBANK_graph_and_model_spec.md`
- `FEDBANK_SCHEMA_v1.md`
- `fedbank_schema_v1.json`
- `scripts/preprocess/s1_split.py`
- `scripts/preprocess/s3_engineer.py`
- `scripts/preprocess/s4_encode.py`
- `scripts/preprocess/s9_reduce.py`
- `scripts/graph/prepare_node_features.py`
- `scripts/graph/build_graph.py`
- `scripts/graph/edges_similarity.py`
- `scripts/graph/edges_temporal.py`
- `scripts/graph/edges_cluster.py`
- `scripts/graph/edges_anomaly.py`
- `scripts/graph/validate_graph.py`
- `scripts/model/models.py`
- `scripts/model/trainer.py`
- `scripts/model/metrics.py`
- `scripts/model/run_phase1_pipeline.py`
- `scripts/model/run_phase1_diagnostics.py`
- `configs/graph.yaml`
- `configs/gnn.yaml`
- relevant reports and result CSVs
- any existing test suite and project agent instructions

Do not assume the repository layout has not changed. Confirm actual paths before relying on this list.

Create or update `reports/agent_audit.md` with:
- files inspected,
- confirmed bugs,
- hypotheses requiring experiments,
- tests run,
- blocked tests and why,
- changes made,
- remaining risks.

---

# 2. Fix graph configuration switches

## Suspected issue
`configs/graph.yaml` declares `enabled` flags for similarity, temporal, cluster, and anomaly edge families. The graph builder may call all edge builders regardless of these flags.

## Required work
1. Inspect both standard split and monitor-window graph construction paths.
2. Make each edge family honor its `enabled` setting consistently in both paths.
3. Define safe behavior when a family is absent/disabled: empty edge tensors with the correct shape and dtype, not `None` values that break concatenation.
4. Keep edge-type IDs documented and stable.
5. Ensure metadata reports zero edges for disabled edge families.
6. Avoid changing the meaning of existing configuration keys without documenting it.

## Required tests
- All edge families enabled produces the expected family calls.
- Each family can be disabled independently.
- All edge families disabled produces a valid graph with `edge_index.shape == (2, 0)`.
- Monitor and normal split paths honor the same flags.
- Metadata accurately reports edge counts when families are disabled.
- Test with a small synthetic feature/metadata DataFrame; do not require the full dataset.

---

# 3. Fix edge overlap semantics and ablation correctness

## Suspected issue
`merge_and_deduplicate_edges` appears to assign a duplicate pair the minimum edge-type ID. If an edge exists as both temporal and similarity, the merged representation may preserve only one type. Filtering by one type later can therefore undercount that family.

## Required work
1. Inspect how edge types are represented and used by models, validation, reports, and ablations.
2. Preserve the existing simple `edge_type` interface if it is needed for compatibility, but do not use the single minimum type as the sole source of truth for edge-family ablation.
3. Implement a defensible representation that can preserve overlapping membership, such as:
   - canonical undirected edge pairs plus a multi-hot edge-family membership matrix, or
   - separate canonical edge lists per family for ablation-time graph assembly.
4. Document duplicate/self-loop handling and whether all stored edges are directed or undirected.
5. Keep symmetric directionality for undirected graph relations.
6. Ensure graph model inputs remain compatible or introduce a clearly documented adapter.
7. Do not make unsupported claims that the old ablation metrics are invalid in every respect; explain exactly which comparisons are affected.

## Required tests
- A pair shared by two edge families retains both memberships.
- Duplicate edges are deduplicated deterministically.
- No self-loops are stored if the graph specification says they should be removed.
- Every undirected pair has a reverse directed edge in the final graph.
- Edge-family ablation includes all pairs belonging to that family, including overlaps.
- Edge counts are reproducible under a fixed seed.
- Existing graph integrity tests still pass.

---

# 4. Fix temporal edge degree caps and causal validity

## Suspected issue
The temporal edge builder may cap forward neighbors after sorting but fail to enforce the intended true per-node degree cap once reverse edges are added.

## Required work
1. Read `edges_temporal.py` and its callers in full.
2. Establish and document whether `max_per_node` means:
   - maximum forward candidates,
   - maximum undirected neighbors,
   - or maximum final directed degree.
3. Implement the documented behavior consistently. Prefer a deterministic symmetric undirected edge selection when the graph is intended to be undirected.
4. Do not silently claim a strict degree cap if adding reverse edges can exceed it.
5. Check that edges satisfy the configured time window.
6. For online/causal evaluation, prevent edges from a target transaction to transactions that occur later than the target's prediction time. If offline transductive evaluation is intentionally used, label it explicitly and do not describe it as online-causal.
7. Ensure sorted timestamps, duplicate timestamps, empty arrays, single-node graphs, and boundary differences are handled.

## Required tests
- Every temporal edge lies within the configured time window.
- Empty, one-node, duplicate-time, and unsorted input cases are handled.
- Symmetry is correct when undirected edges are intended.
- The configured degree-cap definition is satisfied by the final graph.
- A causal mode has no future-neighbor edges.
- Boundary cases at exactly `window_s` are tested and documented.

---

# 5. Correct monitor-window partitioning and drift evaluation

## Suspected issue
The split logic may assign `window_id = -1` to monitoring rows beyond the first 50 blocks, while the graph builder iterates over all unique window IDs. This can create an extra sentinel group and invalidate assumptions that there are exactly 50 chronological windows.

## Required work
1. Inspect the monitor split generation and graph builder together.
2. Use all intended monitoring rows exactly once.
3. Choose a documented policy:
   - exactly 50 approximately equal chronological windows, or
   - fixed-size chronological windows with a final partial window.
4. Do not use a sentinel ID as if it were a valid chronological window.
5. Preserve timestamp order and row alignment between features, labels, metadata, and window IDs.
6. Make the expected number of windows configurable only if it is useful and compatible with existing contracts.
7. Update drift reports so the actual window count and each window's row count are explicit.
8. Do not compare window AUPRCs without also reporting window sample count and fraud prevalence. If a window has one class only, handle its metric explicitly and document the result rather than crashing or fabricating a value.

## Required tests
- Every monitoring row is assigned to exactly one valid window.
- No unintended `-1` window ID reaches graph construction.
- Windows are chronological and non-overlapping.
- Concatenating windows reproduces the original monitor rows in order.
- Window count follows the documented policy.
- Final partial windows are tested if that policy is chosen.
- Metric code handles single-class windows safely.
- Drift slope is computed only from valid, ordered windows, and reports the actual sample counts.

---

# 6. Improve GNN architecture without assuming it must win

## Known evidence to investigate
Committed experiments indicate that residual/self-feature skip connections improved a GAT ablation substantially, while no-edge and current similarity/temporal edge variants were close. The tuned LightGBM baseline is stronger than the current GNN results in committed reports.

Treat these as existing repository observations, not as proof that a new implementation will perform better.

## Required work
1. Inspect `models.py` and implement a residual GAT variant with a direct path from each layer's input representation to its output. Use a learned projection when feature dimensions differ.
2. Preserve correct tensor dimensions for multi-head attention and the final binary logit output.
3. Keep dropout and normalization behavior explicit and configurable.
4. Keep the current architecture available for controlled comparison rather than overwriting it with no fallback.
5. Verify whether `GATConv` self-loop behavior is configured intentionally. Do not confuse removing self-loops from the input edge list with necessarily removing a node's own message: PyG layers may add self-loops by default.
6. Compare at least:
   - MLP/tabular baseline,
   - current GAT,
   - residual GAT,
   - GraphSAGE,
   - GCN if currently supported,
   - no-edge graph baseline.
7. Use identical feature columns, data splits, seeds, and comparable training budgets wherever possible.
8. Start with a small sweep: one, two, and three layers; dropout values such as 0.2, 0.3, and 0.5; and a small number of hidden widths. Do not launch a huge blind search.
9. Use validation AUPRC for checkpoint selection. Do not select a model because it has the best test score.
10. Do not promise a specific AUPRC target before running experiments.

## Required tests
- Forward pass shapes are correct for empty and nonempty edge lists.
- Output is one logit per target node.
- Backpropagation produces finite gradients.
- Model runs on CPU; run CUDA tests only if CUDA is actually available.
- Residual projection works when input and hidden dimensions differ.
- Fixed-seed runs are reproducible to the degree supported by the current stack.
- Neighbor sampling returns predictions for the correct seed/target nodes.
- Checkpoint save/load preserves predictions within a reasonable numerical tolerance.

---

# 7. Training, evaluation, and overfitting diagnostics

## Required work
1. Inspect the full trainer and evaluation path. Verify which sampled nodes contribute to the loss and which nodes contribute to metrics.
2. Confirm that `NeighborLoader` evaluation computes metrics only on the intended seed/target nodes, not sampled context nodes. Verify the relevant PyG API behavior rather than guessing.
3. Check that the train, validation, and test graphs use the intended feature/label alignment and split boundaries.
4. Log every epoch:
   - training loss,
   - validation loss,
   - train AUPRC,
   - validation AUPRC,
   - train ROC-AUC where defined,
   - validation ROC-AUC where defined,
   - learning rate,
   - epoch duration,
   - best checkpoint epoch,
   - early-stopping counter.
5. Compute training metrics in evaluation mode without gradient updates. Make the metric subset explicit and comparable across epochs.
6. Select the best checkpoint using validation AUPRC unless the project specification explicitly requires another primary metric.
7. Make early stopping restore the best validation checkpoint.
8. Inspect class imbalance handling. Confirm whether class weighting is used, and avoid accidental double weighting with resampling or focal loss.
9. Ensure validation/test metrics do not silently select their own optimal thresholds for final reported F1. The operating threshold must be chosen on validation and then applied unchanged to test.
10. Correct the focal-loss implementation if it accepts `alpha` but does not use it. Either implement the documented alpha-balanced focal loss correctly or rename/document the implemented variant. Add numeric unit tests.
11. Review `metrics.py` for:
    - empty arrays,
    - single-class targets,
    - finite probability checks,
    - threshold array alignment,
    - recall-at-1%-FPR calculation,
    - precision at top 1% and top 5%.
12. Do not let undefined ROC-AUC or AUPRC crash an entire temporal monitoring report. Represent undefined metrics explicitly as `NaN` or a documented status; never replace them with fabricated values.
13. Save epoch histories in machine-readable format (CSV or JSON) with model configuration, split identity, seed, and code commit hash.

## Required tests
- Train/validation/test metrics are calculated only on the intended rows.
- Validation-selected threshold is reused unchanged for test evaluation.
- The metric implementation handles edge cases and has unit tests.
- Early stopping returns the best checkpoint, not merely the last epoch.
- A synthetic overfitting fixture or unit-level history test demonstrates that diagnostics can detect validation deterioration.
- Focal-loss numeric output matches its documented formula.
- No NaN/inf loss or predictions on the smoke test.

---

# 8. Preprocessing and leakage audit

Do not rewrite preprocessing wholesale. Verify the existing behavior against the specification.

## Required checks
1. Chronological split cutoffs are preserved.
2. All learned preprocessing statistics are fitted on train rows only, then applied to validation, test, and monitoring rows.
3. Feature selection does not use test labels.
4. PCA components, scalers, imputers, KNN reference data, category mappings, and frequency tables do not fit on validation/test rows.
5. Causal card aggregates use only information available before the transaction being predicted. Specifically inspect cumulative count/sum and previous-timestamp handling in `s3_engineer.py`.
6. Investigate whether frequency encoding stores raw training counts or normalized frequencies where the specification expects normalized values. Make the implementation and specification agree; add a test. Do not silently change the federated schema or feature order.
7. Inspect whether category codes impose an artificial numerical distance in cosine similarity. If ordinal categorical codes are present in graph features, assess whether this is appropriate. Do not use numeric similarity between arbitrary category IDs as if it were meaningful without justification.
8. Confirm `prepare_node_features.py` aligns feature rows, labels, metadata, timestamps, and IDs exactly.
9. Verify feature schema version, exact 48-feature order, float32 requirements, no NaN/inf, and required clipping/encoding rules.
10. Do not add raw card IDs, email domains, or other high-cardinality identifiers directly as numerical model features just to build entity edges. If entity edges are explored, keep an aligned, separate identifier table and exclude identifiers from model input unless explicitly justified.
11. Audit all graph edge families for label leakage and future-information leakage. The anomaly edge selector must be fitted on train data only. If it uses training labels to choose features, document that supervised graph-construction choice and ensure validation/test labels are never used.
12. Do not claim the whole pipeline is leakage-free until the relevant code paths and tests have been reviewed.

## Required tests
- Schema exact-match test.
- Row alignment and stable ordering tests.
- Transform fit-on-train-only tests using synthetic data with deliberately different split distributions.
- Causal aggregate test where future rows cannot change earlier row features.
- Feature selection test proving test labels are not passed into fitting.
- No-NaN/inf and dtype/range tests.
- Frequency encoding test for the documented definition.
- Graph construction test showing labels are not used to connect validation/test nodes in a label-dependent way.

---

# 9. Fair baseline and benchmark protocol

## Required work
1. Inspect the old and newer result CSVs/reports. Do not combine numbers from incompatible configurations as if they were one experiment.
2. Establish one canonical experiment configuration for:
   - LightGBM,
   - MLP,
   - GCN,
   - GraphSAGE,
   - GAT,
   - residual GAT.
3. Make preprocessing, chronological splits, evaluation rows, seeds, and primary metric comparable.
4. For LightGBM, explicitly configure the validation metric used for early stopping to be AUPRC/average precision when supported by the installed version.
5. Compare class weighting versus unweighted LightGBM on validation data, not on test data. Avoid assuming class weighting always improves AUPRC.
6. Record the exact library versions and all hyperparameters.
7. Run at least three seeds (for example 42, 43, 44) for final shortlisted models when runtime permits.
8. Report mean and standard deviation across seeds. Keep individual seed results.
9. Report baseline prevalence alongside AUPRC, plus ROC-AUC, validation-selected-threshold F1, recall at 1% FPR, precision at top 1% and top 5% where defined.
10. Use the same evaluation protocol for all models, but do not force an architecture to use an inappropriate loss or sampling strategy just to make the code identical.
11. Keep old benchmark outputs for provenance. Write new results to a new run directory or clearly versioned result files rather than silently overwriting history.
12. Never claim a GNN beats the tabular baseline unless the new reproducible run supports that claim.

## Required tests
- Benchmark config serialization.
- Metric names and units consistent across models.
- Threshold is selected on validation only.
- Every result row includes model, seed, config/run ID, split, code revision, and training duration.
- CSV outputs can be read back and contain finite/explicitly undefined values.
- Results are not mixed across different feature schemas or split definitions.

---

# 10. Entity-edge experiments (only after fixes above)

Do not jump directly to complex graph redesign. First make current graph construction and evaluation trustworthy.

If the core tests pass, implement entity-edge experiments as a separate, optional experiment:

1. Inspect which original identifiers remain available in the processed metadata. Do not assume they exist.
2. Keep identifier metadata aligned to feature rows and do not expose raw identifiers as numerical features.
3. Test one relation type at a time, for example shared card fingerprint, then a justified address relation if available.
4. Use train-fitted or deterministic mappings as appropriate; do not fit using fraud labels from validation/test.
5. Add degree caps or hub controls to prevent very common identifiers creating near-global connectivity.
6. Check train/validation/test graph construction semantics. Do not accidentally connect split-local node indices across separate graphs as though they were global node IDs.
7. Evaluate edge homophily and class prevalence carefully, but do not assume high fraud homophily means a useful or deployment-valid edge.
8. Compare against no-edge and existing-edge baselines using validation AUPRC.
9. Record the edge family, degree distribution, edge counts, run ID, and results.
10. Keep the new relation disabled by default until the experiment demonstrates a repeatable benefit.

---

# 11. Required testing plan and execution order

Execute in this order. Do not start full-data GPU training until cheap checks pass.

## Stage A — Static and import checks
- Syntax-compile all changed Python modules.
- Import changed modules in the project environment.
- Run formatter/linter/type checker only if already configured in the repository.
- Confirm configuration parsing and schema loading.
- Check `git diff --check`.

## Stage B — Unit tests
Add and run focused tests for:
- edge enable/disable flags,
- empty edge families,
- overlapping edge memberships,
- edge symmetry and self-loop policy,
- temporal window and degree cap,
- monitor-window coverage and ordering,
- metric edge cases,
- threshold selection,
- focal loss,
- schema/row alignment,
- causal feature calculations,
- model forward pass and backward pass,
- best-checkpoint restoration.

## Stage C — CPU smoke test
Use a small deterministic synthetic dataset with both classes:
- build a graph for each split,
- run graph validation,
- train each available model for 1–3 epochs,
- evaluate validation and test code paths,
- verify output shapes and finite losses/metrics,
- verify artifacts are written only to ignored or designated output directories.

This test must not require the real fraud dataset or a GPU.

## Stage D — Small real-data run
If processed data is available, use a small chronological sample. Do not take the first N rows and then claim it represents all distributions without stating the limitation. Verify graph building, training, checkpointing, and metrics end-to-end.

## Stage E — Full graph validation
Only if the full processed dataset and sufficient memory are available:
- build all intended splits,
- validate node/edge counts, symmetry, self-loops, degree percentiles, temporal constraints, and label/feature alignment,
- validate monitor windows,
- inspect class prevalence and homophily by edge family,
- check for split or future leakage.

## Stage F — Controlled model experiments
- Run the canonical baselines.
- Run current GAT versus residual GAT versus GraphSAGE and no-edge baseline.
- Tune only using validation data.
- Run at least three seeds for shortlisted models if resources allow.
- Save full histories and configurations.
- Do not use test scores to choose between experiments.

## Stage G — Final regression and diff review
- Run all existing and newly added tests.
- Run the CPU smoke test again after all changes.
- Run `git diff --check`.
- Review `git status --short` and the full diff.
- Confirm no real data, credentials, checkpoints, or large generated files are tracked.
- Confirm no changes were made to `main`.
- Produce a final audit report with actual command outputs and statuses.

---

# 12. Environment and resource constraints

The project has previously used WSL2/Ubuntu, Python 3.11, a Conda environment named `fedbank`, RAPIDS/cuDF/cuML/CuPy, and an NVIDIA RTX 4050-class GPU. These details are historical hints, not permission to assume the current environment matches them.

1. Detect the active environment rather than hardcoding a path.
2. Do not install or upgrade packages automatically without approval.
3. Do not force a CUDA-only path when CUDA is unavailable; run CPU unit tests and mark GPU tests blocked.
4. Be careful with GPU memory. Start with small samples, free unused tensors, and avoid loading multiple full graphs/models concurrently.
5. Do not use a generic CPU fallback that silently changes preprocessing semantics or produces incomparable results.
6. If RAPIDS is unavailable, clearly separate CPU-compatible tests from blocked RAPIDS pipeline tests.
7. Record the Python, PyTorch, PyG, CUDA, scikit-learn, LightGBM, XGBoost, and RAPIDS versions actually used.
8. Do not attempt a multi-hour full training run until the user can review the plan and estimated resource requirements if the runtime is uncertain.

---

# 13. Deliverables

Complete as much as can be verified in the current environment. Produce:

1. **Code fixes** for confirmed bugs, with small and reviewable diffs.
2. **Regression tests** for every confirmed issue.
3. `reports/agent_audit.md` — static audit, fixes, test evidence, limitations, and remaining risks.
4. `reports/experiment_protocol.md` — canonical split, seed, metric, threshold, and model-comparison protocol.
5. A machine-readable experiment output (CSV/JSON) for runs that were actually executed.
6. Epoch-wise history for each model run.
7. A clear list of commands used and their real exit statuses.
8. A final summary grouped into:
   - Confirmed bugs fixed
   - Tests passed
   - Tests failed
   - Tests blocked/not run and why
   - Model results actually measured
   - Remaining hypotheses
   - Files changed
   - Recommended next experiment

Never fill a results table with expected or invented numbers. Use `NOT RUN` or `BLOCKED` when appropriate.

---

# 14. Definition of done

The task is done only when all applicable items below are true:

- [ ] No work was done on `main`.
- [ ] Existing user changes are preserved.
- [ ] All edge-family `enabled` flags work in standard and monitor graph construction.
- [ ] Edge overlap semantics are documented and ablations are correct.
- [ ] Temporal edge window, causality policy, symmetry, and degree cap are tested.
- [ ] All monitor rows are assigned to valid, ordered windows under a documented policy.
- [ ] Metrics handle edge cases without fabricated values.
- [ ] Validation-selected threshold is used for test F1.
- [ ] Best checkpoint is restored and epoch histories support overfitting analysis.
- [ ] Residual GAT and current baselines have shape/gradient smoke tests.
- [ ] Preprocessing/schema/row-alignment/causal-feature checks pass.
- [ ] A fair experiment protocol prevents test-set tuning.
- [ ] Unit tests and CPU smoke tests pass, or failures/blockers are clearly documented.
- [ ] Full-data results are claimed only if full-data runs actually occurred.
- [ ] Final diff is reviewed and no data/secrets/checkpoints were added.
- [ ] `reports/agent_audit.md` and `reports/experiment_protocol.md` are updated.

If any item cannot be completed because the dataset, environment, dependency, or GPU is unavailable, do not fake completion. Finish the code-level work that can be tested, record the blocker, and provide the exact command needed to continue.

---

# 15. Start here

Begin by reporting:
1. active branch and commit,
2. dirty working-tree status,
3. existing tests and test command,
4. environment/dependency availability,
5. files you intend to change,
6. a short ordered implementation plan.

Then implement the smallest confirmed fixes first. Do not stop after writing a plan: continue through code changes and tests until a real blocker or a request for approval prevents further work.
