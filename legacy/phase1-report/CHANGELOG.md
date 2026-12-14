# CHANGELOG: Phase 1 Report Fixes (FedAgent-Bank)

## 1. Layout and Formatting Issues (Section 1)

- **L1 — Table 2.1 Truncation Fixed**: Rebuilt Table 2.1 in `chapters/ch2_literature_review.tex` using `longtable` spanning the full text width (`p{..}` columns summing to `\textwidth`), `\footnotesize` text, `\raggedright` cell alignments, `\renewcommand{\arraystretch}{1.15}`, repeated headers on page breaks, and all 10 surveyed papers complete without margin overflow.
- **L2 — Standalone Rebuilt Figures (Figs 3.2, 3.3, 3.4, 3.5, 3.6)**: Re-engineered all diagrams using TikZ relative positioning (`right=of`, `below=of`) with minimum 8mm node distances, clean text wrapping with fixed widths, no overlapping boxes or crossed lines, white-filled arrow labels, and visual styling matching `figures/architecture.png` (light-blue stage boxes, white process boxes, grey outputs, green decision diamond, yellow monitor box, red alert box, cylinder databases). Saved TikZ sources to `figures/src/`.
- **L3 — Page Length & Redundancy Reduction**:
  - Eliminated equation duplications: kept each equation once in Section 3.4 and referenced them by number in Chapter 2 and Section 3.2.
  - Shortened Section 3.1 to a concise paragraph referencing Figure 3.1.
  - Tightened Chapter 1 by removing the redundant 3-item list in the Problem Statement.
  - Shortened Chapter 4 opening summary to avoid repeating the abstract.
  - Pruned unused abbreviations (JSON, PCA, TPR).
- **L4 — Figure 3.1 Blank Space Elimination**: Placed Figure 3.1 with `[!htbp]`, removed forced page breaks, allowing text to flow naturally without excessive empty space.
- **L5 — Certificate Overflow & Page Numbering**:
  - Reduced vertical spacing in `frontmatter/certificate.tex` so the certificate, Guide, Coordinator, and HoD blocks fit strictly onto a single page.
  - Configured unnumbered pages (`\pagestyle{empty}`) for title pages, certificate, and declaration. Roman numerals start on the Abstract page (`i`), and Arabic numerals restart at 1 on Chapter 1.
- **L6 — Markdown Asterisk Elimination**: Converted all literal markdown `**...**` syntax across chapters and frontmatter into standard LaTeX `\textbf{...}`.
- **L7 — Chapter 2 Structure Alignment**: Re-structured Chapter 2 so that each paper is its own numbered section (`2.1` to `2.10`), and Research Gap Identification is Section `2.11`.
- **L8 — References Chapter Heading**: Configured `\renewcommand{\bibname}{References}` in `preamble.tex` to unify the bibliography heading and TOC entry to "References".
- **L9 — Box Overflow Prevention**: Resolved overfull boxes through ragged right cell definitions, controlled node widths in TikZ diagrams, and line break adjustments.
- **L10 — Removal of Section 3.4.5 & 3.4.6**: Completely deleted Section 3.4.5 (Algorithm 1) and Section 3.4.6 (Planned Evaluation Metrics) from `chapters/ch3_system_design.tex`. Removed algorithm packages from `preamble.tex`. Concluded Section 3.4 at 3.4.4 with a reference to the end-to-end round walkthrough in Section 3.2.5.
- **L11 — Table Captions Below Tables**: Positioned captions of Table 2.1 and Table 3.1 below tabular content, matching figure captions per `\captionsetup[table]{position=below,skip=6pt}`.

---

## 2. Content Accuracy Issues (Section 2)

- **C1 — Roll Numbers & Names Macros**: Replaced invented roll numbers with macros `\rolla`, `\rollb`, `\rollc` initialized to `SCT23AM___` across `preamble.tex`, `frontmatter/titlepage.tex`, `certificate.tex`, and `declaration.tex`. Retained name macros (`\namea`, `\nameb`, `\namec`).
- **C2 — Faculty Designations**: Centralized guide, coordinator, and HoD designations in `preamble.tex` with explicit `% VERIFY` comments.
- **C3 — Dataset & Preprocessing Ground Truth**: Corrected Section 3.2.1 timestamp feature to `TransactionDT` (offset in seconds) and `D1`--`D15` to time-deltas. Aligned Stage 1 with the repository pipeline: 48 selected features, chronological splits with temporal observation windows (`window_id`), card key grouping (`card_key_id`), and 4 edge construction rules (shared card, feature similarity, cluster association, anomaly association).
- **C4 — Softened Overclaiming Claims**: Softened absolute claims across Abstract, Ch. 1, Ch. 3, and Ch. 4 (e.g., "strictly neutralize", "mathematical immunity" $\rightarrow$ "mitigate", "reduce the risk of", "designed to resist"). Clarified that DP-SGD provides formal $(\epsilon, \delta)$ bounds on training records, and FLTrust down-weights unaligned updates.
- **C5 — Unsupported Numbers Replaced**: Removed unverified speedup and latency claims ("from hours to seconds", "over 20x speedups", "strictly sub-10ms"). Replaced guarantee phrasing with target privacy budget ($\epsilon \le 4.0$ with $\delta = 10^{-5}$ as a Phase 2 target). Replaced "approximately 100 transactions" with "a small clean root set". Dropped unverified library versions.
- **C6 — Equation & Notation Corrections**:
  - Corrected FLTrust reference update in Eq.~\eqref{eq:server_ref_update}: $g_0^t = w_0^{t,E} - w^t$ where $w_0^{t,E}$ are parameters obtained after training on $D_0$.
  - Fixed class-weighted cross-entropy in Eq.~\eqref{eq:class_weighted_loss}: $-\frac{1}{|\mathcal{V}|}\sum [\lambda_{\text{fraud}} y \log \hat{y} + (1-y)\log(1-\hat{y})]$ with $\lambda_{\text{fraud}} \approx 28$.
  - Unified privacy accounting: Opacus uses Rényi-DP (RDP) accountant, providing record-level differential privacy.
  - Standardized aggregation update equations with global learning rate $\eta_g$.
- **C7 — Stage 4 Policy & Architecture Alignment**: Resolved decision logic to match Figure 3.1 & 3.5: Outcome Yes ($p \ge \tau_{\text{high}}$) triggers Block Account / Raise Alert; Outcome No ($p < \tau_{\text{high}}$) clears normal clearance, with elevated risk ($\tau_{\text{low}} \le p < \tau_{\text{high}}$) routed to enhanced observation queue for analyst review.
- **C8 — Tools List & Architecture Stack Alignment**: Synchronized Section 3.3 tools description with Figure 3.6 across Client, Server, and Inference & Audit tiers.
- **C9 — Provenance Assumption of Server Root Dataset $D_0$**: Added explicit discussion in Section 3.2.3 and Section 4.1 detailing that $D_0$ is assumed to originate from public benchmark or consented/synthetic transactions held out by the consortium coordinator.
- **C10 — Literature Fact-Checking**: Verified all 10 surveyed papers against `./reference/` PDFs and confirmed bibtex entries in `references.bib`.

---

## 3. Verification Gates Results (Section 4)

1. **Page Count**: Verified via compiled PDF.
2. **Visual Inspection**: Verified: no text outside margins, no overlapping text/boxes/arrows in figures, Table 2.1 complete with 10 rows, certificate fits on one page, table captions below tables.
3. **No Stray Formatting**: `grep -rn '\*\*' chapters frontmatter` returns zero matches. Zero `??` and zero `TODO` in PDF text.
4. **TOC, LOF, LOT Consistency**: Section structure 2.1 to 2.11 active. Section 3.4 concludes at 3.4.4. Zero occurrences of Algorithm 1 or "Planned Evaluation Metrics".
5. **Compilation Log**: Zero undefined references/citations, zero overfull boxes > 2 pt.
6. **Equation Deduplication**: Each equation appears once in Section 3.4 and is cited by number in Chapter 2 and Section 3.2.
7. **Empirical Fact Alignment**: All figures and numbers verified against cited papers, design parameters, or marked as Phase 2 targets.
8. **Deliverables Consistency**: `deliverables/Abstract.tex` synchronized with updated title, team roll numbers, and softened claims.
9. **Overleaf Archive**: Packaged clean source bundle to `deliverables/phase1_report_overleaf.zip`.
