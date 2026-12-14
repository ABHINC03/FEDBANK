# TASK: Fix the generated Phase 1 report (FedAgent-Bank) — layout, diagrams, length, and content accuracy

You previously generated the LaTeX report in this project (`main.tex`, `chapters/`, `frontmatter/`, `figures/`). I reviewed the compiled PDF and found the problems listed below. Fix ALL of them. Do not rewrite things that are already correct, and do not change the template (font family, font size, margins, line spacing, heading style) — the template must keep matching `./reference/AdvoLens_Phase1_Report.pdf`.

## 0. How to work

1. First compile the current project and rasterize EVERY page of the PDF (`pdftoppm -r 100 -png main.pdf pages/cur`). Look at every page image yourself. Do not rely on log files alone: overlaps and overflow often produce no LaTeX warning.
2. Write `CHANGELOG.md` listing each issue ID below, what you changed, and the file(s) touched.
3. Work through the issues in priority order (Section 1 first). Recompile after each group of fixes.
4. At the end run the verification gates in Section 4 and report the results in `CHANGELOG.md`.

## 1. Layout and format problems (highest priority)

**L1 — Table 2.1 runs off the page and is truncated.**
Only rows 1–8 appear, row 8 is cut off mid-text, and rows 9–10 (CARE-GNN, STAGN) are missing. Rebuild it as a `longtable` (or `tabularx` on one page) whose column widths sum to exactly `\textwidth` using `p{..}` columns (e.g. No. 0.05, Author/Year 0.17, Focus/Title 0.22, Method/Model 0.23, Key Points 0.33 of `\textwidth`), `\small` or `\footnotesize` text, `\raggedright` cells, `\renewcommand{\arraystretch}{1.15}`, repeated header row on page breaks, and ALL 10 rows complete. Keep the caption position the same as the reference (below the table). Check the rendered page: nothing may touch or cross the margins.

**L2 — Diagrams (Figures 3.2, 3.3, 3.4, 3.5, 3.6) have overlapping text, boxes and arrows.**
Rebuild every one of them:
- Put each figure in its own `standalone` TikZ file (`figures/src/fig3_2.tex` …), compile to PDF (`figures/pdf/fig3_2.pdf` …), and include it with `\includegraphics[width=\textwidth]{...}` (or `max width=\textwidth`). Inspect each standalone render at 200 dpi before including it.
- Use the `positioning`, `fit`, `calc`, `arrows.meta` libraries. Place nodes RELATIVE to each other (`right=of`, `below=of`) with explicit `node distance` (≥ 8 mm) — no hand-typed absolute coordinates.
- Every node: `align=center, text width=<fixed>, minimum height=<fixed>, inner sep=3pt, font=\small`. Long labels must wrap inside the node, never spill outside it.
- Arrow labels: `midway, above` or `below`, with `fill=white, inner sep=1pt`, short text only; never placed on top of a node. Move any label that would collide.
- Stage containers: draw with `fit` + `inner sep ≥ 6mm` and a title placed ABOVE the first node (not on top of it). Containers must not intersect each other.
- If a figure is too wide, stack it vertically or split into two rows instead of shrinking text below ~7 pt after scaling.
- Visual style: match my architecture image (`figures/architecture.png`): light-blue rounded stage boxes, white process boxes, grey output boxes, green decision diamond, yellow "Monitor" box, red "Block/Alert" box, cylinders for data stores.
- Figure 3.6 (tools stack): use a clean 3-row layout (Client tier / Server tier / Inference & audit tier), at most 4–5 boxes per row, with the same box widths. It must show only tools that are actually described in Section 3.3 (see C8).
- Acceptance test: in every rendered figure, no text overlaps other text, no text is crossed by a line, no box overlaps another box, every arrow starts and ends on a node border.

**L3 — Total length is about 56 PDF pages (≈12 front-matter pages + 44 body pages). The requirement is 40–42 pages TOTAL, counting everything from the title page to the last reference page.**
Cut about 14 pages WITHOUT changing font size, margins or spacing, and without adding blank pages. Target budget (PDF pages):
| Part | Pages |
|---|---|
| Title ×2 (as in reference), Certificate, Declaration | 4 |
| Abstract, Acknowledgement | 2 |
| Contents, List of Figures, List of Tables, Abbreviations | 4–5 |
| Ch 1 Introduction | 4–5 |
| Ch 2 Literature Review (incl. table + gap analysis) | 8–9 |
| Ch 3 System Design (after removing 3.4.5 and 3.4.6, see L10) | 12–14 |
| Ch 4 Conclusion | 2 |
| References | 1 |
How to cut (content stays accurate, only redundancy goes):
- **Equations appear up to three times** (GAT: 2.2–2.3, 3.1, 3.11–3.14; FedProx: 2.4, 3.2, 3.15; DP-SGD: 2.8–2.9, 3.3, 3.17–3.19; FLTrust: 2.5–2.7, 3.5–3.8, 3.21–3.23). Keep each equation ONCE, in Section 3.4. In Chapter 2 describe the method in words and point to the Section 3.4 equation; in Section 3.2 describe each stage in words and refer to the equation number.
- Section 3.1 "High-Level Data and Information Flow" repeats Section 3.2 stage by stage: shorten it to one short paragraph that refers to Figure 3.1.
- Chapter 1 repeats the problem three times (intro, problem statement, objectives): tighten the introduction and keep the three federated-learning weaknesses once.
- Chapter 4 first half repeats the abstract: reduce it to one paragraph; keep Limitations and the Phase 2 plan.
- Each literature-review entry: aim for ~0.5–0.7 page (Overview, Methodology, Advantages, Limitations, Relevance — keep the five labels).
- Abbreviations: remove entries that are never used in the text (check each one; e.g. JSON, PCA, TPR if unused) and make sure each remaining one is spelled out at first use.
Final page count must be 40, 41 or 42. Check with `pdfinfo main.pdf | grep Pages`.

**L4 — Page 22 (Figure 3.1) is more than half empty and Section 3.2 is pushed to the next page.**
Remove whatever forces the break (stray `\clearpage`/`\newpage`, `[H]` with no room, or an oversized `\vspace`). Use `[!htbp]` placement and let text continue after the figure. Keep Figure 3.1 at full text width so its labels stay readable. Check that no page has more than ~25% blank space except chapter-opening pages and the last page of a chapter.

**L5 — Certificate overflows onto a second page and front-matter page numbers are wrong.**
- The certificate must fit on ONE page (reduce the vertical gaps, not the font). The HoD block ("Dr. Soniya B, Professor and Head, Dept. of CSE, Sree Chitra Thirunal College Of Engineering, Trivandrum") must not be split across pages.
- A stray arabic page number "2" is printed on a front-matter page. Match the reference: no page numbers on title pages, certificate and declaration; roman numerals start on the Abstract page (i); arabic numbers restart at 1 on Chapter 1.

**L6 — Literal Markdown asterisks are printed in the PDF.**
Text such as `**FedProx**`, `**FLTrust**`, `**Moments Accountant**`, `**Deep Leakage from Gradients (DLG)**`, `**CARE-GNN**`, `**STAGN**`, `**feature camouflage**`, `**temporal aggregation**`, `**Observe → Decide → Act → Log**` appears with the asterisks. Run `grep -rn '\*\*' chapters frontmatter` and replace every occurrence with `\textbf{...}` (or `\emph{...}`); remove stray backticks too. Also grep for `_` and `#` characters that were not escaped.

**L7 — Chapter 2 structure differs from the reference.**
In the reference every paper is its own numbered section (2.1, 2.2, …) and the research-gap section is the last one. Change "2.1 Analysis of Related Studies / 2.1.1 … 2.1.10" to sections 2.1 … 2.10 (one per paper) and make "Research Gap Identification from Related Studies" Section 2.11. Update TOC, cross-references and the text that says "Table 2.1" / "Section 2.2".

**L8 — The last chapter heading says "Bibliography" but the TOC says "References".** Use "References" everywhere, same style as the reference.

**L10 — REMOVE Section 3.4.5 "Complete Federated Round Algorithm" (Algorithm 1) and Section 3.4.6 "Planned Evaluation Metrics" completely.**
- Delete both subsections from `chapters/ch3_system_design.tex`, including the algorithm environment and the five metric items.
- Remove every reference to them: `\ref`/text mentions of "Algorithm 1", "Section 3.4.5", "Section 3.4.6", the TOC entries (they disappear automatically after recompiling twice), and the algorithm-related packages (`algorithm2e`/`algpseudocode`/`algorithmicx`) from the preamble if nothing else uses them. There must be no "List of Algorithms".
- Section 3.4 now ends with 3.4.4 (FLTrust). Add one sentence at the end of 3.4 saying that the end-to-end federated round is described step by step in Section 3.2.5, so the section does not end abruptly.
- Keep only the short one-line mentions of the evaluation plan that already exist in the Abstract, Objective 7 and the Phase 2 plan in Chapter 4; do NOT expand them, and make sure none of them points to the deleted section. Do not write any new metric definitions.
- Prune the List of Abbreviations: delete any entry (e.g. AUC-ROC, AUC-PR, FPR, TPR, ReLU, etc.) that is no longer used anywhere in the remaining text.
- Re-check equation numbering and cross-references after the deletion (nothing may print as "??").
- Because this frees about 2 pages, the Chapter 3 budget in L3 becomes 12–14 pages. Do NOT pad to compensate; the total must still land on 40–42 pages by keeping the genuine content (for example, don't over-cut Chapter 2 or the stage descriptions).

**L11 — Table captions must be BELOW the table, exactly like figure captions.**
Currently the caption "Table 2.1: …" is printed above the table. Move the caption of EVERY table (Table 2.1 and Table 3.1) below the table, using the same caption style, font, spacing and alignment as the figure captions (and as the reference report). Implementation: put `\caption{...}` and `\label{...}` AFTER the tabular content (for `longtable`, after the last row, before `\end{longtable}`), and set `\captionsetup[table]{position=below}` together with the same `skip` value used for figures. Check the rendered pages: caption directly under the table, no table split from its caption, and the List of Tables still lists both tables with the right page numbers.

**L9 — Overfull/underfull boxes.** After all edits, `main.log` must contain no `Overfull \hbox` larger than 2 pt and no `Overfull \vbox`. Fix long equations with `split`/`aligned`, and long URLs/words with `\sloppy`/hyphenation hints.

## 2. Content accuracy problems (must fix — a reviewer will notice these)

**C1 — Roll numbers are invented.** The title page, certificate and declaration print `SCT22AM001/002/003`, which are NOT our roll numbers (001 belongs to a different team's report). Put the three roll numbers in macros `\rolla \rollb \rollc` and set them to `SCT23AM___` for now (the prefix is the user's instruction; keep the three digits blank). Do not invent values. Same for full student names: keep `\namea \nameb \namec` macros (currently Abhin, Adithyan, Benson) so they can be changed in one place.

**C2 — Designations.** The certificate lists the guide as "Assistant Professor". I have not confirmed this. Put guide and coordinator designations in macros with a `% VERIFY` comment.

**C3 — Dataset field error.** Section 3.2.1 says "transaction timestamp (D1…D15)". In IEEE-CIS the timestamp field is `TransactionDT` (a time offset); `D1–D15` are time-delta features. Correct the wording. Also align the Stage 1 description with our real preprocessing: chronological train/validation/test split with temporal windows (`window_id`), grouping by card key (`card_key_id`), a reduced set of 48 selected features (feature selection + dimensionality reduction), GPU preprocessing with RAPIDS. If the repo contains a preprocessing spec/notebook/README, read it and make Stage 1 consistent with it; remove claims about preprocessing steps (e.g. "learned local median embeddings", "rolling temporal normalizer") that are not in our pipeline.

**C4 — Overclaiming language (Phase 1 is design-only).** Soften:
- Abstract, Ch. 1, Ch. 3, Ch. 4: "strictly neutralize", "mathematical immunity", "completely neutralizing" → "mitigate", "reduce the risk of", "is designed to resist". DP-SGD gives a formal (ε, δ) bound on what the released updates reveal about any single record; it does not make DLG impossible.
- FLTrust: do not claim it neutralizes free-riders in general (zero/noise-only updates are not necessarily negative-cosine). Say it down-weights updates that are not aligned with the server's reference update.
- Section 2.1.5: "provable Byzantine robustness even when up to 60% malicious" → say the FLTrust paper reports robustness in experiments with up to 60% malicious clients and gives a bounded-error analysis under stated assumptions (check the paper's own wording in `./reference/`).

**C5 — Unsupported numbers.** Remove, or replace with "to be measured in Phase 2", every figure that is not from a cited paper or a decision we made: "from hours to seconds", "over 20× speedups" (cuDF), "strictly sub-10 milliseconds" and "satisfying core banking SLAs", "guarantees ε ≤ 4.0 … across typical 50-round schedules" (write it as a TARGET privacy budget, not a guarantee), "approximately 100 transactions" in D0 (say "a small clean root set"), and the software versions "Python 3.11 / PyTorch 2.4 / CUDA 12.6" unless they match our actual environment files (`requirements.txt`, `environment.yml`, or the repo README) — if you cannot verify them, drop the version numbers.

**C6 — Equation/notation errors and inconsistencies.**
- Eq. (3.20) is wrong as written (`g0 = argmin L(w+g; D0) − w`). Define it as the update obtained by training the current global model on D0: `g0^t = w0^{t,E} − w^t`, where `w0^{t,E}` are the server's parameters after local training on D0.
- Eq. (3.16): the loss is called "focal-weighted" but it is a class-weighted binary cross-entropy. Name it consistently (class-weighted cross-entropy) in 3.2.2, 3.4.2 and everywhere else, and fix the brackets so the weight λ_fraud multiplies only the fraud term: `-(1/|V|) Σ [ λ y log ŷ + (1−y) log(1−ŷ) ]`. State that λ_fraud ≈ 1/0.035 ≈ 28 is derived from the IEEE-CIS fraud rate.
- Privacy accountant: the text says "RDP accountant" in 3.2.2 but "Moments Accountant" in 3.2.5. Use one story: Opacus uses a Rényi-DP accountant (RDP), the successor of the moments accountant of Abadi et al. Make 3.2.2, 3.2.5, Eq. (3.10) and Section 2.1.6 consistent. Also state that DP-SGD gives record-level privacy at each bank.
- Eq. (3.7)/(3.8) vs (3.23)/Algorithm 1: use the same form everywhere (with or without ε0 and η_g) and the same symbol for the global learning rate.
- Check that every symbol is defined at first use and no equation number is duplicated or skipped.

**C7 — Stage 4 contradicts Figure 3.1.** The architecture image has ONE decision diamond with two outcomes (Yes → Block Account / Raise Alert, No → Monitor Transactions), but the text describes three tiers (τ_low / τ_high with human review). Resolve it: keep the diagram as the primary design and explain that "Yes" corresponds to p ≥ τ_high; "No" covers p < τ_high, where the transactions with τ_low ≤ p < τ_high are placed in the enhanced-monitoring queue for analyst review. Make Figure 3.5, the text and Section 4's description say the same thing.

**C8 — Tools list and Figure 3.6 disagree.** Figure 3.6 shows FastAPI, PostgreSQL/Timescale, alert webhooks, etc., but Section 3.3 does not describe them (and describes tools the figure omits). Make the two match exactly. Only list a tool in Section 3.3 if it is part of our design/stack; describe each in 2–3 lines.

**C9 — Source of the server root dataset D0.** FLTrust needs a small clean root set at the server, but our whole premise is that banks do not share raw data. Add 2–3 sentences (Section 3.2.3 and the Limitations) stating the assumed provenance of D0 (e.g. a small consented/curated or public/synthetic set held out by the consortium coordinator) and that this is an open design assumption for Phase 2. Keep Table 3.1 consistent with this.

**C10 — Fact-check Chapter 2 against the real papers.** For each of the 10 reviewed papers open the PDF in `./reference/` (or, if a paper is not there, mark it `% UNVERIFIED` and remove every number/claim you cannot support from the paper itself). Check in particular: dataset sizes and fraud rates, the "50 temporal windows" in Menezes & Filho, the "22% average accuracy improvement" for FedProx, the "10×–100× fewer rounds" for FedAvg, the "over 10,000 transactions/second" for STAGN, and the metrics reported. Do not keep a claim just because it sounds plausible. Also verify every entry in `references.bib` (authors, venue, year, volume, pages) against the PDF.

## 3. Do not change

- Font, margins, spacing, heading style, colours — these must still match the reference.
- The architecture facts: IEEE-CIS, five Flower nodes, three-layer GAT with four heads, FedProx, Opacus DP-SGD, FLTrust, Stage 1–4 names and order.
- The explanation of all four stages (keep it, just remove the duplicated equations and filler).

## 4. Verification gates (all must pass; report each in CHANGELOG.md)

1. `pdfinfo main.pdf | grep Pages` → 40, 41 or 42.
2. Every page image reviewed: no text outside margins, no overlapping text/boxes/arrows in any figure, Table 2.1 complete (10 rows), certificate on one page, no page more than 25% empty (except chapter ends).
3. `grep -rn '\*\*' chapters frontmatter` → no matches; PDF text has no `**`, `??`, or "TODO".
4. TOC, List of Figures and List of Tables page numbers and section numbers match the body (2.1…2.11 structure). Section 3.4 ends at 3.4.4; there is no Algorithm 1 and no "Planned Evaluation Metrics" section anywhere in the PDF (`pdftotext main.pdf - | grep -i -E "algorithm 1|planned evaluation metrics"` → no matches). Both table captions are below their tables.
5. `main.log`: no undefined references/citations, no overfull boxes > 2 pt.
6. Each equation appears once (Section 3.4) and is numbered consistently; Chapter 2 and Section 3.2 refer to it by number.
7. Every number in Chapters 2–3 is either from a cited paper (verified), one of our design parameters, or labelled as a Phase 2 target.
8. Abstract on page i, the standalone Abstract (`deliverables/Abstract.pdf`) and the slide deck (`deliverables/Phase1_Presentation.pptx`) all use the same title, team, wording of claims and the same corrected diagrams. If the deck or abstract already exist, update them to match every change above (softened claims, corrected Stage 4 policy, new figures); re-render every slide to an image and check for overflow/overlap.
9. Copy the final `main.pdf` to `deliverables/` and rebuild `phase1_source.zip`.

Report back with: final page count, the list of issue IDs fixed, and any issue you could not fix and why.

## 5. How to apply the fixes, and Overleaf packaging (added instructions)

**5.1 Edit the `.tex` files directly.** Make every fix by editing the existing LaTeX sources (`main.tex`, `preamble.tex`, `frontmatter/*.tex`, `chapters/*.tex`, `references.bib`, `figures/src/*.tex`). Do NOT create `main.py` or any other script that regenerates or overwrites the report text or LaTeX. Helper commands for checking (compile, `pdftoppm`, `pdfinfo`, `grep`) are fine, but the fixed content must live in the `.tex` files themselves so I can open and edit them in Overleaf.

**5.2 Make the project Overleaf-ready, then zip it.**
- The project must compile on Overleaf with the default pdfLaTeX compiler (TeX Live) and no shell-escape. Use only packages that Overleaf ships. `main.tex` must be in the zip root.
- Use only relative paths (`figures/pdf/fig3_2.pdf`, `chapters/ch1_introduction.tex`, ...). No absolute paths, no `\input` of files outside the project.
- The TikZ figures are compiled to PDF locally (`figures/pdf/*.pdf`) and included with `\includegraphics`, so Overleaf does not have to compile them. Keep the TikZ sources in `figures/src/` as well. Include `figures/architecture.png` (or a PDF version of it) and the college emblem image used on the title and certificate pages.
- Use the bibliography tool (`bibtex` or `biber`) that matches Overleaf's default build for the bibliography style you chose, and make sure `references.bib` is in the zip.
- Delete build junk before zipping: `*.aux *.log *.out *.toc *.lof *.lot *.bbl *.blg *.fls *.fdb_latexmk *.synctex.gz`, the `pages/` folder, and everything under `reference/` (the reference papers and the AdvoLens PDF must NOT be in the zip).
- Create `deliverables/phase1_report_overleaf.zip` containing: `main.tex`, `preamble.tex`, `references.bib`, `frontmatter/`, `chapters/`, `figures/`, and a short `README_OVERLEAF.md` (how to open it: "New Project -> Upload Project -> choose this zip"; main file `main.tex`; compiler pdfLaTeX; where the title, names, roll-number, guide and date macros are; expected page count).
- Before declaring it done, TEST the zip: unzip it into a fresh empty folder, compile there from scratch with `latexmk -pdf main.tex`, and confirm the page count is 40-42 and the output matches the PDF you checked. If it needs a package or font that Overleaf does not have, fix that.
- Also copy the compiled `main.pdf` to `deliverables/`.

**5.3 Report back** with: the final page count, the issue IDs fixed, anything not fixed and why, and the path of the Overleaf zip.
