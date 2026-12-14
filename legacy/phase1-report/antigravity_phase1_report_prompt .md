# TASK: Generate the B.Tech Project (Phase 1) Report in LaTeX — exact replica of the reference format

You are an agent with file, terminal and LaTeX tools. Produce a complete, compile-ready LaTeX report for our capstone project, matching the layout, typography and chapter structure of the reference PDF **line for line**, but with OUR project's content.

## 0. Inputs (read ALL of these before writing anything)

| What | Where |
|---|---|
| Reference report to clone (format + structure) | `./reference/AdvoLens_Phase1_Report.pdf` (rename if different; locate it with a glob in `./reference/`) |
| Our research/reference papers | `./reference/` (all other PDFs) |
| Our architecture diagram (FedAgent-Bank, 4 stages) | `./figures/architecture.png` (if missing, rebuild it faithfully in TikZ from section 5 below) |

**Step 1 — Study the reference PDF first.** Rasterize pages (`pdftoppm -r 100`) and READ them as images, plus `pdftotext -layout`. Record: page size, margins, font family/size, line spacing, heading styles/colours, how chapter title pages look, header/footer, page-number style (roman front matter, arabic body), figure/table caption style, dotted TOC style, title page, certificate, declaration, acknowledgement. Write these findings to `FORMAT_NOTES.md` before coding. Do NOT guess; measure from the rendered pages.

**Step 2 — Study every paper in `./reference/`.** For each: title, authors, year, venue, problem, method, datasets, results, limitations. Write `REFERENCE_NOTES.md`. Only papers actually present in the folder (plus the standard ones named in section 5) may be cited. **Never invent a citation, DOI, number or result.** If a detail is not in the paper, omit it.

## 1. Project facts (use exactly)

- Project: **FedAgent-Bank** — cross-bank fraud detection using Federated Graph Attention Networks with Byzantine-robust aggregation (FLTrust), FedProx local objective, and differential privacy, with an agent-style fraud inference stage.
  *(TODO for me: confirm final title. Our internal repo name is FedFraud-GNN; the diagram title is FedAgent-Bank. Put the title in ONE macro `\projecttitle` in `main.tex` so it is a one-line change.)*
- Degree: B.Tech, Computer Science and Engineering (Artificial Intelligence and Machine Learning), APJ Abdul Kalam Technological University
- Institution: Sree Chitra Thirunal College of Engineering, Trivandrum, Kerala
- Batch 2022–26, report date: **October 2025 style → use the actual submission month/year macro `\submissiondate`** (default: November 2026)
- Team 6: **Abhin**, **Adithyan**, **Benson** (roll numbers as macros `\rolla \rollb \rollc`, leave `SCT22AM___` placeholders)
- Advisor/guide: **Prof. Rejimol Robinson** (Project Guide). Project coordinator, HoD names/designations: keep as macros, default to the reference's values (Prof. Syama R, Dr. Soniya B) and mark with `% VERIFY` comments.
- Technical facts we have decided (do not contradict): IEEE-CIS fraud dataset; Flower (flwr) FL simulation across **five bank nodes**; **three-layer GAT with four attention heads**; FLTrust Byzantine-robust aggregation; Opacus differential privacy; FedProx proximal objective; preprocessing follows the GNN data-drift approach of Menezes & Filho (IEEE Access, 2025); GPU-accelerated preprocessing (RAPIDS cuDF/cuML). Phase 1 = **design/literature/architecture only — NO experimental results, NO accuracy numbers.** If a metric is mentioned it must be framed as "planned evaluation" (e.g., AUC-ROC, AUC-PR, F1, recall at fixed FPR, privacy budget ε).

## 2. Hard requirements

1. **Total length: 40–42 pages** in the final PDF, counting everything (title page through references). Verify with `pdfinfo main.pdf | grep Pages`. Iterate (expand/trim prose, figure sizes, spacing — NOT font size or margins) until it is 40, 41 or 42. Never pad with blank pages or filler repetition; add genuine content.
2. **Identical look to the reference:** same font family and size, line spacing, margins, heading colours/sizes, chapter-opening style ("Chapter N" on one line, title below), page-number format, caption style, table style, dotted TOC leaders. Use the same document class family (`report`/`book` with `\titleformat` tweaks) as needed to match. Set the template once in `preamble.tex`.
3. **One LaTeX file per chapter** in `chapters/` plus front matter files, all `\input`/`\include`d from `main.tex`:
   ```
   main.tex  preamble.tex  references.bib
   frontmatter/ titlepage.tex  certificate.tex  declaration.tex  abstract.tex  acknowledgement.tex  abbreviations.tex
   chapters/ ch1_introduction.tex  ch2_literature_review.tex  ch3_system_design.tex  ch4_conclusion.tex
   figures/   (all images + TikZ sources)
   ```
   Lists of Contents / Figures / Tables are auto-generated (`\tableofcontents`, `\listoffigures`, `\listoftables`), with front matter in roman numerals and the body restarting at arabic 1, exactly like the reference.
4. **Section structure must mirror the reference** (same order, same sub-heading patterns), adapted to our topic:
   - Abstract · Acknowledgement · Contents · List of Figures · List of Tables · List of Abbreviations (ours: FL, GNN, GAT, FedAvg, FedProx, FLTrust, DP, ε-DP, DP-SGD, AUC-ROC, AUC-PR, IEEE-CIS, SMOTE if used, Opacus, etc.)
   - **Ch 1 Introduction** — intro text, 1.1 Problem Statement, 1.2 Objectives and Scope (with "Objectives" and "Scope" sub-headings)
   - **Ch 2 Literature Review** — one subsection per paper exactly in the reference pattern: **Overview → Methodology → Advantages → Limitations → Relevance to Current Project**; then **2.x Research Gap Identification** with the comparison table (No. / Author(s) & Year / Focus-Title / Method-Model / Key Points), followed by the gap analysis prose and the numbered list of how our system addresses the gaps
   - **Ch 3 System Design** — 3.1 Introduction to Design, 3.2 Architecture Description (with a subsection per stage, see §5), 3.3 Tools and Technologies Used, 3.4 Algorithms and Models Used
   - **Ch 4 Conclusion** (plus a short "Future Work / Phase 2 plan" paragraph inside it)
   - References (IEEE style numeric, like the reference)
   - Title page, Certificate and Declaration pages in the same layout/wording as the reference (swap names/title/guide; keep signature blocks as empty lines — no fake signatures or dates; use `\submissiondate`).
5. **Content rules:** original prose written by us in formal academic English; no copying sentences from papers; every technical claim traceable to a cited paper or clearly labelled as our design decision. No placeholders like "Lorem ipsum". Mention nothing as implemented/achieved unless it is stated in section 1. Do NOT reproduce text from the AdvoLens report — only its format.
6. **Diagrams:** include the uploaded end-to-end architecture image as Figure 3.1 (full width, sharp) AND redraw each stage as its own clean TikZ figure in the same visual style (rounded stage boxes, light-blue fill, arrows labelled "Build Graph", "Deploy Model", "Global Model Parameters"). Add further diagrams where they help, e.g.: GAT layer/attention-head diagram, FLTrust trust-scoring flow, FedProx/DP local training loop, federated round sequence diagram, data-flow/graph-construction diagram (transactions → nodes/edges), threat-model diagram (Byzantine/poisoned clients), comparison chart of related work. Every figure needs a numbered caption and must be referenced in the text (`\ref`).
7. **Compile cleanliness:** `latexmk -pdf` (or `pdflatex`+`bibtex` ×2) must produce zero errors, no overfull-box warnings beyond trivial, no undefined references/citations, no "??" in the PDF.

## 3. Page budget (target 41 pages total; adjust to land in 40–42)

| Part | Pages |
|---|---|
| Title, (blank/second title if reference has it), Certificate, Declaration | 4 |
| Abstract, Acknowledgement, Contents, Figures, Tables, Abbreviations | 6 |
| Ch 1 Introduction (+1.1, 1.2) | 6 |
| Ch 2 Literature Review (≥ 6 papers from `./reference/` + gap table + gap analysis) | 11 |
| Ch 3 System Design (3.1–3.4) | 18 |
| Ch 4 Conclusion | 2 |
| References | 1–2 |

## 4. Writing guidance per chapter

- **Abstract (≈ 250–300 words, one page):** problem (siloed bank data, fraud rings across banks, privacy regulation), approach (graph per bank → local GAT → FedProx + DP → FLTrust-secured aggregation → deployed inference agent), design contributions, and planned evaluation. No fabricated results.
- **Ch 1:** urbanization-style opening replaced by digital-payments growth and fraud; why centralized pooling is blocked (privacy/regulation/competition); why graphs (fraud rings, shared cards/devices/addresses); why federated; why robustness (poisoned/Byzantine clients) and DP (update leakage). 1.1 Problem Statement (one solid paragraph). 1.2 Objectives (numbered/prose like reference) and Scope (in-scope: simulated 5-bank FL, IEEE-CIS, GAT, FedProx, DP, FLTrust, inference agent; out-of-scope: real bank deployment, cross-silo legal agreements, secure-aggregation cryptography beyond what is stated).
- **Ch 2:** analyse the papers in `./reference/` in the same five-part pattern as the reference. Include foundational ones if present in the folder (FedAvg, FedProx, GAT, FLTrust, DP-SGD/Opacus, Flower, Menezes & Filho GNN data-drift, IEEE-CIS fraud GNN papers, federated GNN papers). Each ≈ 0.7–1.2 page. Table + gap prose must lead naturally to our unified design (graph + federated + Byzantine-robust + DP + agent inference are rarely combined).
- **Ch 3.1:** modular multi-stage design overview, design goals (privacy, robustness, scalability, modularity, explainability), data flow in one pass.
- **Ch 3.2 Architecture Description:** see §5 — this is the core of the report and must be detailed.
- **Ch 3.3 Tools and Technologies Used:** numbered list like the reference with a short paragraph each — Python, PyTorch, PyTorch Geometric (or whichever is in our stack notes), Flower, Opacus, RAPIDS cuDF/cuML (GPU preprocessing), pandas/NumPy, IEEE-CIS dataset, Git/GitHub, Jupyter, WSL2/CUDA. Add an overview figure of the stack by tier like the reference's Figure 3.5.
- **Ch 3.4 Algorithms and Models Used:** GAT (attention coefficients, multi-head, 3 layers × 4 heads; give the equations), graph construction logic, FedProx objective (with proximal term μ), DP-SGD (clipping + Gaussian noise, privacy accounting), FLTrust (server root dataset/reference update, ReLU-clipped cosine trust score, norm normalization, weighted aggregation), federated round pseudo-code (use `algorithm2e` or `algorithmicx`), class-imbalance handling, planned evaluation metrics. Equations numbered.
- **Ch 4:** concise synthesis + limitations + Phase 2 plan (implementation, experiments, ablations, privacy-utility trade-off, Byzantine attack simulations).

## 5. System architecture — explain EVERY stage (core requirement)

Insert the uploaded diagram, then give each stage its own subsection (3.2.1 – 3.2.4) with: purpose, inputs, step-by-step internal components, outputs, design justification, security/privacy notes, and its own TikZ figure. Also add 3.2.5 explaining the **inter-stage flows**.

**Stage 1 — Local Data & Graph Construction (at each bank)**
Transaction Data (database cylinder) → Graph Builder → Client Subgraphs. Explain: raw data never leaves the bank; feature selection/preprocessing (data-drift-aware, GPU-accelerated); how nodes (cards/accounts/devices/addresses/transactions) and edges (shared attributes, temporal links) are defined; temporal windows; label handling; each bank holds its own subgraph(s); output is the local graph tensor set consumed by Stage 2. Arrow "Build Graph" leads to Stage 2.

**Stage 2 — Client GNN Training**
Local FraudGAT (GAT) → FedProx Local Objective → Differential Privacy (noise on updates) → Local Model Updates. Explain: the three-layer, four-head GAT and attention over neighbours; why FedProx's proximal term stabilises training under non-IID bank data; clipping + Gaussian noise (Opacus) before leaving the client; what a "model update" contains; the loop that starts each round from the **Global Model Parameters** returned from the server (feedback arrow on the right of the diagram). Updates go to Stage 3.

**Stage 3 — Secure Federated Server**
FLTrust Validation / Trust Scoring → Robust Weighted Aggregation → Secure Aggregated Global Model. Explain: threat model (poisoned/Byzantine clients, free-riders); server-side root/reference update, cosine similarity trust score, magnitude normalisation, trust-weighted averaging; why it outperforms plain FedAvg under attack; round management (sampling, rounds, convergence); resulting global model; arrow "Deploy Model" to Stage 4 and parameter broadcast back to Stage 2.

**Stage 4 — Fraud Inference Agent**
Fraud Decision? (diamond) → **Yes** → Block Account / Raise Alert; **No** → Monitor Transactions → both log into the Fraud Inference Archive. Explain: online scoring of incoming transactions using the deployed global model on the bank's local graph, thresholding and decision policy, alert/block actions, human-in-the-loop review, the archive of decisions as an audit trail and a source of feedback for future retraining; the "agent" role (observe → decide → act → log).

**3.2.5 End-to-end flow & cross-stage concerns:** round-by-round walkthrough, trust boundaries (what stays local vs. what is shared), privacy budget accounting, scalability to more banks, and failure handling.

## 6. Workflow you must follow

1. Read reference PDF + papers → write `FORMAT_NOTES.md`, `REFERENCE_NOTES.md`.
2. Create the skeleton (`preamble.tex`, `main.tex`, empty chapter files) and get the front matter + a dummy chapter to **visually match** the reference page-by-page (render both, compare side by side) BEFORE writing prose.
3. Write chapters one by one, compiling after each.
4. Build all figures (TikZ + the provided image), then all tables and the bibliography (`references.bib` from the actual papers only).
5. Compile the full document, check page count (40–42), check no `??`, check TOC/LoF/LoT correctness.
6. Final QA pass: compare every page type against the reference (title, certificate, declaration, chapter openers, table, figure, reference list). Fix any difference in font, spacing, heading colour or numbering.
7. Deliver: `main.pdf`, the full source tree zipped, and a short `README.md` explaining the macros to edit (title, names, roll numbers, guide, date) and the build command.

## 7. Two additional deliverables (same project, same facts, same figures)

### 7A. Standalone Abstract (separate from the report's abstract page)
- Look in `./reference/` for a sample abstract/synopsis document. If one exists, clone its format exactly (title block, team names, guide, word limit, headings, keywords). If none exists, produce a clean single A4 page: title, team members, guide, department/institution, abstract (250–300 words), and 5–6 keywords.
- Output: `deliverables/Abstract.tex` + `deliverables/Abstract.pdf` (and `Abstract.docx` via pandoc if the reference sample is a Word file).
- Its text must be consistent with the abstract on page i of the report (same claims, no extra ones).

### 7B. Phase 1 Project Presentation (PPTX)
- Look in `./reference/` for a sample presentation (.pptx/.pdf). If one exists, clone its template: slide size, theme colours, fonts, title/footer layout, slide numbering, section order. If none exists, use a clean 16:9 academic template (college name + department in the footer, slide numbers).
- Length: **14–18 slides** for a ~10–12 minute talk. Suggested order (adapt to the sample if it differs): Title → Team & Guide → Problem Statement → Motivation → Objectives → Scope → Literature Survey (table) → Research Gap → Proposed System Overview (full architecture diagram) → Stage 1 → Stage 2 → Stage 3 → Stage 4 (one slide each, with the stage figure and 3–4 short bullets) → Algorithms/Models (GAT, FedProx, DP, FLTrust) → Tools & Technologies → Planned Evaluation & Phase 2 Plan/Timeline → Conclusion → References → Thank you / Q&A.
- Slides: short bullets (max ~6 per slide, ≤ 12 words each), large readable diagrams (reuse the TikZ/PNG figures exported at 300 dpi), no walls of text. Put the fuller explanation in **speaker notes** for every slide (3–5 sentences) so the presenter can talk from them.
- No fabricated results or numbers. Phase 1 = design only; present planned evaluation as "planned".
- Build with python-pptx (or pptxgenjs). Render every slide to an image (LibreOffice → PDF → PNG) and visually check for overflow, overlap, cut-off text and inconsistent fonts before delivering.
- Output: `deliverables/Phase1_Presentation.pptx` and a PDF export `deliverables/Phase1_Presentation.pdf`.

## 8. Folder layout (create exactly this; I will run everything from the project root)

```
phase1-report/                      <- project root (open THIS folder in Antigravity)
├── reference/                      <- INPUTS (read-only, do not modify)
│   ├── AdvoLens_Phase1_Report.pdf  <- format reference
│   ├── <all research papers>.pdf
│   ├── <sample abstract, if any>
│   └── <sample presentation, if any>
├── figures/
│   └── architecture.png            <- my FedAgent-Bank diagram (input); agent adds its generated figures here
├── PROMPT.md                       <- this file
├── FORMAT_NOTES.md                 <- generated
├── REFERENCE_NOTES.md              <- generated
├── main.tex  preamble.tex  references.bib
├── frontmatter/   chapters/        <- LaTeX sources
├── deliverables/                   <- FINAL OUTPUTS
│   ├── main.pdf  (copy of the compiled report, 40–42 pages)
│   ├── Abstract.pdf (+ .tex / .docx)
│   ├── Phase1_Presentation.pptx (+ .pdf)
│   └── phase1_source.zip
└── README.md
```
All files must be created inside this root. Never write outside it, never overwrite anything in `reference/`.

## 9. Do NOT

- Do not change font size/margins/spacing to hit the page count.
- Do not invent papers, results, datasets, numbers, signatures, dates, or roll numbers.
- Do not copy sentences from the reference report or from papers.
- Do not leave any TODO text inside the PDF (use `% TODO` only in `.tex` comments).
- Do not merge chapters into one file.
