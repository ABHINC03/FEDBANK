# FedAgent-Bank: B.Tech Project (Phase 1) Report

This repository contains the complete LaTeX source code and assets for the B.Tech Phase 1 Project Report for **FedAgent-Bank: Cross-Bank Fraud Detection using Federated Graph Attention Networks with Byzantine-Robust Aggregation and Differential Privacy**.

The layout, geometry, typography, and chapter organization replicate the format of the official college reference report (`AdvoLens_Phase1_Report.pdf`) line-for-line.

---

## 1. Quick Start: Uploading to Overleaf

1. Download or locate `deliverables/phase1_source.zip`.
2. Log in to [Overleaf](https://www.overleaf.com).
3. Click **New Project** $\rightarrow$ **Upload Project**.
4. Select `phase1_source.zip`.
5. Ensure the compiler is set to **pdfLaTeX** (default in Overleaf).
6. Click **Recompile** to generate the final PDF report.

---

## 2. Project Metadata Configuration (`preamble.tex`)

All project-specific details, institutional names, team details, and dates are centralized as macros at the bottom of `preamble.tex`. To customize them, edit the corresponding lines:

| Macro | Description | Default Value |
|---|---|---|
| `\projecttitle` | Full project title | `FedAgent-Bank: Cross-Bank Fraud Detection using Federated Graph Attention Networks with Byzantine-Robust Aggregation and Differential Privacy` |
| `\shorttitle` | Abbreviated system name | `FedAgent-Bank` |
| `\namea`, `\rolla` | First team member name & roll | `Abhin`, `SCT22AM001` |
| `\nameb`, `\rollb` | Second team member name & roll | `Adithyan`, `SCT22AM002` |
| `\namec`, `\rollc` | Third team member name & roll | `Benson`, `SCT22AM003` |
| `\guide` | Project guide name | `Prof. Rejimol Robinson` |
| `\guidedesignation` | Project guide designation | `Assistant Professor` |
| `\coordinator` | Project coordinator name | `Prof. Syama R` |
| `\hod` | Head of Department name | `Dr. Soniya B` |
| `\submissiondate` | Formal submission date | `November 2026` |
| `\batch` | Academic batch | `2022--26` |

---

## 3. Directory Structure

```
phase1-report/
├── main.tex                    # Master LaTeX assembly file
├── preamble.tex                # Packages, formatting rules, and metadata macros
├── references.bib              # IEEE-style BibTeX citations
├── frontmatter/                # Front matter sections
│   ├── titlepage.tex           # Outer cover and inner title page
│   ├── certificate.tex         # Official bonafide certificate page
│   ├── declaration.tex         # Academic declaration page
│   ├── abstract.tex            # Project abstract (page i)
│   ├── acknowledgement.tex     # Formal acknowledgements (page ii)
│   └── abbreviations.tex       # Table of abbreviations (page vii)
├── chapters/                   # Core report chapters
│   ├── ch1_introduction.tex    # Introduction, Problem Statement, Objectives & Scope
│   ├── ch2_literature_review.tex # 10 Paper analyses, Comparison table & Gap analysis
│   ├── ch3_system_design.tex   # 4 Stages, Inter-stage flows, Tools & Algorithms
│   └── ch4_conclusion.tex      # Conclusion, Limitations & Phase 2 Plan
├── figures/                    # High-resolution diagrams & emblems
│   ├── architecture.png        # Full-width end-to-end architecture diagram
│   └── college_logo.png        # Official college crest
├── deliverables/               # Packaged deliverables
│   ├── Abstract.tex            # Standalone single-page abstract
│   └── phase1_source.zip       # Complete Overleaf-ready project archive
├── FORMAT_NOTES.md             # Reverse-engineered reference format measurements
└── REFERENCE_NOTES.md          # Comprehensive literature analysis
```

---

## 4. Local Compilation Command

To compile locally via standard TeX Live:
```bash
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```
