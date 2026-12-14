# Overleaf Instructions for FedAgent-Bank Phase 1 Report

## How to Open in Overleaf
1. Log in to [Overleaf](https://www.overleaf.com).
2. Click **New Project** $\rightarrow$ **Upload Project**.
3. Select and upload `phase1_report_overleaf.zip`.
4. Ensure the main document is set to `main.tex`.
5. Compiler setting: **pdfLaTeX** (default TeX Live compiler, no shell-escape required).
6. Click **Recompile**.

## Project Configuration & Macros
All project metadata, team member details, roll numbers, and faculty designations are centralized in `preamble.tex`:
- `\projecttitle`: Project title
- `\shorttitle`: Short project title (`FedAgent-Bank`)
- `\batch`: Academic batch (`2022--26`)
- `\submissiondate`: Submission month and year (`November 2026`)
- `\namea`, `\nameb`, `\namec`: Student names (Abhin, Adithyan, Benson)
- `\rolla`, `\rollb`, `\rollc`: Roll numbers (currently `SCT23AM___`)
- `\guide`, `\guidedesignation`: Project guide details (`% VERIFY`)
- `\coordinator`, `\coordinatordesignation`: Project coordinator details (`% VERIFY`)
- `\hod`, `\hoddesignation`: Head of Department details (`% VERIFY`)

## Project Directory Structure
```
.
├── main.tex                 # Main report driver file
├── preamble.tex             # Packages, formatting, and metadata macros
├── references.bib           # IEEE-compliant BibTeX bibliography
├── README_OVERLEAF.md       # Overleaf usage instructions
├── frontmatter/
│   ├── titlepage.tex        # Cover page and inner title page
│   ├── certificate.tex      # Bonafide certificate (single page)
│   ├── declaration.tex      # Student declaration (single page)
│   ├── abstract.tex         # Abstract (Page i)
│   ├── acknowledgement.tex  # Acknowledgements
│   └── abbreviations.tex    # List of abbreviations
├── chapters/
│   ├── ch1_introduction.tex      # Chapter 1: Introduction, Problem Statement, Objectives
│   ├── ch2_literature_review.tex # Chapter 2: Literature Review (Sec 2.1-2.10) & Gap Analysis (Sec 2.11)
│   ├── ch3_system_design.tex     # Chapter 3: System Design & Algorithms (Sec 3.1-3.4)
│   └── ch4_conclusion.tex        # Chapter 4: Conclusion, Limitations & Phase 2 Plan
└── figures/
    ├── architecture.png     # Overall end-to-end architecture diagram (Fig 3.1)
    ├── college_logo.png     # Official SCTCE college emblem
    └── src/
        ├── fig3_2.tex       # Stage 1 TikZ source
        ├── fig3_3.tex       # Stage 2 TikZ source
        ├── fig3_4.tex       # Stage 3 TikZ source
        ├── fig3_5.tex       # Stage 4 TikZ source
        └── fig3_6.tex       # Tools & Technologies Stack TikZ source
```
