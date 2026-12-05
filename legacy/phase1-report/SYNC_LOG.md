# Overleaf Manual Edits Synchronization Log (SYNC_LOG.md)

**Date & Time:** October 29, 2026  
**Source of Truth:** `./overleaf_latest/` (User Overleaf Export)  
**Target:** Project Root (`./`)  

---

## 1. Summary of Differences & Adopted Changes

| File | Status / Change Type | Who Changed It | Description of What Changed |
| :--- | :--- | :--- | :--- |
| `preamble.tex` | Modified | User | Formatted `\projecttitle` with manual linebreaks; added full team names and actual roll numbers (`Abhin C` / `SCT23AM003`, `Adithyan B M` / `SCT23AM004`, `Benson Babu Jacob` / `SCT23AM026`); updated guide (`Prof. Rejimol Robinson R R`), guide designation (`Assistant Professor and Head`), coordinator (`Prof. Kavitha K V`), and designations. Added `\providecommand{\SCT}{SCT}` to guarantee clean macro resolution. |
| `frontmatter/titlepage.tex` | Modified | User | Populated author blocks with full student names and roll numbers (`ABHIN.C (SCT23AM003)`, `ADITHYAN B.M (SCT23AM004)`, `BENSON BABU JACOB (SCT23AM026)`). |
| `frontmatter/certificate.tex` | Modified | User | Populated student names and roll numbers; converted bottom faculty signature blocks into 3-column minipage layout (Project Guide: Rejimol Robinson R R; Project Coordinator 1: Prof. Kavitha K V; Project Coordinator 2: Prof. Rejimoan R); removed old HoD block. |
| `frontmatter/acknowledgement.tex` | Modified | User | Removed separate Head of Department acknowledgment paragraph; updated guide designation referencing `\guidedesignation{}`. |
| `frontmatter/declaration.tex` | Identical | None | Exact match between Overleaf export and project root. |
| `frontmatter/abstract.tex` | Identical | None | Exact match between Overleaf export and project root. |
| `frontmatter/abbreviations.tex` | Identical | None | Exact match between Overleaf export and project root. |
| `chapters/ch1_introduction.tex` | Identical | None | Exact match between Overleaf export and project root. |
| `chapters/ch2_literature_review.tex` | Identical | None | Exact match between Overleaf export and project root. |
| `chapters/ch3_system_design.tex` | Modified | User + Assistant | Replaced TikZ diagrams for Figures 3.3, 3.4, and 3.5 with user PNG images (`figures/fig3.3.png`, `figures/fig3.4.png`, `figures/fig3.5.png`) using `[width=0.92\textwidth]`; kept Figure 3.2 TikZ input (`figures/src/fig3_2.tex`); removed Figure 3.6 TikZ input. Fixed leftover dangling reference by deleting `"Figure~\ref{fig:tech_stack} illustrates the tiered organization of the software stack."` in Section 3.3. |
| `chapters/ch4_conclusion.tex` | Modified | User | Condensed conclusion to 3 unified, coherent paragraphs without section breaks, fitting cleanly onto a single page without orphan headers or overflow. |
| `references.bib` | Identical | None | Exact match between Overleaf export and project root. |
| `figures/fig3.3.png` | Added | User | User-generated high-resolution architectural diagram for Stage 2 (Local FraudGAT Training with FedProx & Opacus DP-SGD). |
| `figures/fig3.4.png` | Added | User | User-generated high-resolution architectural diagram for Stage 3 (Server Trust Bootstrapping & FLTrust Robust Aggregation). |
| `figures/fig3.5.png` | Added | User | User-generated high-resolution architectural diagram for Stage 4 (Fraud Decision Engine, Mitigation Policy, & Audit Archive). |
| `figures/college_logo.png` | Updated | User | Replaced low-res logo (45 KB) with high-res college insignia (1.18 MB). |
| `figures/src/fig3_3.tex` | Archived | Assistant | Moved old TikZ source to `figures/archive_unused/fig3_3.tex`. |
| `figures/src/fig3_4.tex` | Archived | Assistant | Moved old TikZ source to `figures/archive_unused/fig3_4.tex`. |
| `figures/src/fig3_5.tex` | Archived | Assistant | Moved old TikZ source to `figures/archive_unused/fig3_5.tex`. |
| `main.tex` | Identical | None | Exact match between Overleaf export and project root. |

---

## 2. Line-Level Diffs

### `preamble.tex`
```diff
--- phase1-report/preamble.tex
+++ overleaf_latest/preamble.tex
@@ -88,4 +88,6 @@
-\newcommand{\projecttitle}{FedAgent-Bank: Cross-Bank Fraud Detection using Federated Graph Attention Networks with Byzantine-Robust Aggregation and Differential Privacy}
+\newcommand{\projecttitle}{FedAgent-Bank:
+A Federated AI Agent System
+for Cross-Banking Fraud Detection}
 \newcommand{\shorttitle}{FedAgent-Bank}
@@ -100,6 +102,6 @@
-\newcommand{\namea}{Abhin}
-\newcommand{\rolla}{SCT23AM___}
-\newcommand{\nameb}{Adithyan}
-\newcommand{\rollb}{SCT23AM___}
-\newcommand{\namec}{Benson}
-\newcommand{\rollc}{SCT23AM___}
+\newcommand{\namea}{Abhin C}
+\newcommand{\rolla}{SCT23AM003}
+\newcommand{\nameb}{Adithyan B M}
+\newcommand{\rollb}{SCT23AM004}
+\newcommand{\namec}{Benson Babu Jacob}
+\newcommand{\rollc}{SCT23AM026}
@@ -108,6 +110,6 @@
-\newcommand{\guide}{Prof. Rejimol Robinson}
-\newcommand{\guidedesignation}{Assistant Professor}
-\newcommand{\coordinator}{Prof. Syama R}
-\newcommand{\coordinatordesignation}{Assistant Professor}
+\newcommand{\guide}{Prof. Rejimol Robinson R R}
+\newcommand{\guidedesignation}{Assistant Professor and Head}
+\newcommand{\coordinator}{Prof. Kavitha K V}
+\newcommand{\coordinatordesignation}{Assistant Professor}
```

### `frontmatter/acknowledgement.tex`
```diff
--- phase1-report/frontmatter/acknowledgement.tex
+++ overleaf_latest/frontmatter/acknowledgement.tex
@@ -8,2 +8,0 @@
-We express our sincere thanks to \textbf{\hod}, Head of Department, Computer Science and Engineering, Sree Chitra Thirunal College of Engineering Trivandrum for providing us with all the necessary facilities, institutional encouragement, and support.
-
@@ -12,1 +10,1 @@
-We would like to place on record our profound gratitude to our project guide \textbf{\guide}, \guidedesignation, Department of Computer Science and Engineering, Sree Chitra Thirunal College of Engineering Trivandrum for invaluable guidance, patient mentorship, constructive suggestions, and constant technical encouragement throughout the design and formulation of this work.
+We would like to place on record our profound gratitude to our  project guide \textbf{\guide}, \guidedesignation{} of Department of Computer Science and Engineering, Sree Chitra Thirunal College of Engineering Trivandrum for invaluable guidance, patient mentorship, constructive suggestions, and constant technical encouragement throughout the design and formulation of this work.
```

### `frontmatter/certificate.tex`
```diff
--- phase1-report/frontmatter/certificate.tex
+++ overleaf_latest/frontmatter/certificate.tex
@@ -19,1 +19,1 @@
-This is to certify that the report entitled \textbf{\projecttitle} submitted by \textbf{\MakeUppercase{\namea}\ (\rolla)}, \textbf{\MakeUppercase{\nameb}\ (\rollb)} and \textbf{\MakeUppercase{\namec}\ (\rollc)} to the \university\ in partial fulfillment of the requirements for the award of the degree of \degree\ in Computer Science and Engineering (Artificial Intelligence and Machine Learning) is a bonafide record of the project work carried out by them under our guidance and supervision.
+This is to certify that the report entitled \textbf{\projecttitle} submitted by \textbf{\MakeUppercase{ABHIN.C}\ (\SCT23AM003)}, \textbf{\MakeUppercase{ADITHYAN.B.M}\ (SCT23AM004)} and \textbf{\MakeUppercase{BENSON BABU JACOB}\ (SCT23AM026)} to the \university\ in partial fulfillment of the requirements for the award of the degree of \degree\ in Computer Science and Engineering (Artificial Intelligence and Machine Learning) is a bonafide record of the project work carried out by them under our guidance and supervision.
@@ -24,28 +24,28 @@
-\begin{minipage}[t]{0.48\textwidth}
-\textbf{\guide}\par
-(Project Guide)\par
-\guidedesignation\par
-Dept. of CSE\par
-SCTCE\par
-Trivandrum
+\begin{minipage}[t]{0.33\textwidth}
+\begin{flushleft}
+\textbf{Rejimol Robinson R R}\\
+(Project Guide)\\
+Associate Professor \& Head
+\\Dept. of CSE\\
+SCTCE
+\end{flushleft}
 \end{minipage}%
-\hfill
-\begin{minipage}[t]{0.48\textwidth}
-\raggedleft
-\textbf{\coordinator}\par
-(Project Co-ordinator)\par
-\coordinatordesignation\par
-Dept. of CSE\par
-SCTCE\par
-Trivandrum
+\begin{minipage}[t]{0.33\textwidth}
+\begin{center}
+\textbf{Prof.Kavitha K V}\\
+(Project Coordinator)\\
+Associate Professor 
+\\Dept. of CSE\\
+SCTCE
+\end{center}
 \end{minipage}%
+\begin{minipage}[t]{0.33\textwidth}
+\begin{flushright}
+\textbf{Prof.Rejimoan R }\\ 
+(Project Coordinator)\\
+Professor 
+\\Dept. of CSE\\
+SCTCE
+\end{flushright}
 \end{minipage}
-
-\vfill
-
-\begin{center}
-\textbf{\hod}\par
-\hoddesignation\par
-Dept. of CSE\par
-SCTCE\par
-Trivandrum
-\end{center}
```

### `chapters/ch3_system_design.tex`
```diff
--- phase1-report/chapters/ch3_system_design.tex
+++ overleaf_latest/chapters/ch3_system_design.tex
@@ -90,1 +90,1 @@
-\input{figures/src/fig3_3.tex}
+\includegraphics[width=0.92\textwidth]{figures/fig3.3.png}
@@ -124,1 +124,1 @@
-\input{figures/src/fig3_4.tex}
+\includegraphics[width=0.92\textwidth]{figures/fig3.4.png}
@@ -151,1 +151,1 @@
-\input{figures/src/fig3_5.tex}
+\includegraphics[width=0.92\textwidth]{figures/fig3.5.png}
@@ -223,5 +223,1 @@
 The implementation of \shorttitle\ synthesizes modern, high-performance open-source frameworks across deep learning, federated optimization, graph processing, differential privacy, and GPU-accelerated computing. Figure~\ref{fig:tech_stack} illustrates the tiered organization of the software stack.
-
-\begin{figure}[!htbp]
-... \input{figures/src/fig3_6.tex} ...
-\end{figure}
```

*Note on Step 4.1 Fix:* The leftover sentence `"Figure~\ref{fig:tech_stack} illustrates the tiered organization of the software stack."` was deleted from line 223 so that no missing reference (`??`) is printed.

---

## 3. Discrepancy & Conflict Reports (Step 4.2)

### Mismatch Report: Figure 3.4 Equation vs. Text Formulation
- **Location:** Figure 3.4 (`figures/fig3.4.png`) vs Section 3.2.3 and Equation~\eqref{eq:fltrust_agg} in `chapters/ch3_system_design.tex`.
- **Detail:** The diagram in `figures/fig3.4.png` displays:
  $$w^{t+1} = w^t + g^t$$
  In contrast, the text in Section 3.2.3 and Equation~\eqref{eq:fltrust_agg} defines:
  $$w^{t+1} = w^t + \eta_g g^t$$
  (where $\eta_g$ denotes the global server learning rate, typically set to $1.0$).
- **Action Taken:** Per the explicit instruction in Step 4.2, `fig3.4.png` has **NOT** been edited or modified. When $\eta_g = 1.0$, both formulations are algebraically equivalent. This mismatch is noted here for the user to review.

---

## 4. Conflict Resolution
- Zero conflicts occurred between local post-export modifications and Overleaf edits.
- All user edits in Overleaf were cleanly adopted as the source of truth.
