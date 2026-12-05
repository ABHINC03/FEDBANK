# Format Analysis and Measurements: AdvoLens_Phase1_Report.pdf

This document records the empirical measurements and layout specifications reverse-engineered from the reference report (`./reference/AdvoLens_Phase1_Report.pdf`) rendered at 100 DPI and analyzed across all 46 pages.

---

## 1. Document Level & Geometry

- **Document Class**: LaTeX `report` (or `book` with oneside option).
- **Paper Size**: ISO A4 (`210 mm x 297 mm` / `8.27 in x 11.69 in`, `595.28 pt x 841.89 pt`).
- **Orientation**: Portrait, single-column throughout.
- **Margins**:
  - **Left (Inner / Binding)**: ~`32 mm` (`1.26 in`, ~`90 pt`) to accommodate spiral / hard binding gutter.
  - **Right (Outer)**: ~`25.4 mm` (`1.0 in`, ~`72 pt`).
  - **Top Margin**: ~`28 mm` (`1.10 in`, ~`80 pt`).
  - **Bottom Margin**: ~`28 mm` (`1.10 in`, ~`80 pt`).
  - **Text Width**: ~`152 mm` to `155 mm` (`6.0 in` to `6.1 in`).
  - **Text Height**: ~`235 mm` to `240 mm` (`9.25 in` to `9.45 in`).

---

## 2. Typography & Fonts

- **Font Family**: Times New Roman (Serif font family; in LaTeX: `mathptmx` or `newtxtext, newtxmath`).
- **Base Body Font Size**: `12 pt`.
- **Line Pitch / Line Spacing**:
  - Measured baseline-to-baseline distance: `31 px` at 100 DPI (~`22.3 pt`).
  - Corresponds to **1.5 line spacing** (`\linespread{1.3}` or `\usepackage[nodisplayskipstretch]{setspace} \onehalfspacing`).
- **Paragraph Formatting**:
  - First paragraph under any heading/chapter opener: No indentation (`\noindent`).
  - Subsequent paragraphs: First-line indent of `1.5 em` (~`18 pt` / `0.25 in`).
  - Paragraph skip: Minimal / zero vertical space between consecutive body paragraphs (`\parskip = 0pt`).
  - Alignment: Fully justified (`\sloppy` or standard LaTeX justification with hyphenation enabled).
- **Text Color**: Pure solid black (`#000000`). Headings are not colored (they are printed solid black bold).

---

## 3. Headings & Section Styling

- **Chapter Title Pages**:
  - Chapter titles do not start at the very top; they have a top vertical offset (~`40 pt` to `50 pt`).
  - "Chapter N" label: Left-aligned, Bold Serif, `\LARGE` or `\Huge` (~`20 pt`).
  - Vertical gap between "Chapter N" and title: `12 pt` to `18 pt`.
  - Chapter Name: Left-aligned, Bold Serif, `\huge` or `\Huge` (~`22 pt - 24 pt`).
  - Vertical gap after chapter title before body prose: ~`25 pt` to `30 pt`.
  - Numbering: Arabic numerals (1, 2, 3, 4).
  - Unnumbered frontmatter chapters (Abstract, Acknowledgement, Contents, List of Figures, List of Tables, List of Abbreviations, References) display the title alone, left-aligned, matching the Chapter Name font size.
- **Section Headings (`\section`)**:
  - Format: `X.Y Section Title` (e.g., `1.1 Problem Statement`, `3.2 Architecture Description`).
  - Left-aligned, Bold Serif, `\Large` (~`14 pt - 16 pt`).
  - Space before: ~`18 pt - 22 pt`. Space after: ~`10 pt - 12 pt`.
  - First paragraph immediately following is unindented.
- **Subsection Headings (`\subsection`)**:
  - Format: `X.Y.Z Subsection Title` (e.g., `3.2.1 Client Tier`).
  - Left-aligned, Bold Serif, `\large` (~`12 pt - 13 pt`).
  - Space before: ~`14 pt - 16 pt`. Space after: ~`6 pt - 8 pt`.
- **Unnumbered Subheadings / Paragraph Headings**:
  - E.g., `Objectives`, `Scope` in Chapter 1; `\textbf{Overview:}` in Chapter 2; `1. Python:` in Chapter 3.
  - Bold, inline or standalone line, `12 pt`.

---

## 4. Header, Footer & Page Numbering

- **Running Header**: **Completely empty** on all pages (`\fancyhead{}` / no top rule, no running header text).
- **Footer**:
  - Center: Page number.
  - Left / Right: Empty (`\fancyfoot[C]{\thepage}`).
- **Page Numbering Rules**:
  - **Cover Page & Title Page (Pages 1 & 2)**: No page numbers displayed (`\thispagestyle{empty}`).
  - **Certificate (Page 3)**: No page number displayed (`\thispagestyle{empty}`).
  - **Declaration (Page 4)**: No page number displayed (`\thispagestyle{empty}`).
  - **Front Matter (Abstract to Abbreviations, Pages 5 to 11)**: Lowercase Roman numerals centered at bottom (`i`, `ii`, `iii`, `iv`, `v`, `vi`, `vii`).
  - **Main Body (Chapter 1 Introduction to Conclusion & References)**: Resets to Arabic numeral **`1`** at Chapter 1 opener, centered at bottom (`1`, `2`, `3`, ..., `35`).

---

## 5. Front Matter Structure & Layout

1. **Cover / Title Page**:
   - Title: Bold, centered, ~`18 pt`, uppercase/title case.
   - Subtitle block:
     - `A Project (Phase 1) Report` (italic, ~`13 pt`)
     - `Submitted to the APJ Abdul Kalam Technological University` (italic, ~`11 pt`)
     - `in partial fulfillment of requirements for the award of degree` (italic, ~`11 pt`)
     - `Bachelor of Technology` (regular/bold, ~`13 pt`)
     - `in` (italic, ~`11 pt`)
     - `Computer Science and Engineering (Artificial Intelligence and Machine Learning)` (bold/italic, ~`12 pt`)
     - `by` (italic, ~`11 pt`)
     - Student Names and Roll numbers in parentheses: Centered, bold, vertical list (`Name (SCT22AM___)`).
   - College Crest / Emblem: Centered image (~`4.5 cm` wide).
   - Department & College Block:
     - `DEPARTMENT OF COMPUTER SCIENCE AND ENGINEERING` (bold, uppercase)
     - `SREE CHITRA THIRUNAL COLLEGE OF ENGINEERING TRIVANDRUM` (bold, uppercase)
     - `KERALA` (bold, uppercase)
     - Month and Year (e.g., `October 2025` / `November 2026`) (bold/regular).
2. **Second Title / Inner Title Page**:
   - Identical in layout and typography to the outer cover page.
3. **Certificate Page**:
   - Header:
     - `DEPT. OF COMPUTER SCIENCE & ENGINEERING` (bold, uppercase, centered)
     - `SREE CHITRA THIRUNAL COLLEGE OF ENGINEERING TRIVANDRUM` (bold, uppercase, centered)
     - Academic Batch: `2022 - 26` (bold, centered)
   - Centered College Crest (~`3.5 cm` wide).
   - Heading: `CERTIFICATE` (bold, uppercase, centered, ~`14 pt - 16 pt`).
   - Body Paragraph:
     - Standard bonafide text with bold title and bold student names/roll numbers.
   - Three Signatures:
     - Bottom-left: Project Guide (Prof. Rejimol Robinson, Assistant Professor, Dept. of CSE).
     - Bottom-right: Project Coordinator (Prof. Syama R, Assistant Professor, Dept. of CSE).
     - Bottom-center: Head of Department (Dr. Soniya B, Professor and Head, Dept. of CSE).
     - Signature lines left blank (no fake signatures).
4. **Declaration Page**:
   - Heading: `DECLARATION` (bold, uppercase, centered, ~`14 pt - 16 pt`).
   - Body prose: 3 paragraphs pledging original work, citing external sources, academic integrity.
   - Bottom-left: Place (`Trivandrum`) and Date (`\submissiondate`).
   - Bottom-right: Student names.
5. **Abstract**:
   - Heading: `Abstract` (left-aligned, bold serif, ~`22 pt`).
   - Length: ~250–300 words, single page (page `i`).
6. **Acknowledgement**:
   - Heading: `Acknowledgement` (left-aligned, bold serif, ~`22 pt`).
   - Acknowledging HoD Dr. Soniya B, Coordinator Prof. Syama R, Guide Prof. Rejimol Robinson, family and friends.
   - Names right-aligned at bottom (page `ii`).
7. **Contents (Table of Contents)**:
   - Heading: `Contents` (left-aligned, bold serif, ~`22 pt`).
   - Frontmatter sections listed with lowercase roman numerals (`i`, `ii`, `v`, `vi`, `vii`).
   - Dotted leaders (`\dotfill`) from title to right-aligned page number.
   - Chapter entries in bold with bold numbers and page numbers.
   - Section entries indented with dotted leaders.
8. **List of Figures & List of Tables**:
   - Headings: `List of Figures` and `List of Tables` (left-aligned, bold serif).
   - Entries formatted: `Figure X.Y  Caption Text ... Page` with dotted leader.
9. **List of Abbreviations**:
   - Heading: `List of Abbreviations` (left-aligned, bold serif).
   - Clean tabular/two-column alignment: Abbreviation in bold, full expansion in regular font.

---

## 6. Chapter & Content Patterns

- **Chapter 2 Literature Review Structure**:
  - Each reviewed paper has its own subsection: `2.x Paper Title / Topic`.
  - Inside each paper subsection, strict 5-part bold inline paragraph headers:
    1. `\textbf{Overview:}`
    2. `\textbf{Methodology:}`
    3. `\textbf{Advantages:}`
    4. `\textbf{Limitations:}`
    5. `\textbf{Relevance to Current Project:}`
  - Section `2.x Research Gap Identification from Related Studies`:
    - Summary comparison table: `No. | Author(s) & Year | Focus / Title | Method / Model | Key Points`.
    - Centered table caption below table.
    - Systematic gap identification prose.
- **Chapter 3 System Design Structure**:
  - `3.1 Introduction to Design`
  - `3.2 Architecture Description` with numbered sub-subsections for each stage.
  - `3.3 Tools and Technologies Used`: Categorized overview diagram + numbered list with bold heading per tool (`1. Python:`, `2. PyTorch:`, etc.).
  - `3.4 Algorithms and Models Used`: Algorithmic block, equations with numbers `(3.1)`, `(3.2)`, attention equations, aggregation rules.
- **Figures and Tables**:
  - Figure captions: Below figure, centered, serif, regular font, `Figure X.Y: Caption text`.
  - Table captions: Below table, centered, serif, regular font, `Table X.Y: Caption text`.
- **References**:
  - Heading: `References` (left-aligned, bold serif, unnumbered).
  - Style: Standard IEEE numeric brackets `[1]`, `[2]`, `[3]`, etc.
  - Hanging indentation.

---

## 7. Exact Page Count Target

- **AdvoLens Reference PDF Page Count**: 46 pages total (including cover, certificate, declaration, front matter, body, references).
- **Target for FedAgent-Bank**: Exactly 40–42 pages (strictly conforming to Prompt Section 2 & 3).
