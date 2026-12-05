# USER_OWNED Policy: Protected Manual Edits & Lock Rules

The following files, configurations, and workflows are strictly owned and maintained by the user. They must NEVER be regenerated, overwritten, or modified by automated scripts or AI assistants unless explicitly instructed.

## 1. Protected User Figures
- `figures/fig3.3.png`, `figures/fig3.4.png`, `figures/fig3.5.png` are final and owned by the user.
- **NEVER** regenerate, redraw, rename, or replace them.
- **NEVER** switch Figures 3.3, 3.4, and 3.5 back to TikZ.
- The `\includegraphics` lines for these three figures in `chapters/ch3_system_design.tex` must not be changed unless explicitly requested by the user.

## 2. Overleaf Synchronization Protocol
- Before any future task involving report files: ask the user for a fresh Overleaf export, unzip it into `overleaf_latest/`, and repeat Step 1 and Step 2 of the sync protocol first.
- **NEVER** overwrite a file from an older state.
- If the user says *"I edited in Overleaf"*, always run this synchronization first.

## 3. Direct Editing Rule
- Do not create `main.py` or any script that regenerates the `.tex` files.
- Always edit `.tex` files directly.
