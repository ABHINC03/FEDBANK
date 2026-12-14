#!/usr/bin/env python3
import os
import zipfile
import shutil

def package():
    root = "/home/abhin/mainproject/FEDBANK/phase1-report"
    deliverables_dir = os.path.join(root, "deliverables")
    os.makedirs(deliverables_dir, exist_ok=True)
    
    zip_paths = [
        os.path.join(deliverables_dir, "phase1_report_overleaf.zip"),
        os.path.join(deliverables_dir, "FedAgent_Bank_Phase1_Overleaf.zip")
    ]
    
    files_to_include = [
        "main.tex",
        "preamble.tex",
        "references.bib",
        "README.txt",
        "README_OVERLEAF.md",
        "CHANGELOG.md",
        "USER_OWNED.md",
        "SYNC_LOG.md",
        os.path.join("frontmatter", "titlepage.tex"),
        os.path.join("frontmatter", "certificate.tex"),
        os.path.join("frontmatter", "declaration.tex"),
        os.path.join("frontmatter", "abstract.tex"),
        os.path.join("frontmatter", "acknowledgement.tex"),
        os.path.join("frontmatter", "abbreviations.tex"),
        os.path.join("chapters", "ch1_introduction.tex"),
        os.path.join("chapters", "ch2_literature_review.tex"),
        os.path.join("chapters", "ch3_system_design.tex"),
        os.path.join("chapters", "ch4_conclusion.tex"),
        os.path.join("figures", "architecture.png"),
        os.path.join("figures", "college_logo.png"),
        os.path.join("figures", "fig3.3.png"),
        os.path.join("figures", "fig3.4.png"),
        os.path.join("figures", "fig3.5.png"),
        os.path.join("figures", "src", "fig3_2.tex"),
    ]
    
    for zip_path in zip_paths:
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
            for rel_path in files_to_include:
                abs_path = os.path.join(root, rel_path)
                if os.path.exists(abs_path):
                    zipf.write(abs_path, rel_path)
                else:
                    print(f"ERROR: Missing file: {abs_path}")
        print(f"Created: {zip_path} ({os.path.getsize(zip_path)} bytes)")

if __name__ == "__main__":
    package()
