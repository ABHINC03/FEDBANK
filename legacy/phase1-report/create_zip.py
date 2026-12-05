import os
import zipfile

root = "/home/abhin/mainproject/FEDBANK/phase1-report"
deliverables_dir = os.path.join(root, "deliverables")
os.makedirs(deliverables_dir, exist_ok=True)
zip_path = os.path.join(deliverables_dir, "phase1_source.zip")

files_to_zip = [
    "main.tex",
    "preamble.tex",
    "references.bib",
    "README.md",
    "FORMAT_NOTES.md",
    "REFERENCE_NOTES.md",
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
]

with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
    for rel_path in files_to_zip:
        abs_path = os.path.join(root, rel_path)
        if os.path.exists(abs_path):
            zipf.write(abs_path, rel_path)
            print(f"Added: {rel_path} ({os.path.getsize(abs_path)} bytes)")
        else:
            print(f"WARNING: File not found: {abs_path}")

print(f"\nSuccessfully created {zip_path} ({os.path.getsize(zip_path)} bytes)")
