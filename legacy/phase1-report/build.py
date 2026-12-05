#!/usr/bin/env python3
import os
import shutil
import subprocess
import sys

def build():
    root = os.path.dirname(os.path.abspath(__file__))
    win_build_dir = "/mnt/c/Users/Abhin/fedbank_report_build"
    win_cmd_dir = r"C:\Users\Abhin\fedbank_report_build"
    
    print(f"Preparing build directory at {win_build_dir}...")
    os.makedirs(win_build_dir, exist_ok=True)
    
    # Copy essential LaTeX source files
    for item in ["main.tex", "preamble.tex", "references.bib"]:
        src = os.path.join(root, item)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(win_build_dir, item))
            
    # Copy subdirectories
    for d in ["frontmatter", "chapters", "figures"]:
        src_dir = os.path.join(root, d)
        dst_dir = os.path.join(win_build_dir, d)
        if os.path.exists(src_dir):
            if os.path.exists(dst_dir):
                shutil.rmtree(dst_dir)
            shutil.copytree(src_dir, dst_dir)
            
    # Create a batch file to execute compilation cleanly
    bat_path = os.path.join(win_build_dir, "compile.bat")
    with open(bat_path, "w") as f:
        f.write("@echo off\n")
        f.write(f"cd /d {win_cmd_dir}\n")
        f.write("pdflatex -interaction=nonstopmode --enable-installer main.tex > run1.log 2>&1\n")
        f.write("bibtex main > bib.log 2>&1\n")
        f.write("pdflatex -interaction=nonstopmode --enable-installer main.tex > run2.log 2>&1\n")
        f.write("pdflatex -interaction=nonstopmode --enable-installer main.tex > run3.log 2>&1\n")
        
    print("Running LaTeX compiler passes via compile.bat...")
    res = subprocess.run(["cmd.exe", "/c", os.path.join(win_cmd_dir, "compile.bat")], cwd="/mnt/c/Users/Abhin")

    
    pdf_src = os.path.join(win_build_dir, "main.pdf")
    log_src = os.path.join(win_build_dir, "main.log")
    toc_src = os.path.join(win_build_dir, "main.toc")
    
    if os.path.exists(log_src):
        shutil.copy2(log_src, os.path.join(root, "main.log"))
    if os.path.exists(toc_src):
        shutil.copy2(toc_src, os.path.join(root, "main.toc"))
        
    if os.path.exists(pdf_src):
        pdf_dst = os.path.join(root, "main.pdf")
        shutil.copy2(pdf_src, pdf_dst)
        os.makedirs(os.path.join(root, "deliverables"), exist_ok=True)

        shutil.copy2(pdf_src, os.path.join(root, "deliverables", "main.pdf"))
        shutil.copy2(pdf_src, os.path.join(root, "deliverables", "FedAgent_Bank_Phase1_Formatted.pdf"))
        shutil.copy2(os.path.join(root, "main.tex"), os.path.join(root, "deliverables", "FedAgent_Bank_Phase1_Main.tex"))
        print(f"SUCCESS: Built main.pdf ({os.path.getsize(pdf_dst)} bytes)")

        
        # Check page count with zero-dependency binary parsing
        try:
            with open(pdf_dst, "rb") as f:
                pdf_data = f.read()
                import re
                pages = re.findall(rb"/Type\s*/Page\b", pdf_data)
                # Filter out /Pages
                pages_filtered = [p for p in pages if b"/Pages" not in p]
                print(f"TOTAL PAGE COUNT: {len(pages_filtered)} pages")
        except Exception as e:
            print(f"Could not check pages: {e}")

            
        # Check log for errors or ??
        if os.path.exists(log_src):
            with open(log_src, "r", errors="ignore") as lf:
                log_content = lf.read()
                undefined = [line for line in log_content.splitlines() if "undefined" in line.lower()]
                if undefined:
                    print(f"WARNING: Found {len(undefined)} undefined reference warnings:")
                    for u in undefined[:10]:
                        print("  ", u)
                else:
                    print("Clean build: zero undefined references/citations!")
    else:
        print("ERROR: Compilation failed to generate main.pdf.")
        if os.path.exists(log_src):
            with open(log_src, "r", errors="ignore") as lf:
                lines = lf.readlines()
                print("Tail of main.log:")
                for l in lines[-40:]:
                    print(l, end="")
        sys.exit(1)

if __name__ == "__main__":
    build()
