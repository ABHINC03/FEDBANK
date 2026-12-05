#!/usr/bin/env python3
import os
import shutil
import subprocess
import sys

def main():
    root = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.join(root, "figures", "src")
    pdf_dir = os.path.join(root, "figures", "pdf")
    os.makedirs(pdf_dir, exist_ok=True)
    
    win_temp_dir = "/mnt/c/Users/Abhin/fedbank_figures_build"
    win_cmd_dir = r"C:\Users\Abhin\fedbank_figures_build"
    os.makedirs(win_temp_dir, exist_ok=True)
    
    figures = ["fig3_2", "fig3_3", "fig3_4", "fig3_5", "fig3_6"]
    
    for fig in figures:
        tex_file = f"{fig}.tex"
        src_tex = os.path.join(src_dir, tex_file)
        if not os.path.exists(src_tex):
            print(f"Error: {src_tex} does not exist")
            continue
        shutil.copy2(src_tex, os.path.join(win_temp_dir, tex_file))
        
        cmd = f'cd /d "{win_cmd_dir}" && pdflatex -interaction=nonstopmode {tex_file}'
        bat_file = os.path.join(win_temp_dir, f"run_{fig}.bat")
        with open(bat_file, "w") as f:
            f.write("@echo off\n")
            f.write(f"cd /d {win_cmd_dir}\n")
            f.write(f"pdflatex -interaction=nonstopmode {tex_file}\n")
            
        print(f"Compiling {fig}...")
        res = subprocess.run(["cmd.exe", "/c", f"{win_cmd_dir}\\run_{fig}.bat"], cwd="/mnt/c/Users/Abhin", capture_output=True, text=True)
        out_pdf = os.path.join(win_temp_dir, f"{fig}.pdf")
        if os.path.exists(out_pdf):
            dst_pdf = os.path.join(pdf_dir, f"{fig}.pdf")
            shutil.copy2(out_pdf, dst_pdf)
            print(f"SUCCESS: Generated {dst_pdf} ({os.path.getsize(dst_pdf)} bytes)")
        else:
            print(f"FAILED to build {fig}.pdf")
            print("STDOUT tail:\n", res.stdout[-500:])

if __name__ == "__main__":
    main()
