#!/usr/bin/env python3
import sys
import fitz

doc = fitz.open("phase1-report/main.pdf")
print("Total pages:", len(doc), flush=True)
for i, p in enumerate(doc):
    text = p.get_text()
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    first_line = lines[0] if lines else "[EMPTY PAGE]"
    last_line = lines[-1] if lines else ""
    heading = ""
    for l in lines[:5]:
        if any(k in l.lower() for k in ["chapter", "abstract", "acknowledgement", "contents", "list of", "abbreviations", "references", "certificate", "declaration", "fedagent"]):
            heading = l
            break
    print(f"Page {i+1:02d}: Heading=[{heading}] | First=[{first_line[:35]}] | Last=[{last_line[:30]}]", flush=True)
