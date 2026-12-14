"""Build a single Word report from the Markdown chapters (01..05) and figures."""
import os
import re

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
CHAPTERS = ["01_Paper_Study_and_Critical_Analysis.md", "02_Literature_Review.md",
            "03_Methodology_and_Novelty.md", "04_Implementation_and_Experimental_Setup.md",
            "05_Experiments_and_Results.md"]


def add_inline(par, text):
    for part in re.split(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)", text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            par.add_run(part[2:-2]).bold = True
        elif part.startswith("`") and part.endswith("`"):
            r = par.add_run(part[1:-1])
            r.font.name = "Consolas"
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            par.add_run(part[1:-1]).italic = True
        else:
            par.add_run(re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", part))


def convert(md_path, doc):
    base = os.path.dirname(md_path)
    lines = open(md_path, encoding="utf-8").read().splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("```"):
            i += 1
            block = []
            while i < len(lines) and not lines[i].startswith("```"):
                block.append(lines[i])
                i += 1
            p = doc.add_paragraph()
            r = p.add_run("\n".join(block))
            r.font.name, r.font.size = "Consolas", Pt(8)
        elif ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                if not re.match(r"^\|[\s\-:|]+\|$", lines[i]):
                    rows.append([c.strip() for c in lines[i].strip("|").split("|")])
                i += 1
            ncol = max(len(r) for r in rows)
            t = doc.add_table(rows=len(rows), cols=ncol)
            t.style = "Light Grid Accent 1"
            for a, row in enumerate(rows):
                for b, cell in enumerate(row):
                    par = t.cell(a, b).paragraphs[0]
                    add_inline(par, cell)
                    for run in par.runs:
                        run.font.size = Pt(8)
                        if a == 0:
                            run.bold = True
            doc.add_paragraph()
            continue
        elif m := re.match(r"^!\[([^\]]*)\]\(([^)]+)\)", ln):
            path = os.path.normpath(os.path.join(base, m.group(2)))
            if os.path.exists(path):
                doc.add_picture(path, width=Inches(6.3))
                cap = doc.add_paragraph(m.group(1))
                cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cap.runs[0].italic = True
        elif m := re.match(r"^(#{1,4})\s+(.*)", ln):
            doc.add_heading(re.sub(r"[*`]", "", m.group(2)), level=min(len(m.group(1)), 4))
        elif re.match(r"^\s*[\*\-]\s+", ln):
            add_inline(doc.add_paragraph(style="List Bullet"), re.sub(r"^\s*[\*\-]\s+", "", ln))
        elif re.match(r"^\s*\d+\.\s+", ln):
            add_inline(doc.add_paragraph(style="List Number"), re.sub(r"^\s*\d+\.\s+", "", ln))
        elif ln.startswith(">"):
            p = doc.add_paragraph()
            add_inline(p, ln.lstrip("> "))
            for r in p.runs:
                r.italic = True
        elif ln.strip() in ("---", ""):
            pass
        else:
            add_inline(doc.add_paragraph(), ln)
        i += 1


def main():
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name, st.font.size = "Calibri", Pt(10.5)
    t = doc.add_heading("Knowledge-Infused Privacy-Preserving Synthetic Data Generation:\n"
                        "Reproduction of KIPPS and the KIPPS+ Extension", 0)
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("M.S. Research Project Report").alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()
    for ch in CHAPTERS:
        p = os.path.join(HERE, ch)
        if os.path.exists(p):
            convert(p, doc)
            doc.add_page_break()
    out = os.path.join(HERE, "KIPPS_Research_Report.docx")
    doc.save(out)
    print("saved", out)


if __name__ == "__main__":
    main()
