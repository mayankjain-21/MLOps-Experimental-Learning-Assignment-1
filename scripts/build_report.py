"""Convert docs/REPORT.md into docs/MLOps_Assignment_Report.docx.

Supports the Markdown subset used in the report: headings, paragraphs with
**bold**/_italic_/`code`, bullet/numbered lists, tables, images, code blocks,
block quotes and horizontal rules.

Usage:
    python scripts/build_report.py
"""
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

DOCS = Path(__file__).resolve().parents[1] / "docs"
SRC = DOCS / "REPORT.md"
OUT = DOCS / "MLOps_Assignment_Report.docx"
INLINE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|_[^_]+_)")


def add_inline(paragraph, text):
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**"):
            paragraph.add_run(part[2:-2]).bold = True
        elif part.startswith("`"):
            run = paragraph.add_run(part[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(9.5)
        elif part.startswith("_") and part.endswith("_") and len(part) > 2:
            paragraph.add_run(part[1:-1]).italic = True
        else:
            paragraph.add_run(part)


def add_table(doc, rows):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    cells = [r for r in cells if not all(re.fullmatch(r":?-+:?", c) for c in r)]
    table = doc.add_table(rows=len(cells), cols=len(cells[0]))
    table.style = "Light Grid Accent 1"
    for i, row in enumerate(cells):
        for j, value in enumerate(row[:len(cells[0])]):
            cell = table.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            add_inline(p, value)
            for run in p.runs:
                run.font.size = Pt(8.5)
                run.bold = run.bold or i == 0
    doc.add_paragraph()


def build():
    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(11)
    lines = SRC.read_text().splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("```"):
            block = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(lines[i])
                i += 1
            p = doc.add_paragraph()
            run = p.add_run("\n".join(block))
            run.font.name = "Consolas"
            run.font.size = Pt(9)
        elif stripped.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i])
                i += 1
            add_table(doc, rows)
            continue
        elif m := re.match(r"!\[(.*?)\]\((.*?)\)", stripped):
            img = (DOCS / m.group(2)).resolve()
            if img.exists():
                doc.add_picture(str(img), width=Inches(6 if "architecture" in img.name else 5))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif m := re.match(r"^(#{1,6})\s+(.*)", stripped):
            level = len(m.group(1))
            if level == 1:
                doc.add_heading(m.group(2), 0)
            else:
                doc.add_heading(m.group(2), level - 1)
        elif stripped == "---":
            pass
        elif stripped.startswith(">"):
            p = doc.add_paragraph()
            add_inline(p, stripped.lstrip("> "))
            for run in p.runs:
                run.font.color.rgb = RGBColor(0xC0, 0x39, 0x2B)
        elif re.match(r"^[-*]\s+", stripped):
            add_inline(doc.add_paragraph(style="List Bullet"), re.sub(r"^[-*]\s+", "", stripped))
        elif re.match(r"^\d+\.\s+", stripped):
            add_inline(doc.add_paragraph(style="List Number"),
                       re.sub(r"^\d+\.\s+", "", stripped))
        elif stripped.startswith("*") and stripped.endswith("*") and stripped.startswith("*Fig"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(stripped.strip("*"))
            r.italic = True
            r.font.size = Pt(9)
        elif stripped:
            add_inline(doc.add_paragraph(), stripped)
        i += 1
    doc.save(OUT)
    print("saved", OUT)


if __name__ == "__main__":
    build()
