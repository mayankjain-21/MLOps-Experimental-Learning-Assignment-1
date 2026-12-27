"""Convert docs/REPORT.md into docs/MLOps_Assignment_Report.docx.

Supports the Markdown subset used in the report: headings, paragraphs with
**bold**/_italic_/`code`, bullet/numbered lists, tables, images, code blocks,
block quotes and horizontal rules.

Usage:
    python scripts/build_report.py          # DOCX
    python scripts/build_report.py --pdf    # DOCX + PDF (macOS, uses Microsoft Word)
"""
import re
import subprocess
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ROW_HEIGHT_RULE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SRC = DOCS / "REPORT.md"
OUT = DOCS / "MLOps_Assignment_Report.docx"
INLINE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|_[^_]+_)")
SHOT_WIDTH = 5.0  # inches; screenshots are ~16:9, so ~3.1 in tall
IMAGE = re.compile(r"!\[(.*?)\]\((.*?)\)")
SHOT = re.compile(r"📸 \*\*(S\d+) – (.+?)\*\* \| file: (\S+) \| show: (.+)")


def add_screenshot(doc, sid, title, rel_path, show):
    """Insert the screenshot if it exists, otherwise a labelled placeholder box."""
    path = ROOT / rel_path
    if path.exists():
        doc.add_picture(str(path), width=Inches(SHOT_WIDTH))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    else:
        table = doc.add_table(rows=1, cols=1)
        table.style = "Table Grid"
        row = table.rows[0]
        row.height = Inches(SHOT_WIDTH * 0.55)
        row.height_rule = WD_ROW_HEIGHT_RULE.AT_LEAST
        cell = row.cells[0]
        shading = OxmlElement("w:shd")
        shading.set(qn("w:val"), "clear")
        shading.set(qn("w:fill"), "F2F2F2")
        cell._tc.get_or_add_tcPr().append(shading)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(f"\n[ SCREENSHOT {sid} PLACEHOLDER ]\n")
        r.bold = True
        r.font.size = Pt(12)
        r.font.color.rgb = RGBColor(0xC0, 0x39, 0x2B)
        for label, text in (("Save as: ", rel_path), ("Show: ", show)):
            q = cell.add_paragraph()
            q.alignment = WD_ALIGN_PARAGRAPH.CENTER
            q.add_run(label).bold = True
            run = q.add_run(text)
            run.font.size = Pt(9.5)
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run(f"Screenshot {sid} – {title}")
    r.italic = True
    r.font.size = Pt(9)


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
    for section in doc.sections:
        section.top_margin = section.bottom_margin = Inches(0.7)
        section.left_margin = section.right_margin = Inches(0.75)
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10)
    doc.styles["Normal"].paragraph_format.space_after = Pt(3)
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
        elif stripped.startswith("!["):
            images = [(DOCS / src).resolve() for _, src in IMAGE.findall(stripped)]
            images = [img for img in images if img.exists()]
            if images:
                if len(images) > 1:
                    width = 6.9 / len(images) - 0.05
                else:
                    width = 5.0 if "architecture" in images[0].name else 5.8
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for img in images:
                    p.add_run().add_picture(str(img), width=Inches(width))
        elif m := SHOT.search(stripped):
            add_screenshot(doc, *m.groups())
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
        elif stripped.startswith("*Fig") and stripped.endswith("*"):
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


def export_pdf() -> None:
    pdf = OUT.with_suffix(".pdf")
    script = f'''
tell application "Microsoft Word"
  open (POSIX file "{OUT}")
  set theDoc to active document
  save as theDoc file name "{pdf}" file format format PDF
  set n to (compute statistics theDoc statistic statistic pages)
  close theDoc saving no
end tell
return n'''
    pages = subprocess.run(["osascript", "-e", script], capture_output=True, text=True,
                           check=True, timeout=180).stdout.strip()
    print(f"saved {pdf} ({pages} pages)")


if __name__ == "__main__":
    build()
    if "--pdf" in sys.argv:
        export_pdf()
