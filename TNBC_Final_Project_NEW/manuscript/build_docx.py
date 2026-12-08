"""Build editable Word files from the manuscript markdown.

The converter intentionally supports only the markdown constructs used in this
project: headings, paragraphs, bullet/numbered lists, fenced code and tables.
"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parent


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    fld_char1 = OxmlElement("w:fldChar")
    fld_char1.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = "PAGE"
    fld_char2 = OxmlElement("w:fldChar")
    fld_char2.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char1)
    run._r.append(instr_text)
    run._r.append(fld_char2)


def clean_inline(text: str) -> str:
    text = text.replace("\\*", "*")
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"\*(.*?)\*", r"\1", text)
    text = re.sub(r"`(.*?)`", r"\1", text)
    text = re.sub(r"\^(\d+(?:[–-]\d+)?(?:,\d+)*)\^", r"\1", text)
    return text


def add_rich_text(paragraph, text: str) -> None:
    """Apply basic bold, italic and code formatting used by the manuscript."""
    token_re = re.compile(r"(\*\*.*?\*\*|\*.*?\*|`.*?`|\^[^^]+\^)")
    pos = 0
    for match in token_re.finditer(text):
        if match.start() > pos:
            paragraph.add_run(text[pos : match.start()])
        token = match.group(0)
        if token.startswith("**"):
            run = paragraph.add_run(token[2:-2])
            run.bold = True
        elif token.startswith("*"):
            run = paragraph.add_run(token[1:-1])
            run.italic = True
        elif token.startswith("`"):
            run = paragraph.add_run(token[1:-1])
            run.font.name = "Courier New"
            run.font.size = Pt(9)
        elif token.startswith("^"):
            run = paragraph.add_run(token[1:-1])
            run.font.superscript = True
        pos = match.end()
    if pos < len(text):
        paragraph.add_run(text[pos:])


def configure_document(doc: Document) -> None:
    section = doc.sections[0]
    section.top_margin = Inches(0.85)
    section.bottom_margin = Inches(0.85)
    section.left_margin = Inches(0.9)
    section.right_margin = Inches(0.9)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal.paragraph_format.line_spacing = 1.35
    normal.paragraph_format.space_after = Pt(6)

    for style_name, size in (("Title", 18), ("Heading 1", 14), ("Heading 2", 12)):
        style = doc.styles[style_name]
        style.font.name = "Arial"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = None

    add_page_number(section.footer.paragraphs[0])


def parse_table(lines: list[str]) -> list[list[str]]:
    rows = []
    for line in lines:
        cells = [clean_inline(x.strip()) for x in line.strip().strip("|").split("|")]
        rows.append(cells)
    if len(rows) > 1 and all(re.fullmatch(r":?-{3,}:?", x.replace(" ", "")) for x in rows[1]):
        rows.pop(1)
    return rows


def add_table(doc: Document, rows: list[list[str]]) -> None:
    if not rows:
        return
    width = max(len(row) for row in rows)
    table = doc.add_table(rows=len(rows), cols=width)
    table.style = "Table Grid"
    table.autofit = True
    for i, row in enumerate(rows):
        for j in range(width):
            value = row[j] if j < len(row) else ""
            cell = table.cell(i, j)
            cell.text = value
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(0)
                for run in paragraph.runs:
                    run.font.name = "Arial"
                    run.font.size = Pt(8.5)
                    if i == 0:
                        run.bold = True
            if i == 0:
                set_cell_shading(cell, "E4E7EC")
    doc.add_paragraph()


def markdown_to_docx(source: Path, target: Path) -> None:
    lines = source.read_text(encoding="utf-8").splitlines()
    doc = Document()
    configure_document(doc)

    i = 0
    in_code = False
    code_lines: list[str] = []
    paragraph_lines: list[str] = []

    def flush_paragraph() -> None:
        nonlocal paragraph_lines
        if paragraph_lines:
            p = doc.add_paragraph()
            add_rich_text(p, " ".join(x.strip() for x in paragraph_lines))
            paragraph_lines = []

    while i < len(lines):
        line = lines[i]

        if line.startswith("```"):
            flush_paragraph()
            if in_code:
                p = doc.add_paragraph()
                p.style = doc.styles["No Spacing"]
                run = p.add_run("\n".join(code_lines))
                run.font.name = "Courier New"
                run.font.size = Pt(8.5)
                code_lines = []
                in_code = False
            else:
                in_code = True
            i += 1
            continue

        if in_code:
            code_lines.append(line)
            i += 1
            continue

        if line.startswith("|"):
            flush_paragraph()
            table_lines = []
            while i < len(lines) and lines[i].startswith("|"):
                table_lines.append(lines[i])
                i += 1
            add_table(doc, parse_table(table_lines))
            continue

        if not line.strip():
            flush_paragraph()
            i += 1
            continue

        if line.startswith("# "):
            flush_paragraph()
            p = doc.add_paragraph(style="Title")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_rich_text(p, line[2:].strip())
        elif line.startswith("## "):
            flush_paragraph()
            heading = line[3:].strip()
            if heading == "References":
                doc.add_page_break()
            doc.add_heading(clean_inline(heading), level=1)
        elif line.startswith("### "):
            flush_paragraph()
            doc.add_heading(clean_inline(line[4:].strip()), level=2)
        elif line.startswith("- "):
            flush_paragraph()
            p = doc.add_paragraph(style="List Bullet")
            add_rich_text(p, line[2:].strip())
        elif re.match(r"^\d+\.\s", line):
            flush_paragraph()
            p = doc.add_paragraph(style="List Number")
            add_rich_text(p, re.sub(r"^\d+\.\s+", "", line))
        else:
            paragraph_lines.append(line)
        i += 1

    flush_paragraph()
    doc.save(target)


if __name__ == "__main__":
    markdown_to_docx(
        ROOT / "TNBC_agentic_AI_manuscript.md",
        ROOT / "TNBC_agentic_AI_manuscript.docx",
    )
    markdown_to_docx(
        ROOT / "SUPPLEMENTARY_INFORMATION.md",
        ROOT / "SUPPLEMENTARY_INFORMATION.docx",
    )
    print("Built manuscript Word files.")
