"""Render the Markdown policy sources in data/source_md/ into PDFs in data/pdfs/.

The sample corpus is a fictional company's HR handbook. Rendering to PDF (with
running headers/footers and page breaks) means the ingestion pipeline is tested
on the same kind of input it would see in the real world, not on clean text.

Usage:
    python scripts/build_corpus.py
"""

from __future__ import annotations

import re
from pathlib import Path

from fpdf import FPDF

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "source_md"
OUT = ROOT / "data" / "pdfs"

COMPANY = "Kestrel Grid Solutions (Pvt.) Ltd. - Employee Handbook"


class PolicyPDF(FPDF):
    def __init__(self, title: str) -> None:
        super().__init__(format="A4")
        self.doc_title = title
        self.set_margins(22, 25, 22)
        self.set_auto_page_break(auto=True, margin=22)

    def header(self) -> None:  # running header (noise the parser must strip)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120)
        self.set_y(10)
        self.cell(0, 5, COMPANY, align="L")
        self.set_x(self.l_margin)
        self.cell(0, 5, self.doc_title, align="R")
        self.ln(12)
        self.set_text_color(0)

    def footer(self) -> None:  # running footer (noise the parser must strip)
        self.set_y(-14)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120)
        self.cell(0, 5, f"Internal - Page {self.page_no()}", align="C")
        self.set_text_color(0)


def render(md_path: Path, pdf_path: Path) -> None:
    lines = md_path.read_text(encoding="utf-8").splitlines()
    title = lines[0].lstrip("# ").strip()
    pdf = PolicyPDF(title)
    pdf.set_title(title)
    pdf.set_author("Kestrel Grid Solutions - People Operations")
    pdf.add_page()

    for raw in lines:
        line = raw.rstrip()
        if not line:
            continue
        if line.startswith("# "):
            pdf.set_font("Helvetica", "B", 17)
            pdf.multi_cell(0, 9, line[2:].strip())
            pdf.ln(3)
        elif line.startswith("## "):
            pdf.ln(2)
            pdf.set_font("Helvetica", "B", 12)
            pdf.multi_cell(0, 7, line[3:].strip())
            pdf.ln(1)
        elif re.match(r"^- ", line):
            pdf.set_font("Helvetica", "", 10.5)
            pdf.set_x(pdf.l_margin + 5)
            pdf.multi_cell(0, 5.5, line)
            pdf.ln(1)
        else:
            pdf.set_font("Helvetica", "", 10.5)
            pdf.multi_cell(0, 5.5, line)
            pdf.ln(2.5)

    pdf.output(str(pdf_path))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for md in sorted(SRC.glob("*.md")):
        target = OUT / f"{md.stem}.pdf"
        render(md, target)
        print(f"wrote {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
