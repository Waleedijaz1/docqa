"""PDF parsing with layout awareness.

PyMuPDF gives us text *blocks* (≈ paragraphs) with font information, which lets us:
  * drop running headers / footers (by position and by repetition across pages),
  * detect section headings (bold + larger font) for structure-aware chunking,
  * keep a page number for every character, so citations can point to a page.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pymupdf

from docqa.schema import Block, Document

_WS = re.compile(r"\s+")
_PAGE_NUM = re.compile(r"\bpage\s+\d+\b", re.I)


def normalize_ws(text: str) -> str:
    return _WS.sub(" ", text).strip()


def _block_is_heading(block: dict) -> bool:
    spans = [s for line in block.get("lines", []) for s in line.get("spans", []) if s["text"].strip()]
    if not spans:
        return False
    bold = all(("Bold" in s["font"]) or (s["flags"] & 16) for s in spans)
    size = max(s["size"] for s in spans)
    words = sum(len(s["text"].split()) for s in spans)
    return bold and size >= 11.5 and words <= 14


def parse_pdf(path: str | Path, margin_ratio: float = 0.075) -> Document:
    path = Path(path)
    pdf = pymupdf.open(path)

    raw: list[Block] = []
    for page_index, page in enumerate(pdf):
        height = page.rect.height
        top, bottom = height * margin_ratio, height * (1 - margin_ratio)
        for block in page.get_text("dict")["blocks"]:
            if block.get("type", 0) != 0:  # skip images
                continue
            x0, y0, x1, y1 = block["bbox"]
            if y1 < top or y0 > bottom:  # running header / footer zone
                continue
            text = " ".join(
                "".join(span["text"] for span in line["spans"]) for line in block["lines"]
            )
            text = normalize_ws(text)
            if text:
                raw.append(Block(text=text, page=page_index + 1, is_heading=_block_is_heading(block)))

    # Second line of defence: remove lines repeated on most pages (headers that
    # slipped through the margin filter, e.g. in documents with odd layouts).
    if pdf.page_count >= 3:
        key = lambda t: _PAGE_NUM.sub("page #", t.lower())  # noqa: E731
        counts = Counter(key(b.text) for b in raw)
        raw = [b for b in raw if counts[key(b.text)] < max(3, pdf.page_count * 0.6)]

    title = (pdf.metadata or {}).get("title") or next(
        (b.text for b in raw if b.is_heading), path.stem
    )
    doc = Document(doc_id=path.stem, title=title, source=path.name, blocks=raw)

    # Build the canonical document text and remember where each block lives.
    parts, offsets, cursor = [], [], 0
    for b in raw:
        parts.append(b.text)
        offsets.append((cursor, cursor + len(b.text)))
        cursor += len(b.text) + 2  # account for the "\n\n" separator
    doc.text = "\n\n".join(parts)
    doc.block_offsets = offsets
    return doc


def parse_directory(pdf_dir: str | Path) -> list[Document]:
    paths = sorted(Path(pdf_dir).glob("*.pdf"))
    if not paths:
        raise FileNotFoundError(f"No PDFs found in {pdf_dir}. Run `python scripts/build_corpus.py`.")
    return [parse_pdf(p) for p in paths]
