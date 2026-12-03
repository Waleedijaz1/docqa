"""Three chunking strategies, compared in the evaluation.

* ``fixed``     - sliding window of N words with overlap. Ignores all structure.
                  The classic "naive RAG" baseline.
* ``recursive`` - packs whole paragraphs (falling back to sentences for long
                  paragraphs) up to N words. Never cuts a sentence in half, but
                  happily merges the end of one section with the next.
* ``section``   - structure-aware. One chunk per document section (detected
                  from bold headings in the PDF). Long sections are split
                  recursively, and every chunk carries a "Title > Section"
                  header so the embedding knows what the passage is about.

Every chunk stores character offsets into ``Document.text`` so a citation can
point back to the exact passage and page.
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Callable

from docqa.schema import Chunk, Document

_WORD = re.compile(r"\S+")
_SENT_END = re.compile(r"(?<=[.!?;:])\s+(?=[A-Z(\-])")

Span = tuple[int, int]  # (start, end) char offsets in Document.text


def _n_words(text: str) -> int:
    return len(text.split())


def _section_index(doc: Document) -> tuple[list[int], list[str]]:
    """Offsets where each section starts, and the section names (headings)."""
    starts, names = [0], [""]
    for i, ((start, _), block) in enumerate(zip(doc.block_offsets, doc.blocks)):
        if block.is_heading and i > 0:  # the first heading is the document title
            starts.append(start)
            names.append(block.text)
    return starts, names


def _section_at(starts: list[int], names: list[str], offset: int) -> str:
    return names[bisect.bisect_right(starts, offset) - 1]


def _make_chunk(doc: Document, span: Span, section: str, strategy: str, i: int) -> Chunk:
    start, end = span
    return Chunk(
        chunk_id=f"{doc.doc_id}:{strategy}:{i}",
        doc_id=doc.doc_id,
        title=doc.title,
        source=doc.source,
        section=section,
        text=doc.text[start:end],
        start=start,
        end=end,
        pages=doc.pages_between(start, end),
        strategy=strategy,
    )


# ---------------------------------------------------------------------------
# 1. Fixed-size sliding window
# ---------------------------------------------------------------------------
def chunk_fixed(doc: Document, size: int = 180, overlap: int = 40) -> list[Chunk]:
    words = [m.span() for m in _WORD.finditer(doc.text)]
    starts, names = _section_index(doc)
    stride = max(1, size - overlap)
    chunks: list[Chunk] = []
    for i, w0 in enumerate(range(0, len(words), stride)):
        window = words[w0 : w0 + size]
        span = (window[0][0], window[-1][1])
        chunks.append(_make_chunk(doc, span, _section_at(starts, names, span[0]), "fixed", i))
        if w0 + size >= len(words):
            break
    return chunks


# ---------------------------------------------------------------------------
# 2. Recursive (paragraph -> sentence) packing
# ---------------------------------------------------------------------------
def _split_sentences(text: str, base: int) -> list[Span]:
    spans, cursor = [], 0
    for m in _SENT_END.finditer(text):
        spans.append((base + cursor, base + m.start()))
        cursor = m.end()
    spans.append((base + cursor, base + len(text)))
    return [s for s in spans if s[1] > s[0]]


def _units(doc: Document, block_ids: list[int], max_words: int) -> list[Span]:
    """Paragraph spans; paragraphs longer than max_words become sentence spans."""
    units: list[Span] = []
    for bi in block_ids:
        start, end = doc.block_offsets[bi]
        text = doc.text[start:end]
        if _n_words(text) > max_words:
            units.extend(_split_sentences(text, start))
        else:
            units.append((start, end))
    return units


def _pack(doc: Document, units: list[Span], max_words: int) -> list[Span]:
    packed: list[Span] = []
    cur: Span | None = None
    cur_words = 0
    for span in units:
        n = _n_words(doc.text[span[0] : span[1]])
        if cur is not None and cur_words + n > max_words:
            packed.append(cur)
            cur, cur_words = None, 0
        cur = span if cur is None else (cur[0], span[1])
        cur_words += n
    if cur is not None:
        packed.append(cur)
    return packed


def chunk_recursive(doc: Document, size: int = 180) -> list[Chunk]:
    starts, names = _section_index(doc)
    units = _units(doc, list(range(len(doc.blocks))), size)
    return [
        _make_chunk(doc, span, _section_at(starts, names, span[0]), "recursive", i)
        for i, span in enumerate(_pack(doc, units, size))
    ]


# ---------------------------------------------------------------------------
# 3. Section-aware
# ---------------------------------------------------------------------------
def chunk_by_section(doc: Document, max_words: int = 260, size: int = 180) -> list[Chunk]:
    # Group block indices by section.
    groups: list[tuple[str, list[int]]] = [("", [])]
    for i, block in enumerate(doc.blocks):
        if block.is_heading and i > 0:
            groups.append((block.text, [i]))
        else:
            groups[-1][1].append(i)

    chunks: list[Chunk] = []
    for section, ids in groups:
        if not ids:
            continue
        span = (doc.block_offsets[ids[0]][0], doc.block_offsets[ids[-1]][1])
        if _n_words(doc.text[span[0] : span[1]]) <= max_words:
            chunks.append(_make_chunk(doc, span, section, "section", len(chunks)))
            continue
        # Too long: split the section body recursively; the header is kept via
        # Chunk.embed_text, so every piece still "knows" its section.
        for sub in _pack(doc, _units(doc, ids, size), size):
            chunks.append(_make_chunk(doc, sub, section, "section", len(chunks)))
    return chunks


STRATEGIES: dict[str, Callable[..., list[Chunk]]] = {
    "fixed": chunk_fixed,
    "recursive": chunk_recursive,
    "section": chunk_by_section,
}


def chunk_documents(
    docs: list[Document],
    strategy: str,
    size: int = 180,
    overlap: int = 40,
    section_max_words: int = 260,
) -> list[Chunk]:
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown chunking strategy {strategy!r}; choose from {list(STRATEGIES)}")
    out: list[Chunk] = []
    for doc in docs:
        if strategy == "fixed":
            out.extend(chunk_fixed(doc, size=size, overlap=overlap))
        elif strategy == "recursive":
            out.extend(chunk_recursive(doc, size=size))
        else:
            out.extend(chunk_by_section(doc, max_words=section_max_words, size=size))
    return out
