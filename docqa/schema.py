"""Core data types shared by every stage of the pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Block:
    """A paragraph-like text block extracted from a PDF page."""

    text: str
    page: int  # 1-based
    is_heading: bool = False


@dataclass
class Document:
    doc_id: str  # file stem, e.g. "01_leave_policy"
    title: str
    source: str  # file name
    blocks: list[Block]
    text: str = ""  # blocks joined by "\n\n"
    block_offsets: list[tuple[int, int]] = field(default_factory=list)  # (start, end) per block

    def page_at(self, char_offset: int) -> int:
        for (start, end), block in zip(self.block_offsets, self.blocks):
            if char_offset < end + 2:
                return block.page
        return self.blocks[-1].page if self.blocks else 1

    def pages_between(self, start: int, end: int) -> list[int]:
        pages = {
            b.page
            for (bs, be), b in zip(self.block_offsets, self.blocks)
            if be > start and bs < end
        }
        return sorted(pages) or [self.page_at(start)]


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    source: str
    section: str
    text: str  # the exact passage from the document (what we cite)
    start: int  # char offsets into Document.text
    end: int
    pages: list[int]
    strategy: str

    @property
    def embed_text(self) -> str:
        """Text used for embedding / BM25: passage plus a contextual header."""
        header = f"{self.title}"
        if self.section:
            header += f" > {self.section}"
        return f"{header}\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    rank: int = 0
    scores: dict[str, float] = field(default_factory=dict)  # per-retriever scores, for debugging


@dataclass
class Citation:
    number: int  # the [n] marker used in the answer
    chunk_id: str
    doc_id: str
    title: str
    source: str
    section: str
    pages: list[int]
    quote: str  # exact sentence(s) from the passage that support the claim
    quote_start: int  # char offsets of the quote in the source document (-1 if not located)
    quote_end: int
    passage: str  # full retrieved passage


@dataclass
class Answer:
    question: str
    answer: str
    citations: list[Citation]
    contexts: list[ScoredChunk]
    abstained: bool = False
    model: str = ""
    latency_ms: dict[str, float] = field(default_factory=dict)
