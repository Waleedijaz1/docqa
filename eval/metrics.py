"""Retrieval metrics computed against gold evidence *spans* (not gold chunk IDs).

Each eval question lists one or more evidence sentences copied verbatim from the
source documents. We locate those sentences in the parsed document text, giving
a character span. A retrieved chunk "covers" an evidence span when it contains
at least ``MIN_COVERAGE`` of it. Because this is defined on characters, the same
gold labels work for every chunking strategy, which makes the comparison fair.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from docqa.schema import Chunk, Document

MIN_COVERAGE = 0.5
KS = (1, 3, 5, 10)


@dataclass
class EvidenceSpan:
    doc_id: str
    start: int
    end: int


def load_dataset(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def locate_evidence(item: dict, docs: dict[str, Document]) -> list[EvidenceSpan]:
    spans = []
    for ev in item["evidence"]:
        doc = docs[ev["doc_id"]]
        pattern = r"\s+".join(re.escape(t) for t in ev["text"].split())
        m = re.search(pattern, doc.text)
        if not m:
            raise ValueError(f"[{item['id']}] evidence not found in {ev['doc_id']}: {ev['text'][:80]!r}")
        spans.append(EvidenceSpan(ev["doc_id"], m.start(), m.end()))
    return spans


def covers(chunk: Chunk, span: EvidenceSpan) -> bool:
    if chunk.doc_id != span.doc_id:
        return False
    overlap = min(chunk.end, span.end) - max(chunk.start, span.start)
    return overlap >= MIN_COVERAGE * (span.end - span.start)


def retrieval_scores(retrieved: list[Chunk], spans: list[EvidenceSpan], ks=KS) -> dict[str, float]:
    """recall@k = share of evidence spans covered by the top-k chunks; MRR on the first relevant chunk."""
    out: dict[str, float] = {}
    for k in ks:
        top = retrieved[:k]
        covered = sum(any(covers(c, s) for c in top) for s in spans)
        out[f"recall@{k}"] = covered / len(spans)
        out[f"hit@{k}"] = float(covered == len(spans))
    rr = 0.0
    for rank, c in enumerate(retrieved, start=1):
        if any(covers(c, s) for s in spans):
            rr = 1.0 / rank
            break
    out["mrr"] = rr
    return out


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
