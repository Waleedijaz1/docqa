"""Extractive answering: a no-LLM fallback that needs no API key.

The retrieved passages are split into sentences, each (question, sentence) pair
is scored with the local cross-encoder, and the best sentences are returned as
the answer, each one quoted verbatim with its passage, page and character span.
If even the best sentence scores below a threshold, the system abstains.

This is less fluent than an LLM answer, but it can never state anything that
isn't in the documents: every word of the answer is a quote.
"""

from __future__ import annotations

import re

from docqa.models import Reranker
from docqa.schema import Citation, Document, ScoredChunk

ABSTAIN = "I couldn't find the answer to this in the provided documents."

_SPLIT = re.compile(r"(?<=[.!?;])\s+(?=[A-Z(\-])|\n\n")

# Cross-encoder logit below which we treat the best sentence as "not an answer".
# ms-marco-MiniLM scores relevant pairs well above 0 and unrelated pairs near -10.
# Calibrated on the eval set (python -m eval.extractive_eval). The small reranker's
# answerable/unanswerable score ranges overlap, so this leans towards answering:
# a wrong extractive answer is still a visible verbatim quote, never an invention.
MIN_SCORE = -7.0
# A second sentence is included only if it scores nearly as well as the best one.
SECOND_SENTENCE_MARGIN = 2.5


_BULLET = re.compile(r"\s*(?:[-*\u2022\u2013\u25aa\u25cf]|\d+[.)]|[a-z][.)])\s+")


def _sentences(text: str) -> list[tuple[int, int, bool]]:
    """Sentence spans as (start, end, is_list_item). List markers like "- " are left out of the span."""
    spans, cursor = [], 0
    for m in _SPLIT.finditer(text):
        spans.append((cursor, m.start()))
        cursor = m.end()
    spans.append((cursor, len(text)))
    out = []
    for s, e in spans:
        bullet = _BULLET.match(text, s)
        if bullet and bullet.end() < e:
            s = bullet.end()
        # Skip headings and fragments: real policy sentences (and list items) have at least 6 words.
        if len(text[s:e].split()) >= 6:
            out.append((s, e, bool(bullet)))
    return out


def extractive_answer(
    question: str,
    contexts: list[ScoredChunk],
    reranker: Reranker,
    docs: dict[str, Document] | None = None,
) -> tuple[str, list[Citation], bool, str]:
    candidates = []  # (passage_number, chunk, start, end)
    for n, sc in enumerate(contexts, start=1):
        for s, e, is_item in _sentences(sc.chunk.text):
            candidates.append((n, sc.chunk, s, e, is_item))
    if not candidates:
        return ABSTAIN, [], True, "extractive"

    # Score each sentence with its document title and section heading, so a sentence like
    # "No more than 15 of those days may be consecutive." still knows it is about working abroad.
    scores = reranker.score(question, [f"{c.title} > {c.section}: {c.text[s:e]}" for _, c, s, e, _ in candidates])
    ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
    best_score = ranked[0][0]
    if best_score < MIN_SCORE:
        return ABSTAIN, [], True, "extractive"

    chosen = [ranked[0]]
    if len(ranked) > 1 and ranked[1][0] >= best_score - SECOND_SENTENCE_MARGIN:
        (_, (_, c1, *_, item1)), (_, (_, c2, *_, item2)) = ranked[0], ranked[1]
        # Two items of the same list (e.g. "Grades G4 to G6: 2 months" and "Grades G7 to G9: 3 months")
        # are alternatives, not a two-part answer: keep only the best one.
        if not (item1 and item2 and c1.chunk_id == c2.chunk_id):
            chosen.append(ranked[1])
    # Present the chosen sentences in document order so they read naturally.
    chosen.sort(key=lambda x: (x[1][1].doc_id, x[1][1].start + x[1][2]))

    parts, citations = [], []
    for _, (n, chunk, s, e, _) in chosen:
        quote = chunk.text[s:e].strip()
        q_start, q_end = chunk.start + s, chunk.start + e
        pages = docs[chunk.doc_id].pages_between(q_start, q_end) if docs and chunk.doc_id in docs else chunk.pages
        parts.append(f"{quote} [{n}]")
        citations.append(
            Citation(
                number=n,
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                title=chunk.title,
                source=chunk.source,
                section=chunk.section,
                pages=pages,
                quote=quote,
                quote_start=q_start,
                quote_end=q_end,
                passage=chunk.text,
            )
        )
    return " ".join(parts), citations, False, "extractive (no LLM)"
