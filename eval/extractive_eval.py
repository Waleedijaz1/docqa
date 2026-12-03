"""Evaluate the no-API-key extractive answer mode. Free: uses only local models.

For each answerable question we check whether the quoted answer sentences
cover a gold evidence sentence (evidence hit). For unanswerable questions we
check that the system abstains.

Usage:
    python -m eval.extractive_eval
"""

from __future__ import annotations

import argparse
import json

from docqa.config import get_settings
from docqa.extractive import extractive_answer
from docqa.ingest import load_documents
from docqa.models import Reranker
from docqa.retriever import Retriever
from eval.metrics import load_dataset, locate_evidence, mean
from eval.report import RESULTS, ROOT, md_table, pct, update_readme


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-readme", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    docs = load_documents(settings)
    retriever = Retriever(settings)
    reranker = Reranker(settings.reranker_model)
    questions = load_dataset(ROOT / "eval" / "qa_dataset.jsonl")

    ans_hits, ans_abstain, una_abstain = [], [], []
    for q in questions:
        contexts = retriever.retrieve(q["question"])
        _, citations, abstained, _ = extractive_answer(q["question"], contexts, reranker, docs)
        if not q["evidence"]:
            una_abstain.append(float(abstained))
            continue
        ans_abstain.append(float(abstained))
        spans = locate_evidence(q, docs)
        hit = any(
            c.doc_id == sp.doc_id and min(c.quote_end, sp.end) - max(c.quote_start, sp.start) > 0.3 * (sp.end - sp.start)
            for c in citations
            for sp in spans
        )
        ans_hits.append(float(hit))

    summary = {
        "strategy": retriever.strategy,
        "mode": settings.retrieval_mode,
        "n_answerable": len(ans_hits),
        "n_unanswerable": len(una_abstain),
        "evidence_hit_rate": mean(ans_hits),
        "false_abstention_rate": mean(ans_abstain),
        "abstention_accuracy": mean(una_abstain),
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "extractive_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    table = md_table(
        ["Answer mode", "Answer quotes the gold evidence", "False abstentions", "Abstention acc. (unanswerable)"],
        [[
            f"Extractive, no LLM ({summary['strategy']} + {summary['mode']})",
            pct(summary["evidence_hit_rate"]),
            pct(summary["false_abstention_rate"]),
            pct(summary["abstention_accuracy"]),
        ]],
    )
    table += f"\n\n_{len(ans_hits)} answerable + {len(una_abstain)} unanswerable questions; every answer is a verbatim quote._"
    (RESULTS / "extractive_table.md").write_text(table + "\n", encoding="utf-8")
    print(table)
    if not args.no_readme:
        update_readme("EXTRACTIVE_RESULTS", table)


if __name__ == "__main__":
    main()
