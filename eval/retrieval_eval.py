"""Retrieval evaluation: every chunking strategy x every retrieval mode. No LLM calls, no cost.

Usage:
    python -m docqa.ingest --strategy all     # once
    python -m eval.retrieval_eval
"""

from __future__ import annotations

import argparse
import json
import time

from docqa.config import get_settings
from docqa.ingest import load_documents
from docqa.retriever import MODES, Retriever
from docqa.vectorstore import make_client
from eval.metrics import KS, load_dataset, locate_evidence, mean, retrieval_scores
from eval.report import RESULTS, ROOT, md_table, pct, update_readme

STRATEGIES = ("fixed", "recursive", "section")


def run(strategies=STRATEGIES, modes=MODES, dataset=ROOT / "eval" / "qa_dataset.jsonl") -> list[dict]:
    settings = get_settings()
    docs = load_documents(settings)
    items = [q for q in load_dataset(dataset) if q["evidence"]]  # answerable questions only
    gold = {q["id"]: locate_evidence(q, docs) for q in items}
    client = make_client(settings)

    results = []
    for strategy in strategies:
        retriever = Retriever(settings, strategy=strategy, client=client)
        for mode in modes:
            retriever.retrieve("warm up", mode=mode, k=1)  # load models outside the timed loop
            t0 = time.perf_counter()
            per_q = []
            for q in items:
                hits = retriever.retrieve(q["question"], mode=mode, k=max(KS))
                scores = retrieval_scores([h.chunk for h in hits], gold[q["id"]])
                # How much text the LLM would have to read at k=5 (a proxy for cost and noise).
                scores["context_words@5"] = sum(len(h.chunk.text.split()) for h in hits[:5])
                per_q.append(scores)
            elapsed = (time.perf_counter() - t0) / len(items) * 1000
            row = {
                "strategy": strategy,
                "mode": mode,
                "n_chunks": len(retriever.chunks),
                "n_questions": len(items),
                "ms_per_query": round(elapsed, 1),
                **{key: mean([p[key] for p in per_q]) for key in per_q[0]},
            }
            results.append(row)
            print(
                f"{strategy:>9} | {mode:>13} | R@1 {pct(row['recall@1']):>6} | R@3 {pct(row['recall@3']):>6} "
                f"| R@5 {pct(row['recall@5']):>6} | R@10 {pct(row['recall@10']):>6} | MRR {row['mrr']:.3f} "
                f"| {elapsed:.0f} ms/q"
            )
    return results


def write(results: list[dict]) -> str:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "retrieval_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    rows = [
        [
            r["strategy"],
            r["mode"],
            str(r["n_chunks"]),
            pct(r["recall@1"]),
            pct(r["recall@3"]),
            pct(r["recall@5"]),
            pct(r["recall@10"]),
            f"{r['mrr']:.3f}",
            f"{r['context_words@5']:.0f}",
            f"{r['ms_per_query']:.0f}",
        ]
        for r in results
    ]
    table = md_table(
        ["Chunking", "Retrieval", "Chunks", "Recall@1", "Recall@3", "Recall@5", "Recall@10", "MRR",
         "Words in top-5", "ms/query"],
        rows,
    )
    (RESULTS / "retrieval_table.md").write_text(table + "\n", encoding="utf-8")
    return table


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategies", nargs="+", default=list(STRATEGIES))
    parser.add_argument("--modes", nargs="+", default=list(MODES))
    parser.add_argument("--no-readme", action="store_true")
    args = parser.parse_args()
    table = write(run(args.strategies, args.modes))
    print("\n" + table)
    if not args.no_readme:
        update_readme("RETRIEVAL_RESULTS", table)


if __name__ == "__main__":
    main()
