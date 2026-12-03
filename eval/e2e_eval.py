"""End-to-end evaluation: retrieval + generation + LLM-as-judge.

Compares pipeline configurations on the same question set and reports:
  retrieval recall@k, faithfulness, answer correctness, citation verification
  rate (quotes found verbatim in the source) and abstention accuracy on
  unanswerable questions.

This calls the Claude API (generation + 2 judge calls per question per config).
Use --limit to try it on a few questions first.

Usage:
    python -m eval.e2e_eval                        # default configs
    python -m eval.e2e_eval --limit 10             # quick smoke run
    python -m eval.e2e_eval --configs naive hybrid_rerank
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from docqa.config import get_settings
from docqa.generator import generate_answer
from docqa.ingest import load_documents
from docqa.retriever import Retriever
from docqa.vectorstore import make_client
from eval.judge import judge_correctness, judge_faithfulness
from eval.metrics import load_dataset, locate_evidence, mean, retrieval_scores
from eval.report import RESULTS, ROOT, md_table, pct, update_readme


@dataclass(frozen=True)
class Config:
    name: str
    label: str
    strategy: str
    mode: str
    top_k: int = 5


CONFIGS = {
    "naive": Config("naive", "Naive RAG (fixed chunks, dense only)", "fixed", "dense"),
    "dense_section": Config("dense_section", "Section chunks, dense only", "section", "dense"),
    "hybrid": Config("hybrid", "Section chunks, hybrid (BM25 + dense, RRF)", "section", "hybrid"),
    "hybrid_rerank": Config("hybrid_rerank", "Section chunks, hybrid + cross-encoder rerank", "section", "hybrid_rerank"),
}


def evaluate_question(q: dict, cfg: Config, retriever: Retriever, docs, settings) -> dict:
    contexts = retriever.retrieve(q["question"], mode=cfg.mode, k=cfg.top_k)
    answer, citations, abstained, model = generate_answer(q["question"], contexts, settings, docs)
    rec: dict = {
        "id": q["id"],
        "type": q["type"],
        "question": q["question"],
        "answer": answer,
        "abstained": abstained,
        "model": model,
        "contexts": [c.chunk.chunk_id for c in contexts],
        "citations": [{"n": c.number, "chunk_id": c.chunk_id, "quote": c.quote, "verified": c.quote_start >= 0} for c in citations],
    }
    if q["type"] == "unanswerable":
        rec["correctness"] = 1.0 if abstained else 0.0
        rec["verdict"] = "correct" if abstained else "incorrect"
        return rec

    rec.update(retrieval_scores([c.chunk for c in contexts], locate_evidence(q, docs), ks=(cfg.top_k,)))
    rec.update(judge_correctness(q["question"], q["reference_answer"], answer, settings))
    if not abstained:
        rec.update(judge_faithfulness(answer, [c.chunk.text for c in contexts], settings))
    return rec


def summarize(cfg: Config, records: list[dict]) -> dict:
    ans = [r for r in records if r["type"] != "unanswerable"]
    una = [r for r in records if r["type"] == "unanswerable"]
    cits = [c for r in ans for c in r["citations"]]
    return {
        "config": cfg.name,
        "label": cfg.label,
        "n_answerable": len(ans),
        "n_unanswerable": len(una),
        f"recall@{cfg.top_k}": mean([r[f"recall@{cfg.top_k}"] for r in ans]),
        "faithfulness": mean([r["faithfulness"] for r in ans if "faithfulness" in r]),
        "correctness": mean([r["correctness"] for r in ans]),
        "fully_correct": mean([float(r["verdict"] == "correct") for r in ans]),
        "abstention_accuracy": mean([r["correctness"] for r in una]),
        "false_abstention_rate": mean([float(r["abstained"]) for r in ans]),
        "citation_verified_rate": mean([float(c["verified"]) for c in cits]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    parser.add_argument("--limit", type=int, default=None, help="only evaluate the first N questions")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-readme", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    docs = load_documents(settings)
    questions = load_dataset(ROOT / "eval" / "qa_dataset.jsonl")
    if args.limit:
        answerable = [q for q in questions if q["evidence"]][: args.limit]
        unanswerable = [q for q in questions if not q["evidence"]][: max(1, args.limit // 10)]
        questions = answerable + unanswerable
    client = make_client(settings)
    (RESULTS / "runs").mkdir(parents=True, exist_ok=True)

    summaries = []
    for name in args.configs:
        cfg = CONFIGS[name]
        retriever = Retriever(settings, strategy=cfg.strategy, client=client)
        # Warm up local models once so the thread pool doesn't load them concurrently.
        retriever.retrieve("warm up", mode=cfg.mode, k=1)
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            records = list(pool.map(lambda q: evaluate_question(q, cfg, retriever, docs, settings), questions))
        with (RESULTS / "runs" / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        s = summarize(cfg, records)
        summaries.append(s)
        print(f"{cfg.label}: correctness {pct(s['correctness'])}, faithfulness {pct(s['faithfulness'])} "
              f"({time.perf_counter() - t0:.0f}s)")

    (RESULTS / "e2e_results.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    k = CONFIGS[args.configs[0]].top_k
    table = md_table(
        ["Pipeline", f"Recall@{k}", "Faithfulness", "Answer correctness", "Fully correct", "Abstention acc.", "Citations verbatim"],
        [
            [s["label"], pct(s[f"recall@{k}"]), pct(s["faithfulness"]), pct(s["correctness"]),
             pct(s["fully_correct"]), pct(s["abstention_accuracy"]), pct(s["citation_verified_rate"])]
            for s in summaries
        ],
    )
    n = summaries[0]["n_answerable"] + summaries[0]["n_unanswerable"] if summaries else 0
    table += f"\n\n_{n} questions · generator `{settings.llm_model}` · judge `{settings.judge_model}`_"
    (RESULTS / "e2e_table.md").write_text(table + "\n", encoding="utf-8")
    print("\n" + table)
    if not args.no_readme and not args.limit:
        update_readme("E2E_RESULTS", table)


if __name__ == "__main__":
    main()
