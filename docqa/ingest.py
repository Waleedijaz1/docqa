"""Ingestion: PDFs -> parsed documents -> chunks -> embeddings -> Qdrant (+ chunk store for BM25).

Usage:
    python -m docqa.ingest                      # index with the configured strategy
    python -m docqa.ingest --strategy all       # build all three indexes (needed for evals)
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

from qdrant_client import QdrantClient

from docqa.chunking import STRATEGIES, chunk_documents
from docqa.config import Settings, get_settings
from docqa.models import Embedder
from docqa.parsing import parse_directory
from docqa.schema import Block, Chunk, Document
from docqa.vectorstore import VectorStore, make_client


# ---------------------------------------------------------------- persistence
def documents_path(settings: Settings) -> Path:
    return settings.index_dir / "documents.json"


def chunks_path(settings: Settings, strategy: str) -> Path:
    return settings.index_dir / strategy / "chunks.jsonl"


def save_documents(docs: list[Document], settings: Settings) -> None:
    path = documents_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(d) for d in docs], ensure_ascii=False), encoding="utf-8")


def load_documents(settings: Settings) -> dict[str, Document]:
    data = json.loads(documents_path(settings).read_text(encoding="utf-8"))
    docs = {}
    for d in data:
        d["blocks"] = [Block(**b) for b in d["blocks"]]
        d["block_offsets"] = [tuple(o) for o in d["block_offsets"]]
        docs[d["doc_id"]] = Document(**d)
    return docs


def save_chunks(chunks: list[Chunk], settings: Settings, strategy: str) -> None:
    path = chunks_path(settings, strategy)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")


def load_chunks(settings: Settings, strategy: str) -> list[Chunk]:
    path = chunks_path(settings, strategy)
    if not path.exists():
        raise FileNotFoundError(f"No index for strategy {strategy!r}. Run `python -m docqa.ingest`.")
    with path.open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f if line.strip()]


# ---------------------------------------------------------------- build
def build_index(
    settings: Settings | None = None,
    strategies: list[str] | None = None,
    client: QdrantClient | None = None,
) -> dict[str, int]:
    settings = settings or get_settings()
    strategies = strategies or [settings.chunk_strategy]
    client = client or make_client(settings)
    embedder = Embedder(settings.embedding_model, settings.embedding_query_prefix)

    t0 = time.perf_counter()
    docs = parse_directory(settings.pdf_dir)
    save_documents(docs, settings)
    print(f"Parsed {len(docs)} documents in {time.perf_counter() - t0:.1f}s")

    stats = {}
    for strategy in strategies:
        chunks = chunk_documents(
            docs,
            strategy,
            size=settings.chunk_size_words,
            overlap=settings.chunk_overlap_words,
            section_max_words=settings.section_max_words,
        )
        save_chunks(chunks, settings, strategy)
        vectors = embedder.embed_documents([c.embed_text for c in chunks])
        store = VectorStore(client, strategy)
        store.recreate(vectors.shape[1])
        store.upsert([c.chunk_id for c in chunks], vectors, [c.to_dict() for c in chunks])
        avg = sum(len(c.text.split()) for c in chunks) / max(1, len(chunks))
        print(f"[{strategy:>9}] {len(chunks):4d} chunks, avg {avg:.0f} words")
        stats[strategy] = len(chunks)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the DocQA index.")
    parser.add_argument(
        "--strategy",
        default=None,
        help=f"one of {list(STRATEGIES)} or 'all' (default: DOCQA_CHUNK_STRATEGY)",
    )
    args = parser.parse_args()
    settings = get_settings()
    if args.strategy == "all":
        strategies = list(STRATEGIES)
    else:
        strategies = [args.strategy or settings.chunk_strategy]
    build_index(settings, strategies)


if __name__ == "__main__":
    main()
