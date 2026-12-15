"""Central configuration. Every value can be overridden with a DOCQA_* env var or .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DOCQA_", env_file=(".env", ROOT / ".env"), extra="ignore")

    # --- data -------------------------------------------------------------
    pdf_dir: Path = ROOT / "data" / "pdfs"
    index_dir: Path = ROOT / "data" / "index"

    # --- chunking ---------------------------------------------------------
    chunk_strategy: str = "section"  # fixed | recursive | section
    chunk_size_words: int = 180  # target size (fixed / recursive)
    chunk_overlap_words: int = 40  # overlap for the fixed-window strategy
    section_max_words: int = 260  # sections longer than this are split recursively

    # --- vector store -----------------------------------------------------
    # Leave qdrant_url empty to use embedded (on-disk) Qdrant: no server needed.
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_path: Path = ROOT / "data" / "index" / "qdrant"

    # --- models -----------------------------------------------------------
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_query_prefix: str = "Represent this sentence for searching relevant passages: "
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # --- retrieval --------------------------------------------------------
    retrieval_mode: str = "hybrid_rerank"  # dense | bm25 | hybrid | hybrid_rerank
    candidate_k: int = 30  # candidates pulled from each retriever before fusion / rerank
    top_k: int = 5  # passages handed to the LLM
    rrf_k: int = 60  # reciprocal-rank-fusion constant

    # --- generation (Claude) ----------------------------------------------
    # Read from ANTHROPIC_API_KEY (environment or .env). Empty = let the SDK find credentials itself.
    anthropic_api_key: str = Field("", validation_alias="ANTHROPIC_API_KEY")
    # auto = Claude if a key is available, otherwise extractive (no LLM) | llm | extractive
    generation_mode: str = "auto"
    llm_model: str = "claude-opus-5-5"
    llm_effort: str = "medium"  # low | medium | high | xhigh | max
    judge_model: str = "claude-opus-5-5"
    judge_effort: str = "low"
    max_tokens: int = 16000

    # --- api / ui ---------------------------------------------------------
    api_url: str = "http://localhost:8000"

    # --- security ---------------------------------------------------------
    # Key required (X-API-Key header) to upload PDFs. Empty = uploads are disabled.
    admin_api_key: str = ""
    max_upload_mb: int = 20
    max_upload_pages: int = 300
    # Per-client limit on /query and /retrieve. 0 = no limit.
    rate_limit_per_minute: int = 30


@lru_cache
def get_settings() -> Settings:
    return Settings()
