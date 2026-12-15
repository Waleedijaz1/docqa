# 📄 DocQA — RAG over policy documents, with a real evaluation

Ask questions about a collection of PDFs and get **short answers that cite the exact sentence and page they came from**. Every design choice (chunking, hybrid search, reranking) is backed by an **86-question evaluation set** with retrieval, faithfulness and correctness metrics.

The sample domain is an employee handbook for a fictional Pakistani company, *Kestrel Grid Solutions (Pvt.) Ltd.*: 9 policy documents covering leave, compensation, hybrid work, code of conduct, travel, performance, hiring, separation and IT security. Swap in your own PDFs (tax law, research papers, your company's HR policies) by dropping them into `data/pdfs/`.

**Stack:** Python · PyMuPDF · BM25 + `bge-small-en-v1.5` embeddings · Qdrant · `ms-marco-MiniLM` cross-encoder · Claude (generation and LLM-as-judge) · FastAPI · a plain HTML/CSS/JS web UI (plus an optional Streamlit UI)

![DocQA web app](docs/screenshot.png)

---

## Results

### Retrieval (80 answerable questions, no LLM involved)

The headline: going from **naive RAG** (fixed 180-word chunks, dense search only) to **section-aware chunks + hybrid search + reranking** lifts **Recall@1 from 69.4% → 93.1%** and MRR from 0.81 → 0.96, while sending the LLM **less than half as much text** (366 vs 839 words in the top 5).

<!-- RETRIEVAL_RESULTS:START -->
| Chunking | Retrieval | Chunks | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | Words in top-5 | ms/query |
|---|---|---|---|---|---|---|---|---|---|
| fixed | dense | 46 | 69.4% | 90.6% | 96.2% | 98.8% | 0.813 | 839 | 53 |
| fixed | bm25 | 46 | 81.2% | 94.4% | 97.5% | 98.8% | 0.889 | 845 | 1 |
| fixed | hybrid | 46 | 80.0% | 96.9% | 97.5% | 98.8% | 0.891 | 852 | 50 |
| fixed | dense_rerank | 46 | 86.9% | 98.8% | 100.0% | 100.0% | 0.932 | 840 | 2076 |
| fixed | hybrid_rerank | 46 | 86.9% | 98.8% | 100.0% | 100.0% | 0.932 | 841 | 2141 |
| recursive | dense | 44 | 67.5% | 91.9% | 94.4% | 98.8% | 0.799 | 698 | 52 |
| recursive | bm25 | 44 | 80.0% | 93.8% | 95.0% | 100.0% | 0.877 | 722 | 1 |
| recursive | hybrid | 44 | 76.2% | 99.4% | 100.0% | 100.0% | 0.867 | 719 | 54 |
| recursive | dense_rerank | 44 | 83.1% | 97.5% | 100.0% | 100.0% | 0.908 | 712 | 1900 |
| recursive | hybrid_rerank | 44 | 83.1% | 97.5% | 100.0% | 100.0% | 0.908 | 712 | 1920 |
| section | dense | 111 | 88.1% | 97.5% | 97.5% | 98.8% | 0.928 | 338 | 45 |
| section | bm25 | 111 | 84.4% | 93.8% | 95.0% | 97.5% | 0.898 | 326 | 1 |
| section | hybrid | 111 | 90.6% | 98.8% | 98.8% | 98.8% | 0.946 | 343 | 45 |
| section | dense_rerank | 111 | 93.1% | 98.8% | 98.8% | 100.0% | 0.963 | 367 | 1567 |
| section | hybrid_rerank | 111 | 93.1% | 98.8% | 98.8% | 100.0% | 0.963 | 366 | 1549 |
<!-- RETRIEVAL_RESULTS:END -->

**Reading the table**

- **Recall@k**: share of gold evidence sentences covered by the top-k retrieved chunks. A chunk "covers" a sentence if it contains at least 50% of it. Gold labels are character spans in the source documents rather than chunk IDs, so the same labels score every chunking strategy fairly.
- **Words in top-5**: how much text the LLM has to read. Fewer words for the same recall means less noise, lower cost and more precise citations.
- **What we learned**
  - **Chunking matters most at the top of the ranking.** Section-aware chunks put the right passage first 88% of the time even with dense search alone, against 69% for fixed windows. Fixed windows mix several topics into one vector and dilute it.
  - **BM25 is a strong baseline on policy text.** Questions are full of exact tokens (`G5`, `PKR`, `OPD`, `Hajj`), and BM25 beats dense search at Recall@1 for fixed and recursive chunks. Hybrid search (fused with RRF) is never much worse than the better of the two, so you don't have to guess which one fits your corpus.
  - **The cross-encoder reranker gives the biggest single jump in precision**: +2.5 to +17.5 points of Recall@1, depending on the retriever underneath, at a cost of about 1.5–2 s per query on CPU.
  - **Recall@5 and Recall@10 are near the ceiling** because this corpus is small (about 7,500 words). On a bigger corpus, expect the gaps to show up at larger k too. That is why Recall@1, MRR and words in context are the metrics to watch here.
  - `dense_rerank` and `hybrid_rerank` tie because the 30-candidate pool already holds most of this small corpus. On larger collections, hybrid candidates feed the reranker a better pool.

### Answers without an API key (extractive mode)

When no `ANTHROPIC_API_KEY` is set, DocQA still answers questions. It splits the top passages into sentences, scores each one against the question with the local cross-encoder, and returns the best one or two sentences **verbatim**, each with its page and character span. If even the best sentence scores below a calibrated threshold, it says the answer isn't in the documents. The answers are less fluent than an LLM's, but every word is quoted from the source.

<!-- EXTRACTIVE_RESULTS:START -->
| Answer mode | Answer quotes the gold evidence | False abstentions | Abstention acc. (unanswerable) |
|---|---|---|---|
| Extractive, no LLM (section + hybrid_rerank) | 96.2% | 2.5% | 50.0% |

_80 answerable + 6 unanswerable questions; every answer is a verbatim quote._
<!-- EXTRACTIVE_RESULTS:END -->

How to read this: "quotes the gold evidence" means one of the (at most two) returned sentences is the sentence a human marked as the answer. The weak spot is **knowing when to say no**. The small reranker's scores for answerable and unanswerable questions overlap, so the threshold leans towards answering, and only half of the unanswerable questions are declined. When that happens the user sees an obviously unrelated quote, not a made-up fact. Scoring each sentence together with its `Title > Section` heading lifted top-1 evidence accuracy from 64 to 71 of 80. Abstaining reliably is where the LLM mode earns its keep.

### End-to-end with Claude (generation + LLM-as-judge)

<!-- E2E_RESULTS:START -->
_Not run yet. It calls the Claude API, so it needs `ANTHROPIC_API_KEY`. Run `python -m eval.e2e_eval` (or `--limit 10` for a cheap smoke test) and this table fills itself in._

| Pipeline | Recall@5 | Faithfulness | Answer correctness | Fully correct | Abstention acc. | Citations verbatim |
|---|---|---|---|---|---|---|
| Naive RAG (fixed chunks, dense only) | – | – | – | – | – | – |
| Section chunks, dense only | – | – | – | – | – | – |
| Section chunks, hybrid (BM25 + dense, RRF) | – | – | – | – | – | – |
| Section chunks, hybrid + cross-encoder rerank | – | – | – | – | – | – |
<!-- E2E_RESULTS:END -->

| Metric | How it's measured |
|---|---|
| **Faithfulness** | The judge splits the answer into atomic claims and checks each one against the retrieved passages only. Score = supported claims / all claims. |
| **Answer correctness** | The judge compares the answer with a human-written reference answer: correct = 1, partially correct = 0.5, incorrect = 0. |
| **Abstention accuracy** | On 6 questions the documents can't answer (stock options, gym benefit, …), did the system say "not in the documents" instead of making something up? |
| **Citations verbatim** | Share of citation quotes found character-for-character in the cited passage, which catches citations the model made up. |

---

## How it works

```mermaid
flowchart LR
    A[PDFs] --> B[PyMuPDF parser<br/>blocks, headings, pages<br/>strip headers/footers]
    B --> C{Chunker<br/>fixed / recursive / section}
    C --> D[(Qdrant<br/>bge-small embeddings)]
    C --> E[(BM25 index)]
    Q[Question] --> D & E
    D --> F[RRF fusion]
    E --> F
    F --> G[Cross-encoder rerank]
    G --> H[Claude<br/>structured output:<br/>answer + passage + quote]
    H --> I[Quote locator<br/>exact char span + page]
    I --> J[Answer with verified citations]
```

1. **Parsing** ([`docqa/parsing.py`](docqa/parsing.py)). PyMuPDF extracts text *blocks* with font information. Running headers and footers are dropped by position and by how often they repeat across pages. Bold, larger text is marked as a section heading, and every character keeps its page number.
2. **Chunking** ([`docqa/chunking.py`](docqa/chunking.py)). Three strategies are compared:
   - `fixed`: 180-word sliding window with 40-word overlap (the naive baseline).
   - `recursive`: packs whole paragraphs, falling back to sentences, up to 180 words.
   - `section`: one chunk per document section, splitting long sections recursively. Each chunk is embedded with a `Document title > Section` header (contextual chunk headers).
3. **Hybrid retrieval** ([`docqa/retriever.py`](docqa/retriever.py)). Dense search in Qdrant and BM25 each return 30 candidates, which are fused with **Reciprocal Rank Fusion**. RRF works on ranks, so the two very different score scales don't matter. A **cross-encoder** then rescores the fused candidates and keeps the top 5.
4. **Grounded generation** ([`docqa/generator.py`](docqa/generator.py)). Claude receives numbered passages and must return JSON (enforced with structured outputs) containing the answer with `[n]` markers and a **verbatim quote** for each citation. If the passages don't contain the answer, it abstains.
5. **Citation verification**. Each quote is located in its passage, which gives the exact character span and page in the original PDF. The UI highlights that span inside the passage. A quote that can't be found is flagged as unverified instead of being trusted.

## Quickstart

```bash
git clone https://github.com/Waleedijaz1/docqa && cd docqa
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .env.example .env                                      # add your ANTHROPIC_API_KEY

python scripts/build_corpus.py           # render the sample policies to PDF (PDFs are also committed)
python -m docqa.ingest --strategy all    # parse, chunk, embed and index (~1 min on CPU)

uvicorn api.main:app --port 8000         # app at http://localhost:8000, API docs at /docs
streamlit run ui/streamlit_app.py        # optional: the older Streamlit UI at http://localhost:8501
```

**On Windows**, two scripts do all of the above:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1   # once: .venv, dependencies, .env, index
powershell -ExecutionPolicy Bypass -File scripts\start.ps1   # starts the app and opens http://localhost:8000
```

> **Windows tip:** clone into a short path such as `C:\docqa`. PyTorch installs very deeply nested files, and with Windows' default 260-character path limit the install can fail with "No such file or directory" when the project sits in a long folder path.

Or run everything with Docker (Qdrant server + the app on port 8000):

```bash
docker compose up --build
```

> **Note:** by default Qdrant runs *embedded* (on disk in `data/index/qdrant`), so no server is needed. Embedded mode allows only one process at a time, so stop the API before running the evals, or set `DOCQA_QDRANT_URL` to use a Qdrant server.

### API

```bash
curl -X POST localhost:8000/query -H "Content-Type: application/json" \
  -d '{"question": "Can I work from Dubai for a month?"}'
```

```jsonc
{
  "answer": "You can work from outside Pakistan for up to 30 calendar days a year with prior written approval from your department head and the Information Security team, but no more than 15 of those days may be consecutive [1]. ...",
  "abstained": false,
  "citations": [{
    "number": 1,
    "title": "Hybrid and Remote Work Policy",
    "section": "6. Working From Another City or Abroad",
    "pages": [1],
    "quote": "No more than 15 of those days may be consecutive.",
    "quote_start": 2290, "quote_end": 2339,
    "verified": true
  }],
  "contexts": [...], "latency_ms": {...}
}
```

| Endpoint | Purpose |
|---|---|
| `POST /query` | Retrieve, generate and return a cited answer (`mode` and `top_k` are optional) |
| `POST /retrieve` | Retrieval only, without an LLM call; useful for debugging |
| `POST /ingest` | Upload a PDF (needs the admin key in an `X-API-Key` header); it is checked, added to the corpus and indexed |
| `GET /documents/{doc_id}/pages/{n}.png` | One page of a source PDF as an image, used by the UI's "Show original page" |
| `GET /documents`, `GET /health` | Corpus info |

The example response above shows the response shape; the exact wording depends on the model.

### The UI

The API serves a web app at `http://localhost:8000` ([`web/`](web/)): plain HTML, CSS and JavaScript with no build step and nothing loaded from the internet.

- **Chat** with history that survives a page reload (kept in your browser only), light and dark themes, and a layout that works on phones.
- **Colour-coded citations.** Each document has its own colour. Click a `[1]` chip in the answer to jump to that source, which shows the passage with every quoted sentence highlighted and a ✓ when the quote was found word-for-word.
- **Page viewer.** Open the original PDF page behind any citation, or browse any document from the library in the sidebar.
- **Retrieved passages** with relevance bars, retrieval settings (method, number of passages, retrieval-only), and drag-and-drop PDF upload for admins.

The original Streamlit UI is still in [`ui/streamlit_app.py`](ui/streamlit_app.py) (`scripts\start.ps1 -Streamlit`).

### Security

- **Uploads need an admin key.** `POST /ingest` requires `DOCQA_ADMIN_API_KEY` (sent as `X-API-Key`; the UI asks for it). With no key set, uploads are disabled. `scripts/setup.ps1` generates a random key into your local `.env`.
- **Uploads are checked before they touch the corpus**: size limit (`DOCQA_MAX_UPLOAD_MB`, enforced from `Content-Length` before the body is read), real PDF signature, readable and not encrypted, page limit, contains text, safe file name, and existing documents can't be overwritten. Only one upload is indexed at a time.
- **Rate limiting.** `/query`, `/retrieve` and page images are limited per client (`DOCQA_RATE_LIMIT_PER_MINUTE`, default 60). The limiter is in-memory; behind a proxy or with several workers, use the proxy's limiter instead.
- **Prompt injection.** Document text is treated as data: the system prompt tells Claude to ignore instructions inside passages, a passage can't close its own `<passage>` tag, and every citation is checked against the source text.
- **Web UI.** Document and answer text is inserted as plain text, never as HTML, and a strict Content-Security-Policy allows only the app's own scripts, so text inside a PDF can't run code in the browser. Framing is blocked.
- **Docker.** Containers run as a non-root user and Qdrant has no published port; only the app (port 8000) is exposed.
- **Dependencies** are pinned to exact versions, and CI runs `pip-audit` against them.

The API has no user accounts: anyone who can reach the UI can ask questions. Put it behind your SSO or a reverse proxy with authentication before exposing it outside a trusted network.

## Evaluation

```bash
python -m eval.retrieval_eval      # free: 3 chunkers × 5 retrieval modes, updates the README table
python -m eval.e2e_eval --limit 10 # cheap smoke test of generation + judges
python -m eval.e2e_eval            # full run: 86 questions × 4 pipelines, updates the README table
```

**The eval set** ([`eval/qa_dataset.jsonl`](eval/qa_dataset.jsonl)) has 86 hand-written questions:

- 76 single-fact questions, many worded the way employees actually ask ("Can I work from Dubai for a month?", "My brother works for one of our suppliers. What do I need to do?") rather than copying the policy's wording. This tests semantic matching, not just keyword overlap.
- 4 multi-hop questions that need two documents (for example, notice period plus provident fund vesting).
- 6 unanswerable questions, to test whether the system abstains.

Each answerable question has a reference answer and one or more **gold evidence sentences copied verbatim from the source**. A unit test checks that every evidence sentence really exists in the parsed PDFs, so the labels can't drift silently.

Per-question outputs, including judge reasoning, are written to `results/runs/*.jsonl` for error analysis.

## Project structure

```
docqa/
├── docqa/                  # the library
│   ├── parsing.py          # layout-aware PDF parsing
│   ├── chunking.py         # fixed / recursive / section strategies
│   ├── bm25.py             # sparse retrieval
│   ├── vectorstore.py      # Qdrant wrapper (embedded or server)
│   ├── models.py           # embedding model + cross-encoder
│   ├── retriever.py        # dense / bm25 / hybrid (RRF) / rerank
│   ├── generator.py        # prompt, structured output, quote → span
│   ├── llm.py              # Claude client
│   ├── pipeline.py         # retrieve → generate
│   └── ingest.py           # build the index
├── api/main.py             # FastAPI service (upload checks, rate limiting)
├── web/                    # web UI (index.html, app.js, styles.css)
├── ui/streamlit_app.py     # optional Streamlit UI
├── eval/
│   ├── qa_dataset.jsonl    # 86 Q/A pairs with gold evidence
│   ├── metrics.py          # span-based recall@k, MRR
│   ├── judge.py            # LLM-as-judge: faithfulness, correctness
│   ├── retrieval_eval.py
│   └── e2e_eval.py
├── data/source_md/         # policy sources (Markdown)
├── data/pdfs/              # rendered PDFs (the actual corpus)
├── scripts/build_corpus.py
├── results/                # eval outputs (JSON + Markdown tables)
└── tests/                  # unit + API tests (no models / network needed)
```

## Configuration

Everything is set through `DOCQA_*` environment variables; see [`.env.example`](.env.example) and [`docqa/config.py`](docqa/config.py). Common changes:

- `DOCQA_CHUNK_STRATEGY=section`: the strategy the API serves.
- `DOCQA_RETRIEVAL_MODE=hybrid_rerank`: the default retrieval mode.
- `DOCQA_LLM_MODEL` / `DOCQA_JUDGE_MODEL`: the Claude models used for answering and judging. Both default to `claude-opus-5-5`. You can point the judge at a different model to reduce self-preference bias.

## Limitations and next steps

- **Small corpus.** Nine documents are enough to compare methods, but Recall@5 saturates. The next step is a larger, real-world corpus such as FBR income tax ordinances or a set of research papers.
- **The LLM judge is a model, not a human.** Spot-check `results/runs/*.jsonl`. A better setup would measure judge agreement on a hand-labelled subset.
- **No table or OCR handling.** Scanned PDFs and complex tables would need an OCR or table-extraction step before chunking.
- Ideas: query rewriting for multi-hop questions, a semantic-similarity chunker, and late-interaction retrieval (ColBERT).

## License

MIT. The sample policies are fictional and were written for this project.
