# Canine Companions RAG (`canine-rag`)

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-0073FF?logo=streamlit&logoColor=white)](https://canine-rag.streamlit.app/)
[![CI](https://github.com/collegeboundcaleb/canine-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/collegeboundcaleb/canine-rag/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/badge/Package%20Manager-uv-DE5FE9)](https://docs.astral.sh/uv/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://docs.astral.sh/ruff/)

A production-style Retrieval-Augmented Generation (RAG) application that answers questions exclusively from public [Canine Companions (`canine.org`)](https://canine.org/) pages with verifiable, clickable source citations, strict out-of-scope refusal, incremental SHA-256 indexing, and an automated evaluation harness.

**Live App:** [canine-rag.streamlit.app](https://canine-rag.streamlit.app/)

> *Note: This is an independent engineering project built on publicly available `canine.org` content and is not officially affiliated with or endorsed by Canine Companions.*

---

## Key Engineering Highlights

* **Incremental Sync with SHA-256 Diffing:** Tracks per-page content hashes in PostgreSQL so scheduled runs skip unchanged pages (zero redundant embedding calls), re-index only modified pages, and prune removed URLs automatically.
* **Zero-Hallucinated-URLs Citation Pipeline:** Gemini is constrained via Pydantic `response_schema` to return `{answered, answer, cited_source_ids}` referencing 1-based retrieved context blocks. Python deterministically validates every ID against the actual Supabase chunks and forces a refusal if an answer lacks valid citations.
* **Two-Layer Refusal & Prompt-Injection Defense:** Combines a local cosine-similarity threshold gate (short-circuiting unrelated queries with zero LLM tokens) with strict system instructions treating retrieved text and user queries strictly as data, not instructions.
* **Heading-Aware, Metadata-Preserving Chunking:** Strips navigation/form noise, groups content under its section headings, and applies overlap strictly within section boundaries so every chunk retains its exact `page_url`, `page_title`, and `section_heading`.
* **Automated Evaluation Harness & CI/CD:** Offline `pytest` suite using `Protocol`-based dependency injection (zero live API calls in CI), a reproducible live benchmark runner (`Recall@k`, `MRR`, `Refusal Accuracy`, `Citation Validity`, `P50`/`P95` latency), and a GitHub Actions workflow syncing every 3 days.

---

## Architecture

```mermaid
flowchart TB
    subgraph Indexing["Incremental Indexing Pipeline (scripts/run_sync.py)"]
        A["canine.org<br/>(robots.txt + WordPress REST API)"] --> B["extractor.py<br/>HTML Cleanup + Heading Sections<br/>+ SHA-256 Content Hash"]
        B --> C{"Hash Changed?"}
        C -- "Unchanged" --> D["Skip (0 API calls)"]
        C -- "New / Modified" --> E["chunker.py<br/>Section-Scoped Overlap Chunks"]
        E --> F["embedder.py<br/>gemini-embedding-2 (768-dim)<br/>Paced + Tenacity Retries"]
        F --> G[("Supabase PostgreSQL<br/>pages + chunks + pgvector HNSW")]
    end

    subgraph Query["Grounded RAG Pipeline (RagService.ask)"]
        Q["User Question<br/>(Streamlit / CLI / Eval)"] --> QE["embed_query()<br/>gemini-embedding-2"]
        QE --> R["SupabaseRetriever<br/>match_chunks RPC (cosine)"]
        G --> R
        R --> Gate{"Top Similarity >=<br/>min_similarity?"}
        Gate -- "No" --> Ref["Fast Refusal<br/>(0 LLM tokens)"]
        Gate -- "Yes" --> Gen["GeminiGenerator<br/>gemini-3.5-flash-lite<br/>Pydantic Structured JSON"]
        Gen --> Val["build_citations()<br/>Validate [id] against Retrieved Chunks"]
        Val --> Out["RagAnswer<br/>Cited Answer or Enforced Refusal"]
    end
```

---

## Evaluation & Tuning Benchmarks

Retrieval and grounding quality are measured via `scripts/run_eval.py` against a curated golden dataset (`eval/golden_set.json`) covering answerable `canine.org` questions (puppy raising, service dogs, veterans, hearing/facility dogs, eligibility, locations) alongside out-of-scope and adversarial refusal traps (veterinary dosing, competitor organizations, legal drafting, and prompt injection).

| Run | Cases | `min_similarity` | LLM Calls | Recall@5 | MRR | Refusal Accuracy | Citation Validity | P50 Latency | P95 Latency |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline | 20 | `0.35` | 20 / 20 | **100.0%** | 0.863 | **100.0%** | **100.0%** | 4,281 ms* | 14,953 ms* |
| Tuned | 20 | `0.75` | **14 / 20** | **100.0%** | 0.863 | **100.0%** | **100.0%** | **1,125 ms (-73.7%)** | **7,297 ms (-51.2%)** |

*\*The baseline's 20 back-to-back generation calls can press against the free-tier 15 RPM limit; its elevated latency is consistent with retry backoff for throttling, although the saved artifacts do not retain individual 429 events. The tuned run makes 14 generation calls, preserving RPM headroom as well as reducing latency.*

**Key Tuning Insight:** In baseline profiling, all answerable queries scored between `0.867` and `0.912` cosine similarity at rank 1, while out-of-scope traps scored between `0.596` and `0.741` (including *"What is the capital of France?"* matching a Canine Companions puppy named **Paris** at `0.596`). Raising `rag_min_similarity` from `0.35` to `0.75` short-circuits out-of-scope queries at the retrieval gate without spending an LLM generation call.

---

## Tech Stack

| Layer | Technology |
| --- | --- |
| **Language & Packaging** | Python 3.12, `uv`, `pydantic-settings`, `ruff`, `pytest` |
| **Crawling & Extraction** | `httpx`, `tenacity`, `protego` (`robots.txt`), `beautifulsoup4`, `lxml` |
| **Vector Store** | Supabase PostgreSQL + `pgvector` (HNSW index + `match_chunks` SQL RPC) |
| **Embeddings & LLM** | Google Gemini via `google-genai` (`gemini-embedding-2` @ 768-dim, `gemini-3.5-flash-lite`) |
| **Frontend & Automation** | Streamlit Community Cloud, GitHub Actions (CI + 3-day scheduled incremental sync) |

---

## Project Structure

```text
canine-rag/
├── app.py                          # Branded Streamlit Q&A + Evaluation Benchmarks dashboard
├── .streamlit/config.toml          # Canine Companions theme configuration
├── .github/workflows/
│   ├── ci.yml                      # Lint (ruff) + offline unit tests (pytest) on push/PR
│   └── sync.yml                    # Scheduled incremental sync every 3 days + manual trigger
├── sql/
│   └── 001_init.sql                # pgvector extension, pages/chunks schema, HNSW index, match_chunks RPC
├── eval/
│   ├── golden_set.json             # 20-case labeled evaluation dataset (14 answerable, 6 refusal traps)
│   └── results_baseline.json       # Saved benchmark artifacts for dashboard & diffing
├── scripts/
│   ├── dry_run_crawl.py            # WordPress API pages/posts crawl preview
│   ├── run_sync.py                 # Incremental canine.org WordPress API indexing CLI
│   ├── ask_cli.py                  # Interactive CLI for single-question RAG verification
│   └── run_eval.py                 # Evaluation runner CLI (--top-k, --min-similarity, --output)
├── src/canine_rag/
│   ├── config.py                   # Typed Pydantic environment & RAG settings
│   ├── crawler/                    # robots.txt policy, sitemap discovery, rate-limited HTTP fetcher
│   ├── processing/                 # HTML section extractor + SHA-256 hashing + overlapping chunker
│   ├── indexing/                   # Paced Gemini embedder, Supabase vector store, incremental sync pipeline
│   ├── rag/                        # Data models, Supabase retriever, structured Gemini generator, RagService
│   └── eval/                       # Pure metric scoring (Recall@k, MRR, percentiles) + eval runner
└── tests/                          # Offline unit tests using Protocol fakes (zero live network calls)
```

---

## Local Setup & Usage

### 1. Prerequisites
* Python 3.12+ and [`uv`](https://docs.astral.sh/uv/)
* A [Supabase](https://supabase.com/) project with the `pgvector` extension enabled
* A [Google AI Studio](https://aistudio.google.com/) Gemini API key

### 2. Install & Configure
```bash
git clone https://github.com/collegeboundcaleb/canine-rag.git
cd canine-rag
uv sync --dev
cp .env.example .env
```

Fill in `.env`:
```env
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_SERVICE_KEY=your-service-role-key
GEMINI_API_KEY=your-gemini-api-key
```

Run `sql/001_init.sql` once in the Supabase SQL Editor to create the `pages` and `chunks` tables, HNSW index, and `match_chunks` RPC function.

### 3. Run the Pipeline, CLI, Eval & Web App
```bash
# Sync public canine.org pages incrementally into Supabase
uv run python scripts/run_sync.py

# Ask a question from the terminal
uv run python scripts/ask_cli.py "How can I become a puppy raiser?"

# Run the automated evaluation harness and save a JSON artifact
uv run python scripts/run_eval.py --output eval/results_baseline.json

# Launch the Streamlit web app locally
uv run streamlit run app.py
```

### 4. Run Tests & Linting (Offline)
```bash
uv run ruff check src/ tests/ scripts/ app.py
uv run pytest -v
```

---

## Key Design Decisions & Trade-offs

* **Local similarity filtering over SQL filtering:** `RagService` requests raw `top_k` candidates with `min_similarity=0.0` from Supabase and applies `min_similarity` in Python. This preserves raw similarity scores on refused queries inside `RagAnswer.retrieved_chunks`, making threshold tuning measurable without extra queries.
* **Fail-fast daily quota handling:** `GeminiEmbedder` retries transient per-minute `429` and `5xx` errors with exponential backoff + jitter, but fails immediately on daily quota exhaustion (`PerDay`) so incremental syncs exit cleanly after checkpointing all completed pages.
* **3-day scheduled sync cadence:** Running `.github/workflows/sync.yml` every 3 days keeps the index fresh with near-zero embedding cost (via SHA-256 diffing) while also keeping Supabase's free-tier database active past its 7-day inactivity pause window.
* **Decoupled `Protocol` interfaces:** Core modules (`pipeline.py`, `retriever.py`, `service.py`, `runner.py`) depend on lightweight Python `Protocol` contracts rather than concrete SDK clients, keeping the entire test suite fast, deterministic, and 100% offline.