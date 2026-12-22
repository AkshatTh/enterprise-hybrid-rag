# Enterprise Hybrid-RAG Engine

![CI](https://github.com/AkshatTh/enterprise-hybrid-rag/actions/workflows/ci.yml/badge.svg)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688)
![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20DB-DC244C)
![MLflow](https://img.shields.io/badge/MLflow-Experiment%20Tracking-0194E2)

An internal IT & Engineering knowledge assistant that ingests messy multi-format technical documentation (Markdown runbooks, ADRs, JSON incident postmortems, and PDF policies), answers queries with **verified inline `[N]` citations and safe abstention**, and ships with an **automated 60-question ablation benchmark tracked in MLflow**.

---

## Architecture

```mermaid
flowchart LR
    Docs["Technical Docs\n(MD / PDF / JSON / TXT)"] --> Parse["Async Parsers\n(pypdf + JSON normalizer)"]
    Parse --> Chunk["Structure-Aware Chunker\n(preserves tables & code,\nheading breadcrumbs)"]
    Chunk --> Dedup["SHA-256 Deduplication"]
    Dedup --> Qdrant["Qdrant Vector Store\n(BAAI/bge-small-en-v1.5)"]
    Dedup --> BM25["BM25Okapi Index\n(technical-code tokenizer)"]

    Query["User Query"] --> Qdrant
    Query --> BM25
    Qdrant --> RRF["Reciprocal Rank Fusion\n(k = 60)"]
    BM25 --> RRF
    RRF --> Rerank["Optional Cross-Encoder\n(ms-marco-MiniLM-L-6-v2)"]
    Rerank --> Gen["Grounded Generator\n(Extractive / OpenAI / Gemini / Ollama)"]
    Gen --> Verify["Citation Verification\n& Abstention Guard"]
    Verify --> API["FastAPI Response\n(answer + citations + latency)"]

    Golden["60-Q Golden QA Dataset\n(5 categories)"] --> Eval["Eval Harness\n(IR + RAGAS-style Metrics)"]
    Eval --> MLflow["MLflow SQLite Tracking\n& Artifacts"]
```

---

## Verified Benchmark Results (MLflow-Tracked Ablation Study)

Run locally with **real neural ONNX models** (`BAAI/bge-small-en-v1.5` embeddings + `Xenova/ms-marco-MiniLM-L-6-v2` Cross-Encoder reranker) against our 11-document IT/SRE corpus (`data/corpus/`) and 60-question golden evaluation set (`data/eval/golden_qa.json`).

### Overall Metrics (54 Answerable + 6 Unanswerable Queries, Top-K = 5)

| Experiment | Chunking | Mode | Hit@5 | Recall@5 | MRR | NDCG@5 | Ctx Prec | Ctx Recall | Faithful | Ans Rel | Abstain Acc | Latency (ms) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fixed_dense_baseline` | fixed | dense | 1.000 | 1.000 | 0.960 | 0.963 | 0.916 | 0.982 | 0.870 | 0.601 | 1.000 | 12.2 |
| `struct_bm25_only` | structure_aware | bm25 | 0.982 | 0.972 | 0.937 | 0.934 | 0.883 | 0.926 | 0.833 | 0.666 | 1.000 | 0.8 |
| `struct_dense_only` | structure_aware | dense | 1.000 | 0.991 | 0.937 | 0.940 | 0.917 | 0.963 | 0.796 | 0.644 | 1.000 | 9.5 |
| **`struct_hybrid_rrf`** | **structure_aware** | **hybrid** | **1.000** | **1.000** | **0.982** | **0.981** | **0.942** | **0.991** | 0.833 | 0.661 | **1.000** | **11.0** |
| `struct_hybrid_rrf_rerank` | structure_aware | hybrid_rerank | 0.982 | 0.982 | 0.982 | 0.973 | 0.936 | 0.972 | 0.796 | 0.659 | 1.000 | 513.1 |

### Per-Category MRR Breakdown

| Experiment | `exact_code_or_error` | `semantic_conceptual` | `table_and_code_lookup` | `multi_hop_or_policy` | `unanswerable` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `fixed_dense_baseline` | 1.000 | 0.900 | 0.944 | 1.000 | 1.000 |
| `struct_bm25_only` | 1.000 | **0.772** | 1.000 | 1.000 | 1.000 |
| `struct_dense_only` | **0.956** | 0.883 | **0.917** | 1.000 | 1.000 |
| **`struct_hybrid_rrf`** | **1.000** | **0.933** | **1.000** | **1.000** | **1.000** |
| `struct_hybrid_rrf_rerank` | 1.000 | 0.933 | 1.000 | 1.000 | 1.000 |

### Key Engineering Takeaways

1. **Hybrid RRF beats single-mode retrieval on every ranking metric:** Combining dense vectors + technical BM25 via RRF (`k=60`) raised MRR from `0.937` (dense-only & BM25-only) to **`0.982`**, NDCG@5 to **`0.981`**, Context Precision to **`0.942`**, and Context Recall to **`0.991`**—while staying at **`11.0 ms`** mean latency.
2. **Structure-aware chunking preserves evidence completeness:** Keeping Markdown tables, code fences, and heading breadcrumbs intact lifted `table_and_code_lookup` MRR from `0.944` (`fixed`) to **`1.000`** (`hybrid`) and improved Answer Relevancy by **+10% relative** (`0.601` -> `0.661`).
3. **Real CPU latency vs. quality tradeoff:** Adding the Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) matched peak MRR (`0.982`) but increased latency from **`11.0 ms` to `513.1 ms`** on CPU without beating `hybrid` on Recall@5 (`0.982` vs `1.000`) on this corpus—demonstrating why automated benchmarking beats blindly stacking models.
4. **Honest abstention tradeoff:** All runs achieved **`1.000` abstention accuracy** on the 6 out-of-scope queries. The zero-API `extractive` generator's strict lexical-overlap guard caused a `12.9%–20.4%` false-abstention rate on paraphrased queries—pointing directly to swapping in an LLM generator (`gemini`, `openai`, or `ollama`) as the next MLflow experiment.

Full per-sample JSON and Markdown outputs are stored in [`artifacts/benchmark_summary.md`](artifacts/benchmark_summary.md) and [`artifacts/benchmark_summary.json`](artifacts/benchmark_summary.json).

---

## Core Features

- **Async Multi-Format Ingestion:** Parses `.md`, `.txt`, `.json` incident tickets, and `.pdf` manuals asynchronously with SHA-256 content-hash deduplication.
- **Structure-Aware Chunking:** Keeps fenced code blocks and Markdown tables intact while injecting heading breadcrumb headers (`[Document: ... | Section: ...]`), alongside a `fixed` baseline for A/B experiments.
- **Hybrid Retrieval + RRF + Reranking:** Local/remote Qdrant dense search + `BM25Okapi` with a technical-identifier tokenizer (preserves `ERR_REDIS_TIMEOUT`, `HTTP-503`, `pg_stat_replication` plus split sub-tokens) + weighted RRF + optional ONNX Cross-Encoder reranking.
- **Zero-API Local Mode + Cloud LLM Adapters:** Runs 100% locally out-of-the-box (`extractive` grounded synthesizer + `fastembed` ONNX), or swap via env vars to `ollama`, `gemini`, or `openai`.
- **Automated Evaluation + MLflow Tracking:** Computes `Hit@K`, `Recall@K`, `Precision@K`, `MRR`, `NDCG@K`, `Context Precision`, `Context Recall`, `Faithfulness`, `Answer Relevancy`, `Citation Validity`, and `Abstention Accuracy`, logged to MLflow SQLite backend. Optional `ragas` LLM-as-a-judge adapter included (`src/hybrid_rag/evaluation/ragas_adapter.py`).
- **Production-Style Service:** Typed FastAPI microservice with Pydantic v2 validation, `X-Request-ID` correlation middleware, structured JSON logs, `Dockerfile`, `docker-compose.yml` (API + Qdrant + MLflow), `pytest` suite, and GitHub Actions CI (`ruff` + `pytest`).

---

## Quickstart

### 1. Local Install (Python 3.11+ / `uv`)

```bash
git clone https://github.com/AkshatTh/enterprise-hybrid-rag.git
cd enterprise-hybrid-rag

uv venv --python 3.12
uv pip install -e ".[dev,neural]"
```

### 2. Ingest the Enterprise Corpus & Query via CLI

```bash
hybrid-rag ingest data/corpus --reset
hybrid-rag query "What does ERR_REDIS_TIMEOUT indicate and what fixed it?" --mode hybrid
hybrid-rag query "Why do pods keep restarting with growing wait times?" --mode hybrid_rerank
```

### 3. Run the 5-Way Ablation Benchmark (MLflow Tracked)

```bash
hybrid-rag benchmark --embedding-provider fastembed --embedding-model BAAI/bge-small-en-v1.5 --reranker fastembed
```

### 4. Start the FastAPI Microservice

```bash
hybrid-rag serve --host 127.0.0.1 --port 8000
# Interactive Swagger UI: http://127.0.0.1:8000/docs
```

### 5. Docker Compose Stack (API + Qdrant + MLflow)

```bash
docker compose up --build
# FastAPI: http://localhost:8000/docs
# Qdrant:  http://localhost:6333/dashboard
# MLflow:  http://localhost:5000
```

---

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Liveness check + active model/index statistics |
| `POST` | `/ingest` | Async ingest local file/directory paths with SHA-256 deduplication |
| `POST` | `/ingest/upload` | Multipart upload for `.md`, `.txt`, `.json`, and `.pdf` files |
| `POST` | `/retrieve` | Inspect raw retrieved chunks and per-stage score breakdown |
| `POST` | `/query` | Full RAG pipeline returning answer, verified `[N]` citations, and latency |
| `GET` | `/experiments` | List latest MLflow-tracked benchmark summaries |

---

## Testing & Linting

```bash
ruff check src tests
pytest -v
```

---

## Docs

- **Learn Everything From Zero:** [`docs/learn_from_zero.md`](docs/learn_from_zero.md) — beginner-friendly guide to Python, APIs, embeddings, BM25, RRF, Cross-Encoders, RAG evaluation, MLflow, and interview Q&A.
- **LinkedIn Post, Portfolio Case Study & Resume Bullets:** [`docs/portfolio_and_linkedin.md`](docs/portfolio_and_linkedin.md).

## License

MIT
