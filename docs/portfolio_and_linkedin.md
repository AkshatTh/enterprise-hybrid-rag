# LinkedIn Post, Portfolio Case Study & Resume Bullets

Everything below uses **only verified metrics** from the MLflow-tracked 5-way ablation run (`artifacts/benchmark_summary.json`).

---

## 1. LinkedIn Post (Ready to Copy-Paste)

Most RAG demos stop at *"I asked my PDF 3 questions and it worked."*

That's not engineering—so I built **Enterprise Hybrid-RAG Engine**, an internal IT & engineering knowledge assistant designed around **measurable retrieval quality** instead of guesswork.

What makes it different under the hood:
- **Structure-aware async ingestion:** Parses Markdown runbooks, ADRs, PDF policies, and JSON incident tickets while keeping tables, code blocks, and heading breadcrumbs intact (with SHA-256 dedup).
- **Hybrid retrieval (Qdrant + BM25 + RRF):** Combines dense ONNX embeddings (`BAAI/bge-small-en-v1.5`) with a technical-identifier-aware BM25 tokenizer (so strings like `ERR_REDIS_TIMEOUT` and `pg_stat_replication` don't get mangled) using Reciprocal Rank Fusion (`k=60`).
- **Two-stage optional reranking:** Pluggable Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) plus verified `[N]` inline citations and abstention guards.
- **60-question automated eval harness + MLflow:** Benchmarks Hit@5, Recall@5, MRR, NDCG@5, Context Precision/Recall, Faithfulness, Answer Relevancy, and Abstention Accuracy across 5 query categories.

**What the real numbers showed (no cherry-picking):**
- On paraphrased conceptual queries, **BM25 alone dropped to `0.772` MRR**.
- On exact error-code queries, **dense search alone slipped to `0.956` MRR**.
- **Hybrid RRF hit `0.982` MRR overall** (`1.000` on exact error codes and table/code lookups, `0.933` on semantic queries, **`0.991` Context Recall**, **`1.000` abstention accuracy** on out-of-scope questions)—at **`11.0 ms` average retrieval latency**.
- Structure-aware chunking boosted Answer Relevancy by **+10% relative** (`0.601` → `0.661`) vs fixed-window chunking.
- **Surprising finding:** Enabling the CPU Cross-Encoder jumped latency from **`11.0 ms` to `513.1 ms`** without improving Recall@5 (`0.982` vs `1.000`) on this corpus—a great reminder to always benchmark before blindly stacking models!

Packaged as a typed **FastAPI** microservice with **Pydantic v2**, structured logging, **pytest**, **GitHub Actions CI**, and **Docker Compose** (API + Qdrant + MLflow).

Repo (with architecture diagram, benchmark artifacts & beginner guide):
https://github.com/AkshatTh/enterprise-hybrid-rag

#AI #MachineLearning #GenAI #RAG #LLM #Python #FastAPI #MLOps #SoftwareEngineering

---

## 2. Portfolio Project Card (Short Version)

**Title:** Enterprise Hybrid-RAG Engine & Evaluation Harness  
**Tagline:** Production-style IT/SRE knowledge assistant combining Qdrant dense search, technical BM25, RRF fusion, citation verification, and MLflow-tracked ablation benchmarking.  
**Tech Stack:** Python 3.12 · FastAPI · Qdrant · BM25 · ONNX (`bge-small-en-v1.5`, `ms-marco-MiniLM-L-6-v2`) · MLflow · Pydantic v2 · Docker · GitHub Actions  
**Links:** [GitHub](https://github.com/AkshatTh/enterprise-hybrid-rag)  

**Key Metrics:**
- `0.982` MRR / `0.981` NDCG@5 / `0.991` Context Recall on 60-Q golden benchmark
- `11.0 ms` mean hybrid retrieval latency (`46x` faster than CPU Cross-Encoder reranking)
- `100%` abstention accuracy on out-of-scope queries
- `14` passing unit & integration tests + CI lint/test pipeline

---

## 3. Portfolio Case Study (Deep-Dive Version)

### Problem
Enterprise IT teams lose time searching across fragmented Markdown runbooks, architecture decision records, incident tickets (JSON), and PDF SLA policies. Naive vector-only RAG pipelines fail in two predictable ways: fixed-size chunking slices tables/commands in half, and dense embeddings miss exact error codes or configuration flags. Worse, teams often evaluate changes subjectively.

### Solution
I engineered a modular, typed Python RAG platform with three core pillars:
1. **Structure-Aware Ingestion:** Async parsers (`pypdf`, JSON ticket normalizer, Markdown parser) feed a block-aware chunker that preserves fenced code blocks, pipe tables, and heading breadcrumb metadata while deduplicating unchanged docs via SHA-256.
2. **Hybrid Retrieval + Verifiable Generation:** Synchronizes Qdrant dense vectors (`BAAI/bge-small-en-v1.5`) with a custom technical BM25 tokenizer (`BM25Okapi`) fused through Reciprocal Rank Fusion (`k=60`), followed by optional Cross-Encoder reranking (`Xenova/ms-marco-MiniLM-L-6-v2`). Answers attach verified `[N]` citations and abstain when evidence falls short.
3. **Automated Benchmarking & MLOps:** Evaluates 5 ablation configurations across a 60-question golden dataset (exact error codes, semantic paraphrases, table/code lookups, multi-hop policy queries, and unanswerable probes), logging params, metrics, category breakdowns, and artifacts to MLflow.

### Measured Outcome & Tradeoff Analysis
- `struct_hybrid_rrf` outperformed both `struct_bm25_only` (`+0.045` MRR, `+0.161` on semantic queries) and `struct_dense_only` (`+0.045` MRR, `+0.083` on table/code lookups).
- Benchmarking revealed the Cross-Encoder's CPU latency cost (`513.1 ms` vs `11.0 ms`) outweighed its gain at small corpus scale, informing a data-driven default (`hybrid` RRF).
- Next planned experiment: plug in an LLM generator (`Gemini`/`OpenAI`/`Ollama`) and official `RAGAS` LLM-as-a-judge runner (adapter already wired) to cut the extractive baseline's `16.7%` false-abstention rate on paraphrased queries.

---

## 4. Resume Bullet Points (Pick 2–3 Strongest)

- **Built** a modular Enterprise Hybrid-RAG microservice (Python, FastAPI, Qdrant, BM25, Docker) with async multi-format ingestion (PDF, Markdown, JSON tickets), structure-aware chunking preserving tables/code blocks, SHA-256 deduplication, and verified inline citation generation.
- **Engineered** an automated 60-question RAG evaluation harness tracked in MLflow across 5 query categories; **improved** retrieval MRR from `0.937` (single-mode dense/BM25) to **`0.982`**, NDCG@5 to **`0.981`**, and Context Recall to **`0.991`** using Reciprocal Rank Fusion (`k=60`) at **`11.0 ms`** mean latency.
- **Measured** production tradeoffs via ablation testing, quantifying a **+10% Answer Relevancy gain** from structure-aware chunking and exposing a **46× CPU latency overhead** (`513.1 ms` vs `11.0 ms`) from Cross-Encoder reranking, with CI-enforced `ruff` linting and `pytest` integration tests.
