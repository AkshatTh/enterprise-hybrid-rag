# Learn Everything From Zero (No Prior AI/ML or Python Assumed)

Welcome! This guide walks you through **every concept** behind `enterprise-hybrid-rag`—starting from total beginner basics all the way to explaining the system confidently in an AI/ML internship interview.

You do not need to memorize everything at once. Read one section per day, open the matching file in this repo, and try the mini-exercise at the end of each section.

---

## Part 1: The Big Picture (What Problem Are We Solving?)

Imagine a new engineer joins a big company like KLA. At 2:00 AM, a server crashes with the error `ERR_REDIS_TIMEOUT`. The answer lives somewhere inside 500 messy internal files: Markdown runbooks, PDF policies, architecture notes, and old JSON incident tickets.

- **Normal chatbot (LLM alone):** Doesn't know *your company's* private docs, so it might guess and make up a convincing fake answer (**hallucination**).
- **Normal search (`Ctrl+F`):** Finds exact words like `ERR_REDIS_TIMEOUT`, but fails if you ask *"Why did auth traffic slow down when cache keys expired together?"* because it doesn't understand meaning.
- **Our system — Enterprise Hybrid-RAG:**
  1. **Reads & slices** company documents carefully (without breaking tables or code).
  2. **Searches two ways at once** (meaning search + exact keyword search).
  3. **Combines & re-ranks** the best clues so the most relevant paragraph is #1.
  4. **Writes an answer with clickable `[1]`, `[2]` citations**—or politely says *"I don't have enough evidence"* when the answer isn't in the docs.
  5. **Grades itself automatically** on 60 test questions and logs every score to a tracking dashboard (**MLflow**).

---

## Part 2: Software Engineering Foundations (Before AI!)

### 1. Python in 5 Minutes
Python is the language of AI/ML because it reads almost like English.
Key building blocks used in this repo:
- **Variables & types:** `chunk_size: int = 750` (stores a whole number; `: int` is a *type hint* telling humans and tools what kind of data belongs there).
- **Lists & dictionaries:** `["a.md", "b.md"]` (ordered list) and `{"score": 0.91}` (key-value lookup table).
- **Functions:** Reusable machines with inputs and outputs: `def add(a: int, b: int) -> int: return a + b`.
- **Classes & Pydantic models:** Blueprints for structured data (`src/hybrid_rag/models.py`). If someone sends bad data (like `top_k = -5`), Pydantic automatically catches the mistake and rejects it cleanly.
- **`async` / `await`:** Lets Python start reading many files or handling many web requests without freezing while waiting on disk or network (`src/hybrid_rag/ingestion/parsers.py`).

### 2. Git & GitHub
- **Repository (repo):** A project folder with a full time-machine history.
- **Commit:** A saved snapshot with a message explaining *why* you changed something (e.g., `feat(retrieval): add Qdrant dense store...`).
- **Push:** Uploading your local commits to GitHub (`github.com/AkshatTh/enterprise-hybrid-rag`).
- **CI (GitHub Actions):** Look at `.github/workflows/ci.yml`. Every time you push code, GitHub rents a temporary computer in the cloud, runs our linter (`ruff`) and all tests (`pytest`), and shows a green checkmark if nothing broke.

### 3. APIs & FastAPI
An **API** (Application Programming Interface) is a waiter between two programs:
- You send an HTTP request like `POST /query` with JSON: `{"question": "What does exit code 137 mean?"}`.
- **FastAPI** (`src/hybrid_rag/api/routes.py`) validates your JSON using Pydantic, runs our RAG engine, and sends back structured JSON with the answer, citations, and latency.
- Bonus: FastAPI automatically generates an interactive web page at `http://localhost:8000/docs` where you can click buttons and test every endpoint in your browser!

### 4. Docker & `docker-compose.yml`
Ever heard *"It works on my laptop, not on the server"*?
- A **Docker container** packages Python + your code + every library into one sealed, reproducible box (`Dockerfile`).
- **`docker-compose.yml`** starts three boxes together with one command (`docker compose up --build`):
  1. `api` (our FastAPI service)
  2. `qdrant` (our vector database)
  3. `mlflow` (our experiment tracking UI)

---

## Part 3: Core AI/ML & RAG Concepts (Step by Step)

### Step 1: Ingestion & Structure-Aware Chunking
**File:** `src/hybrid_rag/ingestion/parsers.py`, `src/hybrid_rag/ingestion/chunker.py`

You can't feed a 200-page PDF into search as one giant blob. You split it into smaller **chunks** (~500–800 characters).
- **Naive fixed-size chunking** blindly cuts every 750 characters—often slicing a Markdown table or bash command in half!
- **Our structure-aware chunker** parses headings, fenced code blocks (`` ``` ``), and tables (`| ... |`), keeps them **intact**, and prepends a breadcrumb like `[Document: Kubernetes CrashLoopBackOff Runbook | Section: Exit Code Reference Matrix]` so the chunk never loses context.

### Step 2: Embeddings & Vector Databases (Dense Search)
**Files:** `src/hybrid_rag/retrieval/embeddings.py`, `src/hybrid_rag/retrieval/vector_store.py`

Computers can't understand English directly—they understand **numbers**.
An **embedding model** (here: `BAAI/bge-small-en-v1.5`) turns a sentence into a list of **384 numbers** (a *vector*). Sentences with similar meanings land close together in that 384-dimensional space:
- `"pod keeps restarting after running out of RAM"`
- `"Kubernetes CrashLoopBackOff OOMKilled exit code 137"`

Even though they share almost no words, their vectors have a high **cosine similarity** (angle close to 0°).
**Qdrant** is the specialized database that stores those vectors and finds the closest matches quickly—even with metadata filters like `doc_type == "runbook"`.

### Step 3: BM25 (Sparse Keyword Search)
**File:** `src/hybrid_rag/retrieval/bm25.py`

Dense embeddings are awesome for meaning, *but* they sometimes blur exact weird strings like `ERR_REDIS_TIMEOUT`, `INC-4021`, or `max_standby_streaming_delay`.
**BM25** is the classic mathematical formula behind traditional search engines:
- Rewards exact rare word matches (high **IDF** = Inverse Document Frequency).
- Stops spammy repetition from cheating (**saturation**).
- Adjusts for short vs long documents (**length normalization**).

Our `tokenize_technical()` function keeps codes like `err_redis_timeout` whole **and** also emits sub-tokens (`err`, `redis`, `timeout`) so both exact and partial queries match!

### Step 4: Reciprocal Rank Fusion (RRF)
**File:** `src/hybrid_rag/retrieval/fusion.py`

Dense search gives scores like `0.78` (between -1 and 1). BM25 gives scores like `14.2` (no upper limit!). You can't just add `0.78 + 14.2`—BM25 would bully dense search.

**RRF** ignores the raw scores and looks only at **ranks** (`1st`, `2nd`, `3rd`...):
$$\text{RRF}(d) = \sum_{r \in \{\text{dense}, \text{bm25}\}} \frac{1}{k + \text{rank}_r(d)}$$
with $k = 60$. A document ranked #2 by *both* dense and BM25 gets a higher combined score than a document ranked #1 by only one retriever!

### Step 5: Cross-Encoder Reranking
**File:** `src/hybrid_rag/retrieval/reranker.py`

Why do search systems have **two stages**?
- **Stage 1 (Bi-Encoder / Dense + BM25):** Fast! Precomputes document vectors ahead of time, so searching 1 million chunks takes milliseconds. Slightly less accurate because the query and document never "look at each other" word-by-word.
- **Stage 2 (Cross-Encoder: `Xenova/ms-marco-MiniLM-L-6-v2`):** Feeds `(question, chunk)` **together** into a neural Transformer so every word in the question attends directly to every word in the chunk. Slower, so we only run it on the top ~15 candidates from RRF—then pick the true top 5!

### Step 6: Grounded Generation, Citations & Abstention
**Files:** `src/hybrid_rag/generation/prompts.py`, `llm.py`, `engine.py`

Once we have the top 5 evidence chunks, we pass them to the generator with strict rules:
1. Answer *only* from the numbered `[1]...[5]` evidence blocks.
2. Put `[N]` inline after every claim.
3. Our `extract_verified_citations()` strips out fake/out-of-range citation numbers like `[99]`.
4. If the evidence score is too low, **abstain** instead of hallucinating!

We support **4 interchangeable backends** behind one clean interface:
- `extractive` (deterministic offline synthesizer—zero API keys needed!)
- `ollama` (free local open-source LLMs like Llama 3.2)
- `gemini` (Google Gemini API)
- `openai` (OpenAI or any compatible server like Groq/vLLM)

### Step 7: Automated Evaluation & MLflow (What Separates Engineers from Tutorial Builders!)
**Files:** `src/hybrid_rag/evaluation/metrics.py`, `runner.py`, `data/eval/golden_qa.json`

Most beginners build a chatbot, ask 3 random questions, say *"looks good!"*, and stop. That is **not** engineering.
Instead, we built a **60-question golden dataset** across 5 categories:
1. `exact_code_or_error` (15) — exact error codes, flags, ticket IDs
2. `semantic_conceptual` (15) — paraphrased questions
3. `table_and_code_lookup` (12) — tests preserved tables & code blocks
4. `multi_hop_or_policy` (12) — combines multiple sections/docs
5. `unanswerable` (6) — verifies the assistant refuses instead of hallucinating

Every time we run `hybrid-rag benchmark`, it tests 5 configurations (**ablation study**—changing one thing at a time to *prove* what helped!):
- **Hit@K:** Did *at least one* right doc appear in the top K results? (1 or 0)
- **Recall@K:** Out of all required docs, what fraction did we find in the top K?
- **MRR (Mean Reciprocal Rank):** If the right doc is #1, score = `1.0`. If #2, `0.5`. If #4, `0.25`. Measures how close to the top it landed!
- **NDCG@K:** Like MRR, but works even when multiple docs are required.
- **Context Precision:** Rewards relevant chunks placed earlier in the top K.
- **Context Recall:** Did the retrieved chunks actually contain the key facts/error codes?
- **Faithfulness:** Are the sentences in the answer actually backed by the retrieved context? (Anti-hallucination!)
- **Answer Relevancy:** Does the answer cover the key facts from the reference answer?
- **Abstention Accuracy:** Did it correctly refuse the 6 unanswerable questions?

**MLflow** logs every run's parameters, metrics, category breakdowns, and full JSON report so you can compare experiments side-by-side (`mlflow ui --backend-store-uri ./mlruns`).

---

## Part 4: Your 7-Day Study Plan (Do This Before Your Interview!)

- **Day 1:** Run `pytest -v` and read `src/hybrid_rag/models.py` + `config.py`. Practice explaining Pydantic validation.
- **Day 2:** Run `hybrid-rag ingest data/corpus --reset` and trace `parsers.py` -> `chunker.py`. Notice how tables stay intact!
- **Day 3:** Read `bm25.py`, `embeddings.py`, and `fusion.py`. Compute one RRF example by hand on paper (`1/(60+1) + 1/(60+2)`).
- **Day 4:** Compare `hybrid-rag query "What does ERR_REDIS_TIMEOUT mean?" --mode dense` vs `--mode bm25` vs `--mode hybrid_rerank`. Watch the scores change!
- **Day 5:** Inspect `artifacts/benchmark_summary.md` and explain *why* hybrid+rerank beats dense-only or fixed-chunking on specific categories.
- **Day 6:** Start the server (`hybrid-rag serve`) and test `/health`, `/retrieve`, and `/query` at `http://127.0.0.1:8000/docs`.
- **Day 7:** Practice answering these 5 classic interview questions out loud:
  1. *"Why didn't you just use vector search alone?"*
  2. *"Why Reciprocal Rank Fusion instead of averaging dense and BM25 scores?"*
  3. *"Why use a Cross-Encoder on top 15 instead of running it on all documents?"*
  4. *"How do you measure if your RAG system actually got better after a change?"*
  5. *"How do you prevent hallucinations when the answer isn't in the knowledge base?"*

---

## Part 5: Next Things to Learn (For AI/ML Internships Beyond RAG)

Once you're comfortable with this project, learn in this order:
1. **NumPy & Pandas basics** (arrays, DataFrames, cleaning missing values, plotting with Matplotlib).
2. **Classical ML with scikit-learn** (train/test split, overfitting, cross-validation, linear/logistic regression, Random Forest, XGBoost, precision/recall/F1/ROC-AUC) — **build Project #2 around this!**
3. **Deep learning intuition** (neurons, loss function, gradient descent, backpropagation, Transformers/attention).
4. **SQL + Docker + Cloud basics** (SELECT/JOIN/GROUP BY, running containers, basic AWS/Azure/GCP concepts).
