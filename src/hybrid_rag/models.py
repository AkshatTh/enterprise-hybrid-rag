"""Core Pydantic domain models shared across ingestion, retrieval, eval, and API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

RetrievalMode = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]
ChunkStrategy = Literal["structure_aware", "fixed"]
QueryCategory = Literal[
    "exact_code_or_error",
    "semantic_conceptual",
    "table_and_code_lookup",
    "multi_hop_or_policy",
    "unanswerable",
]


class Document(BaseModel):
    """Raw parsed document before chunking."""

    doc_id: str
    source: str
    title: str
    doc_type: str
    content: str
    content_hash: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    """Atomic indexed chunk with provenance metadata."""

    chunk_id: str
    doc_id: str
    source: str
    title: str
    doc_type: str
    section: str = "root"
    chunk_index: int
    content: str
    char_count: int
    content_hash: str
    has_table: bool = False
    has_code: bool = False
    chunk_strategy: ChunkStrategy = "structure_aware"
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchResult(BaseModel):
    """Single retrieved chunk with explainable scoring breakdown."""

    chunk: Chunk
    score: float
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    dense_rank: int | None = None
    bm25_rank: int | None = None
    retrieval_sources: list[str] = Field(default_factory=list)


class Citation(BaseModel):
    """Verifiable source reference attached to a generated answer."""

    index: int
    chunk_id: str
    source: str
    title: str
    section: str
    excerpt: str
    score: float


class LatencyBreakdown(BaseModel):
    """Per-stage pipeline latency in milliseconds."""

    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0
    generation_ms: float = 0.0
    total_ms: float = 0.0


class QueryRequest(BaseModel):
    """Incoming query payload for `/query` and `/retrieve`."""

    question: str = Field(min_length=2, max_length=2000)
    mode: RetrievalMode = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=20)
    doc_type_filter: str | None = None


class QueryResponse(BaseModel):
    """Grounded RAG answer with citations and full retrieval trace."""

    request_id: str
    question: str
    answer: str
    abstained: bool = False
    mode: RetrievalMode
    llm_provider: str
    citations: list[Citation] = Field(default_factory=list)
    retrieved: list[SearchResult] = Field(default_factory=list)
    latency: LatencyBreakdown = Field(default_factory=LatencyBreakdown)


class IngestRequest(BaseModel):
    """Directory or file ingestion request."""

    paths: list[str] = Field(default_factory=list)
    chunk_strategy: ChunkStrategy | None = None
    chunk_size: int | None = Field(default=None, ge=100, le=4000)
    chunk_overlap: int | None = Field(default=None, ge=0, le=1000)
    reset_index: bool = False


class IngestResponse(BaseModel):
    """Summary of an ingestion run."""

    documents_processed: int
    documents_skipped: int
    chunks_indexed: int
    chunk_strategy: ChunkStrategy
    elapsed_ms: float
    errors: list[str] = Field(default_factory=list)


class EvalSample(BaseModel):
    """Single golden QA evaluation item."""

    id: str
    question: str
    reference_answer: str
    expected_sources: list[str] = Field(default_factory=list)
    expected_keywords: list[str] = Field(default_factory=list)
    category: QueryCategory = "semantic_conceptual"
    is_answerable: bool = True


class ExperimentConfig(BaseModel):
    """Hyperparameters defining one benchmarked RAG configuration."""

    name: str
    mode: RetrievalMode
    chunk_strategy: ChunkStrategy = "structure_aware"
    chunk_size: int = 750
    chunk_overlap: int = 120
    top_k_dense: int = 15
    top_k_bm25: int = 15
    top_k_final: int = 5
    rrf_k: int = 60
    embedding_provider: str = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_provider: str = "fastembed"
    llm_provider: str = "extractive"


class EvalSampleResult(BaseModel):
    """Metrics recorded for a single evaluation question."""

    id: str
    category: QueryCategory
    is_answerable: bool
    abstained: bool
    retrieved_sources: list[str]
    hit_at_k: float
    recall_at_k: float
    precision_at_k: float
    mrr: float
    ndcg_at_k: float
    context_precision: float
    context_recall: float
    faithfulness: float
    answer_relevancy: float
    citation_validity: float
    latency_ms: float


class EvalSummary(BaseModel):
    """Aggregate benchmark report logged to MLflow and saved as JSON."""

    run_name: str
    mlflow_run_id: str | None = None
    timestamp: str
    config: ExperimentConfig
    num_samples: int
    num_answerable: int
    num_unanswerable: int
    metrics: dict[str, float]
    by_category: dict[str, dict[str, float]]
    samples: list[EvalSampleResult] = Field(default_factory=list)
