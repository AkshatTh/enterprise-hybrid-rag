"""Composition root wiring configuration into runtime components."""

from __future__ import annotations

from dataclasses import dataclass

from hybrid_rag.config import Settings
from hybrid_rag.generation.engine import RAGEngine
from hybrid_rag.generation.llm import create_llm_provider
from hybrid_rag.ingestion.pipeline import IngestionPipeline
from hybrid_rag.retrieval.bm25 import BM25Index
from hybrid_rag.retrieval.embeddings import create_embedding_provider
from hybrid_rag.retrieval.reranker import create_reranker
from hybrid_rag.retrieval.retriever import HybridRetriever
from hybrid_rag.retrieval.vector_store import QdrantVectorStore


@dataclass
class AppContainer:
    """Holds initialized services for FastAPI routes and CLI commands."""

    settings: Settings
    vector_store: QdrantVectorStore
    bm25_index: BM25Index
    retriever: HybridRetriever
    ingestion: IngestionPipeline
    rag_engine: RAGEngine

    def close(self) -> None:
        self.vector_store.close()


def build_container(settings: Settings) -> AppContainer:
    """Construct all application dependencies from typed `Settings`."""
    settings.ensure_runtime_dirs()

    embedder = create_embedding_provider(
        provider=settings.embedding_provider,
        model_name=settings.embedding_model,
        dimension=settings.embedding_dim,
        openai_api_key=settings.openai_api_key,
        openai_base_url=settings.openai_base_url,
        ollama_base_url=settings.ollama_base_url,
    )
    vector_store = QdrantVectorStore(
        collection_name=settings.qdrant_collection,
        mode=settings.qdrant_mode,
        path=settings.qdrant_path,
        url=settings.qdrant_url,
        vector_dim=embedder.dimension,
    )
    bm25_path = None if settings.qdrant_mode == "memory" else settings.bm25_index_path
    bm25_index = BM25Index(index_path=bm25_path)
    reranker = create_reranker(
        provider=settings.reranker_provider,
        model_name=settings.reranker_model,
    )
    retriever = HybridRetriever(
        vector_store=vector_store,
        bm25_index=bm25_index,
        embedding_provider=embedder,
        reranker=reranker,
        top_k_dense=settings.top_k_dense,
        top_k_bm25=settings.top_k_bm25,
        rrf_k=settings.rrf_k,
        dense_weight=settings.dense_weight,
        bm25_weight=settings.bm25_weight,
    )
    ingestion = IngestionPipeline(
        index_target=retriever,
        chunk_strategy=settings.chunk_strategy,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    llm = create_llm_provider(
        provider=settings.llm_provider,
        model_name=settings.llm_model,
        openai_api_key=settings.openai_api_key,
        gemini_api_key=settings.gemini_api_key,
        openai_base_url=settings.openai_base_url,
        ollama_base_url=settings.ollama_base_url,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
    )
    rag_engine = RAGEngine(
        retriever=retriever,
        llm=llm,
        min_retrieval_score=settings.min_retrieval_score_for_answer,
    )
    return AppContainer(
        settings=settings,
        vector_store=vector_store,
        bm25_index=bm25_index,
        retriever=retriever,
        ingestion=ingestion,
        rag_engine=rag_engine,
    )
