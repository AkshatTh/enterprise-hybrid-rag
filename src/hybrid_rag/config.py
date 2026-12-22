"""Typed application configuration using pydantic-settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central runtime configuration loaded from env vars or `.env`."""

    model_config = SettingsConfigDict(
        env_prefix="HYBRID_RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_name: str = "Enterprise Hybrid-RAG Engine"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    json_logs: bool = False

    # Vector & lexical storage
    qdrant_mode: Literal["local", "memory", "remote"] = "local"
    qdrant_path: str = "./storage/qdrant"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "enterprise_docs"
    bm25_index_path: str = "./storage/bm25_index.json"

    # Chunking
    chunk_strategy: Literal["structure_aware", "fixed"] = "structure_aware"
    chunk_size: int = Field(default=750, ge=100, le=4000)
    chunk_overlap: int = Field(default=120, ge=0, le=1000)

    # Embeddings
    embedding_provider: Literal["fastembed", "tfidf_svd", "openai", "ollama"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = Field(default=384, ge=32, le=4096)

    # Retrieval & Reranking
    top_k_dense: int = Field(default=15, ge=1, le=100)
    top_k_bm25: int = Field(default=15, ge=1, le=100)
    top_k_final: int = Field(default=5, ge=1, le=25)
    rrf_k: int = Field(default=60, ge=1, le=200)
    dense_weight: float = Field(default=1.0, ge=0.0, le=5.0)
    bm25_weight: float = Field(default=1.0, ge=0.0, le=5.0)
    reranker_provider: Literal["fastembed", "lexical", "none"] = "fastembed"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # Generation
    llm_provider: Literal["extractive", "openai", "gemini", "ollama"] = "extractive"
    llm_model: str = "gpt-4o-mini"
    ollama_base_url: str = "http://localhost:11434"
    openai_base_url: str = "https://api.openai.com/v1"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=1.5)
    llm_max_tokens: int = Field(default=512, ge=64, le=4096)
    min_retrieval_score_for_answer: float = Field(default=0.08, ge=0.0, le=1.0)

    # Experiment tracking
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"
    mlflow_experiment_name: str = "enterprise-hybrid-rag"
    eval_results_dir: str = "./artifacts"

    # Optional provider keys read directly without prefix
    openai_api_key: str = Field(default="", validation_alias="OPENAI_API_KEY")
    gemini_api_key: str = Field(default="", validation_alias="GEMINI_API_KEY")

    def ensure_runtime_dirs(self) -> None:
        """Create local directories needed for storage and evaluation outputs."""
        if self.qdrant_mode == "local":
            Path(self.qdrant_path).mkdir(parents=True, exist_ok=True)
        Path(self.bm25_index_path).parent.mkdir(parents=True, exist_ok=True)
        Path(self.eval_results_dir).mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton settings instance."""
    return Settings()
