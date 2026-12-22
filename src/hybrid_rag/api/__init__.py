"""Typed FastAPI microservice exposing ingestion, hybrid retrieval, RAG, and benchmark reports."""

from hybrid_rag.api.main import app, create_app

__all__ = ["app", "create_app"]
