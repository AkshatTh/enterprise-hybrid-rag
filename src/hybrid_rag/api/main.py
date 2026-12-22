"""FastAPI app factory with lifespan management and structured request logging."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from hybrid_rag import __version__
from hybrid_rag.api.routes import router
from hybrid_rag.config import Settings, get_settings
from hybrid_rag.logging_utils import configure_logging, request_id_ctx
from hybrid_rag.runtime import AppContainer, build_container

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None, container: AppContainer | None = None) -> FastAPI:
    """Create a configured FastAPI application (supports injecting mocks/test containers)."""
    cfg = settings or get_settings()
    configure_logging(level=cfg.log_level, json_logs=cfg.json_logs)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owns_container = container is None
        app_container = container if container is not None else build_container(cfg)
        app.state.container = app_container
        logger.info("Enterprise Hybrid-RAG service ready", extra=app_container.retriever.stats())
        try:
            yield
        finally:
            if owns_container:
                app_container.close()
                logger.info("Enterprise Hybrid-RAG service stopped")

    app = FastAPI(
        title=cfg.app_name,
        version=__version__,
        description=(
            "Internal IT & Engineering knowledge assistant with structure-aware ingestion, "
            "Hybrid Retrieval (Qdrant Dense + BM25 + RRF), Cross-Encoder reranking, "
            "citation-grounded answers, and automated MLflow-tracked evaluations."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def log_requests(request: Request, call_next) -> Response:
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        token = request_id_ctx.set(req_id)
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            request_id_ctx.reset(token)
        response.headers["X-Request-ID"] = req_id
        logger.info(
            "HTTP %s %s -> %s (%.2f ms)",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response

    app.include_router(router)
    return app


app = create_app()
