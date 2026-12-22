"""Async ingestion orchestration with deduplication and dual-index synchronization."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from hybrid_rag.ingestion.chunker import chunk_document
from hybrid_rag.ingestion.parsers import discover_files, parse_files_async
from hybrid_rag.models import Chunk, ChunkStrategy, Document, IngestResponse

logger = logging.getLogger(__name__)


class IndexTarget(Protocol):
    """Protocol implemented by the hybrid index manager."""

    def reset(self) -> None: ...
    def index_chunks(self, chunks: list[Chunk]) -> int: ...
    def existing_doc_hashes(self) -> set[str]: ...


class IngestionPipeline:
    """Orchestrates discovery -> async parsing -> deduplication -> chunking -> indexing."""

    def __init__(
        self,
        index_target: IndexTarget,
        chunk_strategy: ChunkStrategy = "structure_aware",
        chunk_size: int = 750,
        chunk_overlap: int = 120,
        on_chunks_ready: Callable[[list[Chunk]], None] | None = None,
    ) -> None:
        self._index = index_target
        self.chunk_strategy = chunk_strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._on_chunks_ready = on_chunks_ready

    async def ingest_paths(
        self,
        paths: list[str | Path],
        chunk_strategy: ChunkStrategy | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        reset_index: bool = False,
    ) -> IngestResponse:
        """Ingest one or more files/directories into the configured indices."""
        t0 = time.perf_counter()
        strategy = chunk_strategy or self.chunk_strategy
        size = chunk_size or self.chunk_size
        overlap = chunk_overlap if chunk_overlap is not None else self.chunk_overlap

        if reset_index:
            self._index.reset()

        files = discover_files(paths)
        base_dir = Path(paths[0]) if len(paths) == 1 and Path(paths[0]).is_dir() else None
        docs, errors = await parse_files_async(files, base_dir=base_dir)

        seen_hashes = set() if reset_index else self._index.existing_doc_hashes()
        new_docs: list[Document] = []
        skipped = 0
        for doc in docs:
            if doc.content_hash in seen_hashes:
                skipped += 1
                continue
            seen_hashes.add(doc.content_hash)
            new_docs.append(doc)

        all_chunks: list[Chunk] = []
        for doc in new_docs:
            doc_chunks = chunk_document(
                doc,
                strategy=strategy,
                chunk_size=size,
                chunk_overlap=overlap,
            )
            all_chunks.extend(doc_chunks)

        if self._on_chunks_ready and all_chunks:
            self._on_chunks_ready(all_chunks)

        indexed = self._index.index_chunks(all_chunks) if all_chunks else 0
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        logger.info(
            "Ingestion finished",
            extra={
                "documents_processed": len(new_docs),
                "documents_skipped": skipped,
                "chunks_indexed": indexed,
                "chunk_strategy": strategy,
                "elapsed_ms": round(elapsed_ms, 2),
            },
        )
        return IngestResponse(
            documents_processed=len(new_docs),
            documents_skipped=skipped,
            chunks_indexed=indexed,
            chunk_strategy=strategy,
            elapsed_ms=round(elapsed_ms, 2),
            errors=errors,
        )
