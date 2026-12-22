"""Sparse lexical BM25 index with technical-identifier-aware tokenization and persistence."""

from __future__ import annotations

import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from hybrid_rag.models import Chunk, SearchResult

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "to",
        "in",
        "is",
        "are",
        "was",
        "were",
        "for",
        "on",
        "with",
        "as",
        "by",
        "at",
        "from",
        "that",
        "this",
        "it",
        "be",
        "can",
        "do",
        "does",
        "how",
        "what",
        "when",
        "where",
        "which",
        "why",
    }
)

# Keeps error codes, flags, versions, and snake_case identifiers intact.
_TECH_TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_\-./:]*")


def tokenize_technical(text: str) -> list[str]:
    """Tokenize IT/engineering text while preserving exact codes and identifiers.

    Example: `ERR_REDIS_TIMEOUT on HTTP-503` emits both `err_redis_timeout` and
    its split sub-tokens (`err`, `redis`, `timeout`, `http`, `503`) so both exact
    and partial technical queries match cleanly.
    """
    tokens: list[str] = []
    for raw in _TECH_TOKEN_RE.findall(text.lower()):
        cleaned = raw.strip(".,:;!?()[]{}\"'`")
        if not cleaned or cleaned in _STOPWORDS:
            continue
        tokens.append(cleaned)
        # Also index sub-tokens of hyphen/underscore/slash identifiers for recall
        if any(sep in cleaned for sep in ("_", "-", "/", ":")):
            for part in re.split(r"[_\-/:.]", cleaned):
                if part and len(part) > 1 and part not in _STOPWORDS:
                    tokens.append(part)
    return tokens


class BM25Index:
    """In-memory BM25Okapi index with JSON disk persistence."""

    def __init__(self, index_path: str | Path | None = None) -> None:
        self.index_path = Path(index_path) if index_path else None
        self._chunks: list[Chunk] = []
        self._chunk_ids: set[str] = set()
        self._doc_hashes: set[str] = set()
        self._tokenized_corpus: list[list[str]] = []
        self._bm25: BM25Okapi | None = None
        if self.index_path and self.index_path.exists():
            self.load(self.index_path)

    def reset(self) -> None:
        self._chunks = []
        self._chunk_ids = set()
        self._doc_hashes = set()
        self._tokenized_corpus = []
        self._bm25 = None
        if self.index_path and self.index_path.exists():
            self.index_path.unlink()

    def _rebuild(self) -> None:
        if self._tokenized_corpus:
            self._bm25 = BM25Okapi(self._tokenized_corpus)
        else:
            self._bm25 = None

    def add_chunks(self, chunks: list[Chunk], doc_content_hashes: list[str] | None = None) -> int:
        added = 0
        for chunk in chunks:
            if chunk.chunk_id in self._chunk_ids:
                continue
            self._chunks.append(chunk)
            self._chunk_ids.add(chunk.chunk_id)
            self._tokenized_corpus.append(tokenize_technical(chunk.content))
            added += 1
        if doc_content_hashes:
            self._doc_hashes.update(doc_content_hashes)
        if added > 0:
            self._rebuild()
            if self.index_path:
                self.save(self.index_path)
        return added

    def search(
        self,
        query: str,
        top_k: int = 10,
        doc_type_filter: str | None = None,
    ) -> list[SearchResult]:
        if self._bm25 is None or not self._chunks:
            return []
        query_tokens = tokenize_technical(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: float(scores[i]),
            reverse=True,
        )

        results: list[SearchResult] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0.0:
                continue
            chunk = self._chunks[idx]
            if doc_type_filter and chunk.doc_type != doc_type_filter:
                continue
            results.append(
                SearchResult(
                    chunk=chunk,
                    score=score,
                    bm25_score=score,
                    bm25_rank=len(results) + 1,
                    retrieval_sources=["bm25"],
                )
            )
            if len(results) >= top_k:
                break
        return results

    def all_chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def existing_doc_hashes(self) -> set[str]:
        return set(self._doc_hashes)

    def count(self) -> int:
        return len(self._chunks)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "doc_hashes": sorted(self._doc_hashes),
            "chunks": [c.model_dump() for c in self._chunks],
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    def load(self, path: Path) -> None:
        payload = json.loads(path.read_text(encoding="utf-8"))
        self._doc_hashes = set(payload.get("doc_hashes", []))
        self._chunks = [Chunk.model_validate(item) for item in payload.get("chunks", [])]
        self._chunk_ids = {c.chunk_id for c in self._chunks}
        self._tokenized_corpus = [tokenize_technical(c.content) for c in self._chunks]
        self._rebuild()
