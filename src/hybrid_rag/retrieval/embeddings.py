"""Pluggable dense embedding providers (FastEmbed ONNX, TF-IDF+SVD, OpenAI, Ollama)."""

from __future__ import annotations

import logging
import math
import threading
from typing import Protocol

import httpx
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

logger = logging.getLogger(__name__)


class EmbeddingProvider(Protocol):
    """Minimal synchronous embedding interface shared by indexing and retrieval."""

    model_name: str
    dimension: int

    def fit(self, texts: list[str]) -> None: ...
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


class TfidfSvdEmbeddingProvider:
    """Lightweight offline dense embedder using TF-IDF + Truncated SVD (LSA).

    Ideal for fast deterministic unit tests, CI environments, and offline baselines.
    """

    def __init__(self, dimension: int = 128) -> None:
        self.model_name = f"tfidf-svd-{dimension}"
        self.requested_dim = dimension
        self.dimension = dimension
        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True,
            token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9_\-./:]*\b",
        )
        self._svd: TruncatedSVD | None = None
        self._fitted = False

    def fit(self, texts: list[str]) -> None:
        if not texts:
            return
        matrix = self._vectorizer.fit_transform(texts)
        n_features = matrix.shape[1]
        n_docs = matrix.shape[0]
        target_dim = min(self.requested_dim, max(1, min(n_features - 1, n_docs)))
        if target_dim >= 1 and n_features > 1:
            self._svd = TruncatedSVD(n_components=target_dim, random_state=42)
            self._svd.fit(matrix)
        else:
            self._svd = None
        self.dimension = self.requested_dim
        self._fitted = True

    def _pad_or_trim(self, arr: np.ndarray) -> np.ndarray:
        if arr.shape[1] < self.requested_dim:
            pad = np.zeros((arr.shape[0], self.requested_dim - arr.shape[1]), dtype=np.float32)
            arr = np.hstack([arr, pad])
        elif arr.shape[1] > self.requested_dim:
            arr = arr[:, : self.requested_dim]
        return _l2_normalize(arr.astype(np.float32))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if not self._fitted:
            self.fit(texts)
        matrix = self._vectorizer.transform(texts)
        dense = self._svd.transform(matrix) if self._svd is not None else matrix.toarray()
        return self._pad_or_trim(dense).tolist()

    def embed_query(self, text: str) -> list[float]:
        if not self._fitted:
            return [0.0] * self.requested_dim
        return self.embed_documents([text])[0]


class FastEmbedProvider:
    """Local neural dense embeddings via ONNX Runtime (`fastembed`, e.g., BAAI/bge-small-en-v1.5)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", dimension: int = 384) -> None:
        self.model_name = model_name
        self.dimension = dimension
        self._model = None
        self._lock = threading.Lock()

    def _ensure_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from fastembed import TextEmbedding

                    logger.info("Loading FastEmbed model: %s", self.model_name)
                    self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def fit(self, texts: list[str]) -> None:  # noqa: ARG002
        return None

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._ensure_model()
        vectors = [np.asarray(vec, dtype=np.float32) for vec in model.embed(texts)]
        if vectors:
            self.dimension = int(vectors[0].shape[0])
        normalized = []
        for v in vectors:
            norm = float(np.linalg.norm(v))
            normalized.append((v / norm).tolist() if norm > 0 else v.tolist())
        return normalized

    def embed_query(self, text: str) -> list[float]:
        model = self._ensure_model()
        if hasattr(model, "query_embed"):
            vec = np.asarray(next(iter(model.query_embed(text))), dtype=np.float32)
        else:
            vec = np.asarray(next(iter(model.embed([text]))), dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        return (vec / norm).tolist() if norm > 0 else vec.tolist()


class OpenAIEmbeddingProvider:
    """Embedding adapter for OpenAI or any OpenAI-compatible `/embeddings` endpoint."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "text-embedding-3-small",
        base_url: str = "https://api.openai.com/v1",
        dimension: int = 1536,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required when embedding_provider='openai'.")
        self.api_key = api_key
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.dimension = dimension

    def fit(self, texts: list[str]) -> None:  # noqa: ARG002
        return None

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                f"{self.base_url}/embeddings",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model_name, "input": texts},
            )
            resp.raise_for_status()
            data = resp.json()["data"]
        ordered = sorted(data, key=lambda item: item["index"])
        vectors = [item["embedding"] for item in ordered]
        if vectors:
            self.dimension = len(vectors[0])
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class OllamaEmbeddingProvider:
    """Local embedding adapter talking to an Ollama HTTP server."""

    def __init__(
        self,
        model_name: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
        dimension: int = 768,
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.dimension = dimension

    def fit(self, texts: list[str]) -> None:  # noqa: ARG002
        return None

    def _embed_one(self, text: str) -> list[float]:
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                f"{self.base_url}/api/embeddings",
                json={"model": self.model_name, "prompt": text},
            )
            resp.raise_for_status()
            vec = resp.json()["embedding"]
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        self.dimension = len(vec)
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


def create_embedding_provider(
    provider: str,
    model_name: str = "BAAI/bge-small-en-v1.5",
    dimension: int = 384,
    openai_api_key: str = "",
    openai_base_url: str = "https://api.openai.com/v1",
    ollama_base_url: str = "http://localhost:11434",
) -> EmbeddingProvider:
    """Factory creating the requested embedding provider."""
    if provider == "fastembed":
        return FastEmbedProvider(model_name=model_name, dimension=dimension)
    if provider == "tfidf_svd":
        return TfidfSvdEmbeddingProvider(dimension=dimension)
    if provider == "openai":
        return OpenAIEmbeddingProvider(
            api_key=openai_api_key,
            model_name=model_name,
            base_url=openai_base_url,
            dimension=dimension,
        )
    if provider == "ollama":
        return OllamaEmbeddingProvider(
            model_name=model_name,
            base_url=ollama_base_url,
            dimension=dimension,
        )
    raise ValueError(f"Unsupported embedding provider: {provider}")
