"""Pluggable LLM providers: Extractive (zero-API offline), OpenAI, Gemini, and Ollama."""

from __future__ import annotations

import re
from typing import Protocol

import httpx

from hybrid_rag.generation.prompts import ABSTENTION_TEXT, SYSTEM_PROMPT
from hybrid_rag.models import SearchResult
from hybrid_rag.retrieval.bm25 import tokenize_technical

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


class LLMProvider(Protocol):
    """Protocol implemented by all generation backends."""

    provider_name: str
    model_name: str

    def generate(self, question: str, results: list[SearchResult]) -> str: ...


class ExtractiveGroundedLLM:
    """Deterministic extractive synthesizer producing cited answers with zero external APIs.

    Selects the highest-overlap evidence lines/sentences (plus matching table rows
    or commands) directly from the retrieved chunks, guaranteeing 100% faithfulness
    and letting the evaluation harness run fully offline and reproducibly.
    """

    def __init__(self, max_sentences: int = 4, min_overlap: float = 0.22) -> None:
        self.provider_name = "extractive"
        self.model_name = "extractive-evidence-v1"
        self.max_sentences = max_sentences
        self.min_overlap = min_overlap

    def _split_candidates(self, content: str) -> list[str]:
        lines: list[str] = []
        for raw in _SENTENCE_SPLIT_RE.split(content):
            cleaned = raw.strip()
            if not cleaned:
                continue
            if cleaned.startswith("[Document:") and cleaned.endswith("]"):
                continue
            if cleaned.startswith("```") or cleaned.startswith("| :---"):
                continue
            if len(cleaned) < 12:
                continue
            lines.append(cleaned)
        return lines

    def generate(self, question: str, results: list[SearchResult]) -> str:
        if not results:
            return ABSTENTION_TEXT

        q_tokens = set(tokenize_technical(question))
        if not q_tokens:
            return ABSTENTION_TEXT

        scored_items: list[tuple[float, int, str]] = []
        seen_text: set[str] = set()

        for cite_idx, res in enumerate(results, start=1):
            candidates = self._split_candidates(res.chunk.content)
            # Mild rank prior so higher-ranked chunks break ties cleanly
            rank_bonus = 0.08 / cite_idx
            for cand in candidates:
                norm_cand = cand.lower()
                if norm_cand in seen_text:
                    continue
                c_tokens = set(tokenize_technical(cand))
                if not c_tokens:
                    continue
                overlap_count = len(q_tokens & c_tokens)
                if overlap_count == 0:
                    continue
                coverage = overlap_count / len(q_tokens)
                density = overlap_count / max(1, min(len(c_tokens), 24))
                score = 0.65 * coverage + 0.35 * density + rank_bonus
                scored_items.append((score, cite_idx, cand))
                seen_text.add(norm_cand)

        if not scored_items:
            return ABSTENTION_TEXT

        scored_items.sort(key=lambda item: item[0], reverse=True)
        best_score = scored_items[0][0]
        if best_score < self.min_overlap:
            return ABSTENTION_TEXT

        # Also check that top hit shares meaningful token overlap with question
        q_exact_hits = set()
        for _, _, cand in scored_items[: self.max_sentences]:
            q_exact_hits.update(q_tokens & set(tokenize_technical(cand)))
        if len(q_exact_hits) / len(q_tokens) < 0.25 and len(q_tokens) >= 3:
            return ABSTENTION_TEXT

        selected = scored_items[: self.max_sentences]
        lines = [f"- {text} [{cite_idx}]" for _, cite_idx, text in selected]
        return "\n".join(lines)


class OpenAILLM:
    """OpenAI-compatible `/chat/completions` adapter (OpenAI, Groq, vLLM, Azure-compatible)."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required when llm_provider='openai'.")
        self.provider_name = "openai"
        self.model_name = model_name
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(self, question: str, results: list[SearchResult]) -> str:
        from hybrid_rag.generation.prompts import build_grounded_prompt

        prompt = build_grounded_prompt(question, results)
        with httpx.Client(timeout=45.0) as client:
            resp = client.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model_name,
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                },
            )
            resp.raise_for_status()
            return str(resp.json()["choices"][0]["message"]["content"]).strip()


class GeminiLLM:
    """Google Gemini REST API adapter."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-2.0-flash",
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required when llm_provider='gemini'.")
        self.provider_name = "gemini"
        self.model_name = model_name
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(self, question: str, results: list[SearchResult]) -> str:
        from hybrid_rag.generation.prompts import build_grounded_prompt

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_name}:generateContent?key={self.api_key}"
        )
        prompt = build_grounded_prompt(question, results)
        with httpx.Client(timeout=45.0) as client:
            resp = client.post(
                url,
                json={
                    "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                    "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                    "generationConfig": {
                        "temperature": self.temperature,
                        "maxOutputTokens": self.max_tokens,
                    },
                },
            )
            resp.raise_for_status()
            data = resp.json()
            return str(data["candidates"][0]["content"]["parts"][0]["text"]).strip()


class OllamaLLM:
    """Local Ollama `/api/chat` adapter."""

    def __init__(
        self,
        model_name: str = "llama3.2",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.0,
    ) -> None:
        self.provider_name = "ollama"
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature

    def generate(self, question: str, results: list[SearchResult]) -> str:
        from hybrid_rag.generation.prompts import build_grounded_prompt

        prompt = build_grounded_prompt(question, results)
        with httpx.Client(timeout=90.0) as client:
            resp = client.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model_name,
                    "stream": False,
                    "options": {"temperature": self.temperature},
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                },
            )
            resp.raise_for_status()
            return str(resp.json()["message"]["content"]).strip()


def create_llm_provider(
    provider: str,
    model_name: str = "gpt-4o-mini",
    openai_api_key: str = "",
    gemini_api_key: str = "",
    openai_base_url: str = "https://api.openai.com/v1",
    ollama_base_url: str = "http://localhost:11434",
    temperature: float = 0.0,
    max_tokens: int = 512,
) -> LLMProvider:
    """Factory creating the configured LLM backend."""
    if provider == "extractive":
        return ExtractiveGroundedLLM()
    if provider == "openai":
        return OpenAILLM(
            api_key=openai_api_key,
            model_name=model_name,
            base_url=openai_base_url,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    if provider == "gemini":
        return GeminiLLM(
            api_key=gemini_api_key,
            model_name=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    if provider == "ollama":
        return OllamaLLM(
            model_name=model_name,
            base_url=ollama_base_url,
            temperature=temperature,
        )
    raise ValueError(f"Unsupported LLM provider: {provider}")
