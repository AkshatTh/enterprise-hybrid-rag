"""Grounded generation engine with citation verification and pluggable LLM backends."""

from hybrid_rag.generation.engine import RAGEngine
from hybrid_rag.generation.llm import (
    ExtractiveGroundedLLM,
    GeminiLLM,
    LLMProvider,
    OllamaLLM,
    OpenAILLM,
    create_llm_provider,
)
from hybrid_rag.generation.prompts import (
    ABSTENTION_TEXT,
    SYSTEM_PROMPT,
    build_grounded_prompt,
    format_context_blocks,
)

__all__ = [
    "ABSTENTION_TEXT",
    "SYSTEM_PROMPT",
    "ExtractiveGroundedLLM",
    "GeminiLLM",
    "LLMProvider",
    "OllamaLLM",
    "OpenAILLM",
    "RAGEngine",
    "build_grounded_prompt",
    "create_llm_provider",
    "format_context_blocks",
]
