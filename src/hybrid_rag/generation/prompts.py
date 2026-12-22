"""Prompt templates enforcing grounded citations and safe abstention."""

from __future__ import annotations

from hybrid_rag.models import SearchResult

ABSTENTION_TEXT = (
    "I do not have enough verified evidence in the indexed enterprise documentation "
    "to answer this question reliably."
)

SYSTEM_PROMPT = (
    "You are an internal enterprise IT & Engineering knowledge assistant. "
    "Answer the user's question strictly using the provided numbered context blocks. "
    "Cite every factual claim inline using square brackets like [1] or [2]. "
    "Preserve exact error codes, CLI commands, and config values verbatim. "
    "If the provided context does not contain enough information to answer, reply EXACTLY with: "
    f"'{ABSTENTION_TEXT}'"
)


def format_context_blocks(results: list[SearchResult]) -> str:
    """Render retrieved chunks as numbered evidence blocks for the LLM."""
    blocks: list[str] = []
    for idx, res in enumerate(results, start=1):
        c = res.chunk
        blocks.append(f"[{idx}] Source: {c.source} | Section: {c.section}\n{c.content}")
    return "\n\n---\n\n".join(blocks)


def build_grounded_prompt(question: str, results: list[SearchResult]) -> str:
    """Build user prompt pairing retrieved context blocks with the question."""
    context = format_context_blocks(results)
    return (
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}\n\n"
        "INSTRUCTIONS: Provide a concise, technically accurate answer grounded only in the "
        "context above with inline [N] citations."
    )
