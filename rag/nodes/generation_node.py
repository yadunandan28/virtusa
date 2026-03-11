"""
rag/nodes/generation_node.py
-----------------------------
Node 6 — GenerationNode

LLM provider : GPT-4o via OpenAI API  (dev / demo)
Streaming    : Yes — tokens are yielded and joined into state["response"]

The node calls the OpenAI Chat Completions API with stream=True, collects
all delta tokens into a single string, and stores the result on the state.
Streaming is transparent to the graph — the joined response string is what
downstream nodes (CitationNode, AuditNode) operate on.

For a real streaming UI the caller can wrap graph.stream() and forward the
OpenAI stream object; see graph.py for the streaming helper.

Writes: response, generation_ms, error, error_code
"""

from __future__ import annotations

import time
from typing import Iterator, Optional

from config.logging_config import get_logger
from rag.prompts import build_system_prompt, build_user_message
from rag.state import RAGState

logger = get_logger(__name__)

# ── Model configuration ────────────────────────────────────────────────────
MODEL_NAME: str = "gpt-4o"
TEMPERATURE: float = 0.0          # Deterministic — banking requires consistency
MAX_TOKENS: int = 1_024           # Answer length cap


def _stream_completion(
    system_prompt: str,
    user_message: str,
    api_key: str,
) -> Iterator[str]:
    """
    Yield token strings from the OpenAI streaming chat completion.

    Separated from the node function so it can be tested independently and
    so callers can consume the iterator directly for real-time UI streaming.
    """
    import openai  # local import — avoids hard dep at module load time

    client = openai.OpenAI(api_key=api_key)
    stream = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        stream=True,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
    )
    for chunk in stream:
        delta = chunk.choices[0].delta
        if delta and delta.content:
            yield delta.content


def generation_node(state: RAGState) -> RAGState:
    """LangGraph node — calls GPT-4o (streaming), writes response."""
    t0 = time.monotonic()
    query: str = state.get("sanitised_query", state.get("query", ""))
    llm_context: str = state.get("llm_context", "")
    query_domain: Optional[str] = state.get("query_domain", "general")
    user_id: str = state.get("user_id", "anonymous")

    log = logger.bind(node="GenerationNode", user_id=user_id, model=MODEL_NAME)
    log.info("generation.start", domain=query_domain)

    # ── Load API key ───────────────────────────────────────────────────────
    try:
        from config.settings import settings
        api_key: str = settings.openai_api_key
        if not api_key:
            raise ValueError("OPENAI_API_KEY is not set in environment.")
    except Exception as exc:
        log.error("generation.config_error", error=str(exc))
        return {
            **state,
            "response": "",
            "generation_ms": 0.0,
            "error": "LLM configuration error — API key missing.",
            "error_code": "LLM_ERROR",
        }

    # ── Build prompts ──────────────────────────────────────────────────────
    system_prompt = build_system_prompt(query_domain)
    user_message = build_user_message(query, llm_context)

    # ── Stream completion ──────────────────────────────────────────────────
    try:
        tokens: list[str] = []
        for token in _stream_completion(system_prompt, user_message, api_key):
            tokens.append(token)
        response_text = "".join(tokens)
    except Exception as exc:
        log.error("generation.api_error", error=str(exc))
        return {
            **state,
            "response": "",
            "generation_ms": 0.0,
            "error": f"LLM call failed: {exc}",
            "error_code": "LLM_ERROR",
        }

    generation_ms = (time.monotonic() - t0) * 1_000
    log.info(
        "generation.done",
        response_chars=len(response_text),
        generation_ms=round(generation_ms, 2),
    )

    return {
        **state,
        "response": response_text,
        "generation_ms": generation_ms,
        "error": None,
        "error_code": None,
    }