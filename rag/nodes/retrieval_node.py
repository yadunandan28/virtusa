"""
rag/nodes/retrieval_node.py
----------------------------
Node 4 — RetrievalNode

Responsibilities
----------------
* Call hybrid_search.search(SearchRequest) with the sanitised query and the
  AccessContext built by RBACNode.
* Handle empty results gracefully (sets error_code=NO_RESULTS, not an exception).
* Writes: retrieved_chunks, retrieval_ms, error, error_code

The Phase 3 HybridSearch pipeline is:
  embed (~100 ms) → vector (20) → BM25 (20) → RRF (40) → rerank (top 5)
  → post-RBAC check
Total ~170 ms.
"""

from __future__ import annotations

import time
from typing import Any, List, Optional

from config.logging_config import get_logger
from rag.state import RAGState

logger = get_logger(__name__)


def retrieval_node(state: RAGState) -> RAGState:
    """LangGraph node — calls hybrid_search, writes retrieved_chunks."""
    t0 = time.monotonic()
    query: str = state.get("sanitised_query", state.get("query", ""))
    access_context: Optional[Any] = state.get("access_context")
    user_id: str = state.get("user_id", "anonymous")

    log = logger.bind(node="RetrievalNode", user_id=user_id)
    log.info("retrieval.start", query_preview=query[:80])

    # ── Import singletons lazily ────────────────────────────────────────────
    try:
        from search.hybrid_search import hybrid_search, SearchRequest
    except ImportError as exc:
        log.error("retrieval.import_error", error=str(exc))
        return {
            **state,
            "retrieved_chunks": [],
            "retrieval_ms": 0.0,
            "error": "Search subsystem unavailable.",
            "error_code": "LLM_ERROR",
        }

    # ── Build SearchRequest ────────────────────────────────────────────────
    search_request = SearchRequest(
        query=query,
        access_context=access_context,
    )

    # ── Execute search ─────────────────────────────────────────────────────
    try:
        search_response = hybrid_search.search(search_request)
    except Exception as exc:
        log.error("retrieval.search_error", error=str(exc))
        return {
            **state,
            "retrieved_chunks": [],
            "retrieval_ms": 0.0,
            "error": f"Search failed: {exc}",
            "error_code": "LLM_ERROR",
        }

    chunks: List[Any] = search_response.results  # List[RankedResult]
    retrieval_ms = (time.monotonic() - t0) * 1_000

    log.info(
        "retrieval.done",
        n_chunks=len(chunks),
        retrieval_ms=round(retrieval_ms, 2),
    )

    # ── Graceful empty result ──────────────────────────────────────────────
    if not chunks:
        return {
            **state,
            "retrieved_chunks": [],
            "retrieval_ms": retrieval_ms,
            "error": (
                "No relevant documents were found for your query. "
                "Please try rephrasing or contact your knowledge base administrator."
            ),
            "error_code": "NO_RESULTS",
        }

    return {
        **state,
        "retrieved_chunks": chunks,
        "retrieval_ms": retrieval_ms,
        "error": None,
        "error_code": None,
    }