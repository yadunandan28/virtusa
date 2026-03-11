"""
rag/graph.py
------------
LangGraph StateGraph assembly for the AI Banking Knowledge Assistant.

Graph topology (9 nodes, conditional edges)
-------------------------------------------

  [START]
     │
     ▼
  InputValidationNode ──(invalid)──► ResponseNode ──► [END]
     │ (valid)
     ▼
  ClassifierNode
     │
     ▼
  RBACNode ──(denied)──► AuditNode ──► ResponseNode ──► [END]
     │ (allowed)
     ▼
  RetrievalNode ──(no results)──► AuditNode ──► ResponseNode ──► [END]
     │ (results found)
     ▼
  ContextBuilderNode
     │
     ▼
  GenerationNode ──(llm error)──► ResponseNode ──► [END]
     │ (ok)
     ▼
  CitationNode
     │
     ▼
  AuditNode
     │
     ▼
  ResponseNode
     │
     ▼
  [END]

Usage
-----
    from rag.graph import build_graph, run_query

    graph = build_graph()

    # Synchronous (returns final_response dict)
    result = run_query(graph, query="What is the SAR filing threshold?",
                       user_id="u123", user_role="AML", session_id="s456")

    # Streaming (yields (event_type, data) tuples)
    for event_type, data in stream_query(graph, ...):
        ...
"""

from __future__ import annotations

from typing import Any, Dict, Generator, Optional, Tuple

from langgraph.graph import StateGraph, END

from config.logging_config import get_logger
from rag.state import RAGState
from rag.nodes.input_validation_node import input_validation_node
from rag.nodes.classifier_node import classifier_node
from rag.nodes.rbac_node import rbac_node
from rag.nodes.retrieval_node import retrieval_node
from rag.nodes.context_builder_node import context_builder_node
from rag.nodes.generation_node import generation_node
from rag.nodes.citation_node import citation_node
from rag.nodes.audit_node import audit_node
from rag.nodes.response_node import response_node

logger = get_logger(__name__)

# ── Node name constants (avoid magic strings in edge conditions) ───────────
N_INPUT_VALIDATION = "input_validation"
N_CLASSIFIER = "classifier"
N_RBAC = "rbac"
N_RETRIEVAL = "retrieval"
N_CONTEXT_BUILDER = "context_builder"
N_GENERATION = "generation"
N_CITATION = "citation"
N_AUDIT = "audit"
N_RESPONSE = "response"


# ── Conditional edge functions ─────────────────────────────────────────────

def _route_after_validation(state: RAGState) -> str:
    """After InputValidationNode: skip to response if invalid."""
    if not state.get("is_valid", False):
        return N_RESPONSE
    return N_CLASSIFIER


def _route_after_rbac(state: RAGState) -> str:
    """After RBACNode: go to audit+response if domain denied."""
    if not state.get("domain_allowed", False):
        return N_AUDIT
    return N_RETRIEVAL


def _route_after_retrieval(state: RAGState) -> str:
    """After RetrievalNode: go to audit+response if no chunks found."""
    if state.get("error_code") == "NO_RESULTS" or not state.get("retrieved_chunks"):
        return N_AUDIT
    return N_CONTEXT_BUILDER


def _route_after_generation(state: RAGState) -> str:
    """After GenerationNode: skip citation if LLM failed."""
    if state.get("error_code") == "LLM_ERROR":
        return N_RESPONSE
    return N_CITATION


# ── Graph builder ──────────────────────────────────────────────────────────

def build_graph() -> Any:
    """
    Assemble and compile the LangGraph StateGraph.

    Returns a compiled graph object with a .invoke() and .stream() interface.
    """
    builder = StateGraph(RAGState)

    # ── Register nodes ─────────────────────────────────────────────────────
    builder.add_node(N_INPUT_VALIDATION, input_validation_node)
    builder.add_node(N_CLASSIFIER, classifier_node)
    builder.add_node(N_RBAC, rbac_node)
    builder.add_node(N_RETRIEVAL, retrieval_node)
    builder.add_node(N_CONTEXT_BUILDER, context_builder_node)
    builder.add_node(N_GENERATION, generation_node)
    builder.add_node(N_CITATION, citation_node)
    builder.add_node(N_AUDIT, audit_node)
    builder.add_node(N_RESPONSE, response_node)

    # ── Entry point ────────────────────────────────────────────────────────
    builder.set_entry_point(N_INPUT_VALIDATION)

    # ── Edges ──────────────────────────────────────────────────────────────
    # Conditional: validation outcome
    builder.add_conditional_edges(
        N_INPUT_VALIDATION,
        _route_after_validation,
        {N_CLASSIFIER: N_CLASSIFIER, N_RESPONSE: N_RESPONSE},
    )

    # Linear: classifier always goes to rbac
    builder.add_edge(N_CLASSIFIER, N_RBAC)

    # Conditional: RBAC outcome
    builder.add_conditional_edges(
        N_RBAC,
        _route_after_rbac,
        {N_RETRIEVAL: N_RETRIEVAL, N_AUDIT: N_AUDIT},
    )

    # Conditional: retrieval outcome
    builder.add_conditional_edges(
        N_RETRIEVAL,
        _route_after_retrieval,
        {N_CONTEXT_BUILDER: N_CONTEXT_BUILDER, N_AUDIT: N_AUDIT},
    )

    # Linear: context builder always goes to generation
    builder.add_edge(N_CONTEXT_BUILDER, N_GENERATION)

    # Conditional: generation outcome
    builder.add_conditional_edges(
        N_GENERATION,
        _route_after_generation,
        {N_CITATION: N_CITATION, N_RESPONSE: N_RESPONSE},
    )

    # Linear: citation → audit → response → END
    builder.add_edge(N_CITATION, N_AUDIT)
    builder.add_edge(N_AUDIT, N_RESPONSE)
    builder.add_edge(N_RESPONSE, END)

    logger.info("graph.compiled", nodes=9)
    return builder.compile()


# ── Convenience helpers ────────────────────────────────────────────────────

def run_query(
    graph: Any,
    query: str,
    user_id: str,
    user_role: str,
    session_id: str,
) -> Dict[str, Any]:
    """
    Run the full RAG pipeline synchronously.

    Returns the final_response dict from ResponseNode.
    """
    initial_state: RAGState = {
        "query": query,
        "user_id": user_id,
        "user_role": user_role,
        "session_id": session_id,
        # initialise list / optional fields to avoid KeyError in nodes
        "retrieved_chunks": [],
        "citations": [],
        "error": None,
        "error_code": None,
        "audit_id": None,
    }
    final_state = graph.invoke(initial_state)
    return final_state.get("final_response", {})


def stream_query(
    graph: Any,
    query: str,
    user_id: str,
    user_role: str,
    session_id: str,
) -> Generator[Tuple[str, Any], None, None]:
    """
    Run the RAG pipeline with LangGraph streaming.

    Yields (node_name, state_snapshot) tuples as each node completes.
    Callers interested in token-level streaming can inspect the OpenAI
    stream inside GenerationNode directly; at the graph level, streaming
    granularity is per-node.
    """
    initial_state: RAGState = {
        "query": query,
        "user_id": user_id,
        "user_role": user_role,
        "session_id": session_id,
        "retrieved_chunks": [],
        "citations": [],
        "error": None,
        "error_code": None,
        "audit_id": None,
    }
    for event in graph.stream(initial_state):
        for node_name, state_snapshot in event.items():
            yield node_name, state_snapshot


# ── Module-level compiled singleton (optional convenience) ─────────────────
# Lazily initialised — import the graph only when first accessed.
_graph_instance: Optional[Any] = None


def get_graph() -> Any:
    """Return the cached compiled graph, building it on first call."""
    global _graph_instance
    if _graph_instance is None:
        _graph_instance = build_graph()
    return _graph_instance