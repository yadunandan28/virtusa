"""
search/hybrid_search.py
=========================
PURPOSE:
    Orchestrates the complete retrieval pipeline for one user query:

        1. Embed query        → 1536-dim vector (OpenAI)
        2. Vector search      → top 20 semantic matches (ChromaDB)
        3. BM25 search        → top 20 keyword matches (rank-bm25)
        4. RRF fusion         → top 40 combined candidates
        5. Cross-encoder rerank → top 5 precision-ranked results

    This is called by the LangGraph RetrievalNode in Phase 4.
    It returns RankedResult objects ready to be formatted as LLM context.

RBAC ENFORCEMENT:
    Every stage enforces access control:
        - Vector search:   ChromaDB metadata filter (pre-filter)
        - BM25 search:     Post-filter after scoring
        - Reranker:        Does not change RBAC (candidates already filtered)
        - Post-retrieval:  AccessController.check_document_access() double-checks

    No chunk can reach the LLM unless it passes all three RBAC layers.

PERFORMANCE (approximate):
    Embedding:     ~100ms  (OpenAI API call)
    Vector search: ~10ms   (ChromaDB in-process)
    BM25 search:   ~5ms    (pure Python)
    RRF fusion:    <1ms
    Reranking:     ~50ms   (local cross-encoder, 40 pairs)
    Total:         ~170ms  per query

TUNING KNOBS (all configurable):
    n_vector:    Number of vector search candidates (default 20)
    n_bm25:      Number of BM25 candidates (default 20)
    n_fusion:    Max candidates after RRF (default 40)
    top_k:       Final results after reranking (default 5)
"""

from dataclasses import dataclass
from typing import List, Optional

from config.logging_config import get_logger
from embeddings.embedding_service import embedding_service
from rbac.access_control import AccessContext, access_controller
from search.bm25_index import bm25_index
from search.reranker import RankedResult, reranker
from search.rrf_fusion import reciprocal_rank_fusion
from search.vector_store import vector_store

logger = get_logger(__name__)

# Default pipeline parameters
N_VECTOR  = 20    # vector search candidates
N_BM25    = 20    # BM25 candidates
N_FUSION  = 40    # max candidates after RRF
TOP_K     = 5     # final results after reranking


@dataclass
class SearchRequest:
    """
    Input to the hybrid search pipeline.

    Fields:
        query:          The user's question (cleaned/normalised)
        access_context: Built by LangGraph RBACNode — contains user_role,
                        allowed_sensitivity, metadata_filter etc.
        n_vector:       Override default vector candidate count
        n_bm25:         Override default BM25 candidate count
        top_k:          Override default final result count
        content_types:  Optional filter e.g. ["text", "table_summary"]
    """
    query:          str
    access_context: AccessContext
    n_vector:       int = N_VECTOR
    n_bm25:         int = N_BM25
    top_k:          int = TOP_K
    content_types:  Optional[List[str]] = None


@dataclass
class SearchResponse:
    """
    Output from the hybrid search pipeline.

    Fields:
        results:         Final ranked results (ready for LLM context)
        query:           Original query string
        total_vector:    Number of vector candidates before fusion
        total_bm25:      Number of BM25 candidates before fusion
        total_fused:     Number of candidates after RRF
        embedding_ms:    Time to embed query (milliseconds)
        retrieval_ms:    Time for vector + BM25 search
        rerank_ms:       Time for cross-encoder reranking
        total_ms:        Total wall-clock time
    """
    results:      List[RankedResult]
    query:        str
    total_vector: int   = 0
    total_bm25:   int   = 0
    total_fused:  int   = 0
    embedding_ms: float = 0.0
    retrieval_ms: float = 0.0
    rerank_ms:    float = 0.0
    total_ms:     float = 0.0

    @property
    def top_result(self) -> Optional[RankedResult]:
        return self.results[0] if self.results else None


class HybridSearch:
    """
    Full retrieval pipeline: embed → vector → BM25 → RRF → rerank.

    Usage (from LangGraph RetrievalNode):
        search = HybridSearch()

        request = SearchRequest(
            query          = "What is the AML suspicious transaction threshold?",
            access_context = rbac_node_output.access_context,
        )
        response = search.search(request)

        for result in response.results:
            print(result.rerank_score, result.content[:100])
    """

    def search(self, request: SearchRequest) -> SearchResponse:
        """
        Runs the full hybrid search pipeline.

        Args:
            request: SearchRequest with query + access context

        Returns:
            SearchResponse with ranked results and timing metadata
        """
        import time

        ctx         = request.access_context
        total_start = time.time()

        # Step 1 — Embed the query
        t0              = time.time()
        query_embed     = embedding_service.embed_query(request.query)
        embedding_ms    = (time.time() - t0) * 1000

        # Step 2 — Get allowed sensitivity levels from role definition
        from rbac.roles import get_role
        try:
            role_def = get_role(ctx.user_role)
            allowed_sensitivity = list(role_def.allowed_sensitivity)
        except ValueError:
            logger.error("hybrid_search_unknown_role", role=ctx.user_role)
            return SearchResponse(results=[], query=request.query)

        # Step 3 — Vector search (ChromaDB with RBAC filter)
        t0 = time.time()
        vector_results = vector_store.semantic_search(
            query_embedding     = query_embed.embedding,
            user_role           = ctx.user_role,
            allowed_sensitivity = allowed_sensitivity,
            n_results           = request.n_vector,
            content_types       = request.content_types,
        )

        # Step 4 — BM25 keyword search (in-memory with RBAC post-filter)
        bm25_results = bm25_index.search(
            query               = request.query,
            user_role           = ctx.user_role,
            allowed_sensitivity = allowed_sensitivity,
            n_results           = request.n_bm25,
            content_types       = request.content_types,
        )
        retrieval_ms = (time.time() - t0) * 1000

        # Step 5 — RRF fusion
        fused = reciprocal_rank_fusion(
            vector_results = vector_results,
            bm25_results   = bm25_results,
            top_n          = N_FUSION,
        )

        # Step 6 — Cross-encoder reranking
        t0 = time.time()
        ranked = reranker.rerank(
            query      = request.query,
            candidates = fused,
            top_k      = request.top_k,
        )
        rerank_ms = (time.time() - t0) * 1000

        # Step 7 — Post-retrieval RBAC double-check
        safe_results = []
        for result in ranked:
            if access_controller.check_document_access(
                user_role              = ctx.user_role,
                document_allowed_roles = result.metadata.get("allowed_roles", []),
                document_sensitivity   = result.metadata.get("sensitivity_level", "Internal"),
            ):
                safe_results.append(result)
            else:
                logger.warning(
                    "hybrid_search_post_rbac_blocked",
                    chunk_id  = result.chunk_id,
                    user_role = ctx.user_role,
                )

        total_ms = (time.time() - total_start) * 1000

        logger.info(
            "hybrid_search_complete",
            user_role    = ctx.user_role,
            query_len    = len(request.query),
            vector_hits  = len(vector_results),
            bm25_hits    = len(bm25_results),
            fused        = len(fused),
            final        = len(safe_results),
            total_ms     = round(total_ms, 1),
        )

        return SearchResponse(
            results      = safe_results,
            query        = request.query,
            total_vector = len(vector_results),
            total_bm25   = len(bm25_results),
            total_fused  = len(fused),
            embedding_ms = round(embedding_ms, 1),
            retrieval_ms = round(retrieval_ms, 1),
            rerank_ms    = round(rerank_ms, 1),
            total_ms     = round(total_ms, 1),
        )


# Module-level singleton
hybrid_search = HybridSearch()