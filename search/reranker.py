"""
search/reranker.py
====================
PURPOSE:
    Cross-encoder reranker that rescores the fused BM25+vector candidates
    before the final top-k is sent to the LLM.

WHY RERANKING?
    Vector search and BM25 use "bi-encoder" models — they embed query and
    document independently and compare with cosine similarity.
    This is fast but loses context: the model never sees query+document together.

    A cross-encoder sees (query, document) as a pair and outputs a relevance
    score 0–1. It's more accurate but too slow to run on all chunks.

    The two-stage pipeline:
        Stage 1 (recall):   BM25 + vector → top 40 candidates (fast)
        Stage 2 (precision): Cross-encoder → reranked top 5–10 (slower but precise)

MODEL: cross-encoder/ms-marco-MiniLM-L-6-v2
    - Free, runs locally, no API calls
    - ~80MB model, loads once on first use
    - Optimised for relevance scoring (trained on MS MARCO passage ranking)
    - Inference: ~20ms per pair on CPU (1000 pairs/sec)

FALLBACK: SCORE_PASSTHROUGH MODE
    If sentence-transformers is not installed, the reranker passes through
    the fusion scores unchanged. This allows the rest of the pipeline to
    work even without the reranker installed.

BANKING CONTEXT:
    For production, fine-tune on banking query-answer pairs for better
    precision on domain-specific terminology.
"""

from dataclasses import dataclass
from typing import List, Optional

from config.logging_config import get_logger

logger = get_logger(__name__)

RERANKER_MODEL    = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_TOP_K     = 5    # number of results to return after reranking
RERANKER_BATCH    = 32   # cross-encoder batch size


@dataclass
class RankedResult:
    """
    A search result after cross-encoder reranking.

    Fields:
        chunk_id:       ChromaDB chunk ID
        content:        Text content of the chunk
        rerank_score:   Cross-encoder relevance score (0.0–1.0)
        fusion_score:   Pre-reranking RRF fusion score
        source_doc_id:  Parent document UUID
        content_type:   text / table_summary / image_caption / image_ocr_text
        metadata:       Full metadata dict for RBAC post-check
    """
    chunk_id:      str
    content:       str
    rerank_score:  float
    fusion_score:  float
    source_doc_id: str
    content_type:  str
    metadata:      dict


class Reranker:
    """
    Cross-encoder reranker using sentence-transformers.

    Usage (called by HybridSearch after RRF fusion):
        reranker = Reranker()
        top_results = reranker.rerank(
            query      = "What is the wire transfer daily limit for retail customers?",
            candidates = fused_candidates,   # List[FusedResult]
            top_k      = 5,
        )

    The reranker converts each (query, chunk_content) pair into a
    relevance score and re-sorts the candidates.
    """

    def __init__(self):
        self._model = None   # lazy-loaded

    def _get_model(self):
        """Lazy-load the cross-encoder model on first use."""
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(RERANKER_MODEL)
                logger.info("reranker_model_loaded", model=RERANKER_MODEL)
            except ImportError:
                logger.warning(
                    "reranker_unavailable",
                    reason="sentence-transformers not installed",
                    fallback="score_passthrough",
                )
                self._model = "passthrough"
        return self._model

    def rerank(
        self,
        query:      str,
        candidates: list,   # List[FusedResult] from rrf_fusion.py
        top_k:      int = DEFAULT_TOP_K,
    ) -> List[RankedResult]:
        """
        Reranks candidates using cross-encoder relevance scoring.

        Args:
            query:      The original user query string
            candidates: List of FusedResult objects from RRF fusion
            top_k:      Number of results to return

        Returns:
            List of RankedResult, sorted by rerank_score descending,
            limited to top_k items.
        """
        if not candidates:
            return []

        model = self._get_model()

        # Passthrough mode: return top_k by fusion score
        if model == "passthrough":
            return self._passthrough(candidates, top_k)

        # Build (query, content) pairs for the cross-encoder
        pairs = [(query, c.content) for c in candidates]

        # Score in batches
        scores = []
        for i in range(0, len(pairs), RERANKER_BATCH):
            batch       = pairs[i:i + RERANKER_BATCH]
            batch_scores = model.predict(batch)
            scores.extend(batch_scores)

        # Assemble ranked results
        ranked = []
        for candidate, score in zip(candidates, scores):
            # Sigmoid to normalise score to 0–1 range
            normalised_score = self._sigmoid(float(score))
            ranked.append(RankedResult(
                chunk_id      = candidate.chunk_id,
                content       = candidate.content,
                rerank_score  = normalised_score,
                fusion_score  = candidate.fusion_score,
                source_doc_id = candidate.source_doc_id,
                content_type  = candidate.content_type,
                metadata      = candidate.metadata,
            ))

        # Sort by rerank score descending
        ranked.sort(key=lambda r: r.rerank_score, reverse=True)
        top = ranked[:top_k]

        logger.info(
            "reranker_complete",
            input_count  = len(candidates),
            output_count = len(top),
            top_score    = round(top[0].rerank_score, 4) if top else 0,
        )
        return top

    def _passthrough(self, candidates: list, top_k: int) -> List[RankedResult]:
        """Returns top_k candidates by fusion_score when model unavailable."""
        sorted_candidates = sorted(
            candidates, key=lambda c: c.fusion_score, reverse=True
        )
        return [
            RankedResult(
                chunk_id      = c.chunk_id,
                content       = c.content,
                rerank_score  = c.fusion_score,
                fusion_score  = c.fusion_score,
                source_doc_id = c.source_doc_id,
                content_type  = c.content_type,
                metadata      = c.metadata,
            )
            for c in sorted_candidates[:top_k]
        ]

    @staticmethod
    def _sigmoid(x: float) -> float:
        """
        Sigmoid normalisation: maps any float to (0, 1).
        Input is clipped to ±35 to prevent float64 saturation
        (exp(35) ~ 1.6e15, stays within float64 range, result stays
        strictly between 0.0 and 1.0 for all practical cross-encoder scores).
        """
        import math
        x = max(-35.0, min(35.0, x))
        return 1.0 / (1.0 + math.exp(-x))


# Module-level singleton
reranker = Reranker()