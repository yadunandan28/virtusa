"""
search/rrf_fusion.py
======================
PURPOSE:
    Reciprocal Rank Fusion (RRF) — combines BM25 and vector search
    result lists into a single unified ranking.

ALGORITHM:
    For each chunk that appears in either BM25 or vector results:

        RRF_score(chunk) = Σ  1 / (k + rank_in_list_i)
                          i ∈ {bm25, vector}

    where:
        k = 60  (standard constant, dampens the effect of top ranks)
        rank_in_list_i = 1-based position of this chunk in list i
                         (if chunk not in list i, it contributes 0)

    Chunks appearing at rank 1 in BOTH lists get the highest score.
    Chunks appearing only in one list still benefit from that ranking.

WHY k=60?
    Empirically chosen. Lower k amplifies top-rank differences.
    Higher k makes the fusion more democratic across ranks.
    k=60 is the standard value used in most RAG systems.

WHY RRF OVER SCORE NORMALISATION?
    Score normalisation requires both retrievers to be on the same scale.
    BM25 scores are unbounded floats; cosine similarity is 0–1.
    RRF only uses rank positions — no scale normalisation needed.
    This makes it more robust to score distribution differences.

REFERENCE:
    Cormack, Clarke, Buettcher (2009) — "Reciprocal Rank Fusion outperforms
    Condorcet and individual Rank Learning Methods"
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from config.logging_config import get_logger

logger = get_logger(__name__)

RRF_K = 60   # standard constant


@dataclass
class FusedResult:
    """
    A chunk after RRF fusion — carries both original scores and the fused score.

    Fields:
        chunk_id:       ChromaDB chunk ID
        content:        Text content
        fusion_score:   RRF combined score (higher = more relevant)
        vector_score:   Original cosine similarity (None if not in vector results)
        bm25_score:     Original BM25 score (None if not in BM25 results)
        vector_rank:    1-based rank in vector results (None if not present)
        bm25_rank:      1-based rank in BM25 results (None if not present)
        source_doc_id:  Parent document UUID
        content_type:   text / table_summary / image_caption / image_ocr_text
        metadata:       Full metadata dict
    """
    chunk_id:      str
    content:       str
    fusion_score:  float
    vector_score:  Optional[float]
    bm25_score:    Optional[float]
    vector_rank:   Optional[int]
    bm25_rank:     Optional[int]
    source_doc_id: str
    content_type:  str
    metadata:      dict = field(default_factory=dict)

    @property
    def in_both(self) -> bool:
        """True if this chunk appeared in both BM25 and vector results."""
        return self.vector_rank is not None and self.bm25_rank is not None


def reciprocal_rank_fusion(
    vector_results: list,   # List[VectorSearchResult]
    bm25_results:   list,   # List[BM25SearchResult]
    k:              int = RRF_K,
    top_n:          int = 40,
) -> List[FusedResult]:
    """
    Fuses BM25 and vector search results using Reciprocal Rank Fusion.

    Args:
        vector_results: Ordered list of VectorSearchResult (by cosine similarity)
        bm25_results:   Ordered list of BM25SearchResult (by BM25 score)
        k:              RRF constant (default 60)
        top_n:          Max candidates to return after fusion

    Returns:
        List of FusedResult sorted by fusion_score descending,
        limited to top_n items.
        These are passed to the reranker for final precision scoring.
    """
    # chunk_id → accumulated data
    fused: Dict[str, dict] = {}

    # Process vector results (sorted by cosine similarity, rank starts at 1)
    for rank, result in enumerate(vector_results, start=1):
        cid = result.chunk_id
        if cid not in fused:
            fused[cid] = _init_entry(result)
        fused[cid]["fusion_score"] += 1.0 / (k + rank)
        fused[cid]["vector_score"]  = result.score
        fused[cid]["vector_rank"]   = rank

    # Process BM25 results (sorted by BM25 score, rank starts at 1)
    for rank, result in enumerate(bm25_results, start=1):
        cid = result.chunk_id
        if cid not in fused:
            fused[cid] = _init_entry(result)
        fused[cid]["fusion_score"] += 1.0 / (k + rank)
        fused[cid]["bm25_score"]    = result.bm25_score
        fused[cid]["bm25_rank"]     = rank

    # Build FusedResult list
    results = [
        FusedResult(
            chunk_id      = cid,
            content       = data["content"],
            fusion_score  = data["fusion_score"],
            vector_score  = data.get("vector_score"),
            bm25_score    = data.get("bm25_score"),
            vector_rank   = data.get("vector_rank"),
            bm25_rank     = data.get("bm25_rank"),
            source_doc_id = data["source_doc_id"],
            content_type  = data["content_type"],
            metadata      = data["metadata"],
        )
        for cid, data in fused.items()
    ]

    # Sort by fusion score descending
    results.sort(key=lambda r: r.fusion_score, reverse=True)
    top = results[:top_n]

    # Count how many appeared in both lists
    both_count = sum(1 for r in top if r.in_both)

    logger.info(
        "rrf_fusion_complete",
        vector_results = len(vector_results),
        bm25_results   = len(bm25_results),
        unique_chunks  = len(results),
        in_both        = both_count,
        returned       = len(top),
    )
    return top


def _init_entry(result) -> dict:
    """Creates a new accumulator entry from either a vector or BM25 result."""
    return {
        "content":       result.content,
        "fusion_score":  0.0,
        "vector_score":  None,
        "bm25_score":    None,
        "vector_rank":   None,
        "bm25_rank":     None,
        "source_doc_id": result.source_doc_id,
        "content_type":  result.content_type,
        "metadata":      result.metadata,
    }