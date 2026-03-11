"""
search/bm25_index.py
======================
PURPOSE:
    BM25 keyword search over the ingested document chunks.

    BM25 (Best Match 25) is a classic probabilistic ranking function that
    scores documents by term frequency + inverse document frequency.
    It's particularly good at:
        - Exact term matching ("BSR circular 2024/115")
        - Rare banking-specific terms ("FATF", "NOSTRO", "SWIFT GPI")
        - Short keyword queries where dense vectors underperform

    BM25 + Vector RRF fusion consistently outperforms either alone.
    This is why we keep BM25 even though we have OpenAI embeddings.

LIBRARY: rank-bm25
    Pure Python — no server, no infrastructure.
    BM25Okapi variant (standard BM25 used by Elasticsearch).

ARCHITECTURE:
    The index is rebuilt in memory when the search service starts.
    All chunks are loaded from ChromaDB (documents field) into a list.
    The BM25 model tokenises and indexes them.

    For production with >500k chunks, consider:
        - Persisting the index to disk (pickle)
        - Incremental index updates instead of full rebuilds
        - Elasticsearch for true distributed BM25

RBAC:
    BM25 itself doesn't understand metadata.
    We store allowed_roles and sensitivity_level alongside each indexed chunk,
    then filter AFTER scoring — only RBAC-allowed results are returned.

TOKEN NORMALISATION:
    Lowercase + split on whitespace and punctuation.
    No stemming — banking terms like "AML", "KYC", "SWIFT" should not be stemmed.
"""

import re
from dataclasses import dataclass
from typing import Dict, List, Optional

from config.logging_config import get_logger

logger = get_logger(__name__)

# Minimum BM25 score to include in results (filters pure noise)
MIN_BM25_SCORE = 0.01


@dataclass
class BM25Chunk:
    """
    An indexed chunk stored alongside the BM25 model.
    Mirrors the fields needed for RBAC filtering and result assembly.
    """
    chunk_id:          str
    content:           str
    source_doc_id:     str
    content_type:      str
    allowed_roles:     List[str]
    sensitivity_level: str
    department:        str  = "General"
    document_type:     str  = "general"
    page_number:       int  = 0
    chunk_index:       int  = 0


@dataclass
class BM25SearchResult:
    """
    A single result from BM25 search.

    Fields:
        chunk_id:      ChromaDB chunk ID
        content:       Text content
        bm25_score:    Raw BM25 score (higher = better keyword match)
        source_doc_id: Parent document UUID
        content_type:  text / table_summary / image_caption / image_ocr_text
        metadata:      Full chunk metadata dict
    """
    chunk_id:      str
    content:       str
    bm25_score:    float
    source_doc_id: str
    content_type:  str
    metadata:      Dict


class BM25Index:
    """
    In-memory BM25 keyword index over all active document chunks.

    Lifecycle:
        1. Call build(chunks) once at startup (or after ingestion batch)
        2. Call search(query, user_role, ...) for each query
        3. Call rebuild() after ingestion to pick up new chunks

    Usage:
        from search.bm25_index import BM25Index, BM25Chunk

        index = BM25Index()
        index.build([
            BM25Chunk(chunk_id="c1", content="AML policy ...", ...),
            BM25Chunk(chunk_id="c2", content="Wire transfer SOP ...", ...),
        ])
        results = index.search(
            query    = "AML suspicious transaction threshold",
            user_role = "AML",
            allowed_sensitivity = ["Public", "Internal", "Restricted"],
        )
    """

    def __init__(self):
        self._bm25_model = None     # rank_bm25.BM25Okapi instance
        self._chunks: List[BM25Chunk] = []
        self._tokenised: List[List[str]] = []

    def build(self, chunks: List[BM25Chunk]) -> None:
        """
        Builds the BM25 index from a list of chunks.
        Replaces any existing index.

        Args:
            chunks: All active chunks from ChromaDB
        """
        from rank_bm25 import BM25Okapi

        self._chunks    = chunks
        self._tokenised = [self._tokenise(c.content) for c in chunks]
        self._bm25_model = BM25Okapi(self._tokenised)

        logger.info(
            "bm25_index_built",
            chunk_count = len(chunks),
        )

    def search(
        self,
        query:               str,
        user_role:           str,
        allowed_sensitivity: List[str],
        n_results:           int = 20,
        content_types:       Optional[List[str]] = None,
    ) -> List[BM25SearchResult]:
        """
        Keyword search with RBAC post-filter.

        Steps:
            1. Tokenise query
            2. Score all chunks via BM25
            3. Filter by RBAC (allowed_roles, sensitivity, is_active implied)
            4. Sort by score descending, return top n_results

        Args:
            query:               Raw query string
            user_role:           e.g. "AML"
            allowed_sensitivity: e.g. ["Public", "Internal", "Restricted"]
            n_results:           max results to return
            content_types:       optional filter on content_type

        Returns:
            List of BM25SearchResult, sorted by bm25_score descending
        """
        if self._bm25_model is None or not self._chunks:
            logger.warning("bm25_search_on_empty_index")
            return []

        query_tokens = self._tokenise(query)
        if not query_tokens:
            return []

        scores = self._bm25_model.get_scores(query_tokens)

        results = []
        for i, score in enumerate(scores):
            if score < MIN_BM25_SCORE:
                continue

            chunk = self._chunks[i]

            # RBAC filter
            if not self._passes_rbac(chunk, user_role, allowed_sensitivity):
                continue

            if content_types and chunk.content_type not in content_types:
                continue

            results.append(BM25SearchResult(
                chunk_id      = chunk.chunk_id,
                content       = chunk.content,
                bm25_score    = float(score),
                source_doc_id = chunk.source_doc_id,
                content_type  = chunk.content_type,
                metadata      = {
                    "source_doc_id":    chunk.source_doc_id,
                    "content_type":     chunk.content_type,
                    "allowed_roles":    chunk.allowed_roles,
                    "sensitivity_level": chunk.sensitivity_level,
                    "department":       chunk.department,
                    "document_type":    chunk.document_type,
                    "page_number":      chunk.page_number,
                    "chunk_index":      chunk.chunk_index,
                },
            ))

        # Sort by BM25 score descending
        results.sort(key=lambda r: r.bm25_score, reverse=True)
        top = results[:n_results]

        logger.info(
            "bm25_search_complete",
            query_tokens = len(query_tokens),
            total_scored = len(self._chunks),
            rbac_passed  = len(results),
            returned     = len(top),
        )
        return top

    def index_size(self) -> int:
        """Returns number of chunks in the index."""
        return len(self._chunks)

    def is_built(self) -> bool:
        """True if the index has been built at least once."""
        return self._bm25_model is not None

    @staticmethod
    def _tokenise(text: str) -> List[str]:
        """
        Tokenises text for BM25 indexing/querying.

        Rules:
        - Lowercase
        - Split on whitespace and punctuation
        - Keep alphanumeric tokens and known banking acronyms
        - No stemming (preserves "AML", "KYC", "SWIFT")
        - Filter single-character tokens (noise)
        """
        text   = text.lower()
        tokens = re.split(r"[\s\.,;:!?()\[\]{}'\"\/\\]+", text)
        return [t for t in tokens if len(t) > 1]

    @staticmethod
    def _passes_rbac(
        chunk:               BM25Chunk,
        user_role:           str,
        allowed_sensitivity: List[str],
    ) -> bool:
        """Returns True if this user role may see this chunk."""
        role_ok        = user_role in chunk.allowed_roles
        sensitivity_ok = chunk.sensitivity_level in allowed_sensitivity
        return role_ok and sensitivity_ok


# Module-level singleton
bm25_index = BM25Index()