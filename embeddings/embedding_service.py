"""
embeddings/embedding_service.py
=================================
PURPOSE:
    Converts text into dense vector embeddings using OpenAI's
    text-embedding-3-small model.

    Designed for three use cases:
        1. Ingestion  — embed text/table/image chunks before writing to ChromaDB
        2. Query      — embed the user's question before retrieval
        3. Reranking  — not used here; CrossEncoder handles reranking

MODEL CHOICE: text-embedding-3-small
    - Dimension: 1536
    - Cost: $0.02 per 1M tokens (~free for a bank's internal doc volume)
    - Accuracy: sufficient for internal domain search
    - Latency: ~100ms for a single embed, batching amortises this

BATCHING:
    OpenAI allows up to 2048 inputs per API call. We batch at 500 to
    stay well within limits and avoid timeout on large docs.

CACHING:
    A simple in-memory SHA-256 cache avoids re-embedding the same text
    across ingestion retries or test runs. Production should use Redis.

RETRY:
    Exponential backoff on rate-limit (429) and transient errors (500/503).
    Uses tenacity — 3 retries, 2s→8s backoff.
"""

import hashlib
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from config.logging_config import get_logger
from config.settings import settings

logger = get_logger(__name__)

EMBEDDING_MODEL    = "text-embedding-3-small"
EMBEDDING_DIM      = 1536
BATCH_SIZE         = 500          # max inputs per OpenAI API call
MAX_RETRIES        = 3
BACKOFF_BASE_SECS  = 2            # doubles on each retry: 2, 4, 8


@dataclass
class EmbeddingResult:
    """
    Wraps the output of a single embedding call.

    Fields:
        text:       The original input text
        embedding:  1536-dimensional float vector
        token_count: Approximate token count (from API usage field)
        cached:     True if this result came from the in-memory cache
        model:      Model used (always text-embedding-3-small here)
    """
    text:        str
    embedding:   List[float]
    token_count: int   = 0
    cached:      bool  = False
    model:       str   = EMBEDDING_MODEL

    @property
    def dimension(self) -> int:
        return len(self.embedding)


@dataclass
class BatchEmbeddingResult:
    """
    Wraps the output of a batch embedding call.

    Fields:
        results:         List of EmbeddingResult, one per input text
        total_tokens:    Total tokens consumed across all inputs
        cache_hits:      Number of results served from cache
        api_calls:       Number of actual OpenAI API calls made
        elapsed_seconds: Wall-clock time for the batch
    """
    results:         List[EmbeddingResult]
    total_tokens:    int   = 0
    cache_hits:      int   = 0
    api_calls:       int   = 0
    elapsed_seconds: float = 0.0

    @property
    def embeddings(self) -> List[List[float]]:
        """Shortcut: list of raw embedding vectors in input order."""
        return [r.embedding for r in self.results]


class EmbeddingService:
    """
    Manages all text-to-vector embedding for the banking RAG system.

    Usage (ingestion):
        service = EmbeddingService()
        result  = service.embed_batch(["Wire transfer limit is $50,000", ...])
        vectors = result.embeddings   # [[0.01, -0.34, ...], ...]

    Usage (query):
        service  = EmbeddingService()
        q_result = service.embed_query("What is the wire transfer daily limit?")
        vector   = q_result.embedding  # [0.01, -0.34, ...]

    The service is stateless between calls except for the in-memory cache.
    For production, replace _cache with a Redis-backed cache.
    """

    def __init__(self):
        self._cache: Dict[str, List[float]] = {}   # sha256(text) → embedding
        self._client = None                         # lazy-loaded OpenAI client

    def _get_client(self):
        """Lazy-load the OpenAI client so tests can mock it easily."""
        if self._client is None:
            import openai
            self._client = openai.OpenAI(api_key=settings.openai_api_key)
        return self._client

    def embed_query(self, text: str) -> EmbeddingResult:
        """
        Embeds a single query string.
        Used by the retrieval node at query time.

        Args:
            text: The user's question (already cleaned/normalised)

        Returns:
            EmbeddingResult with a 1536-dim embedding vector
        """
        result = self.embed_batch([text])
        return result.results[0]

    def embed_batch(self, texts: List[str]) -> BatchEmbeddingResult:
        """
        Embeds a list of texts, batching API calls and using cache.

        Args:
            texts: List of strings to embed. Can be any size.

        Returns:
            BatchEmbeddingResult with one EmbeddingResult per input text,
            in the same order as the input.
        """
        if not texts:
            return BatchEmbeddingResult(results=[])

        start         = time.time()
        all_results   = [None] * len(texts)
        uncached_idxs = []
        cache_hits    = 0

        # 1. Check cache for each text
        for i, text in enumerate(texts):
            key = self._cache_key(text)
            if key in self._cache:
                all_results[i] = EmbeddingResult(
                    text=text,
                    embedding=self._cache[key],
                    cached=True,
                )
                cache_hits += 1
            else:
                uncached_idxs.append(i)

        # 2. Batch API calls for uncached texts
        api_calls   = 0
        total_tokens = 0

        if uncached_idxs:
            # Split into batches of BATCH_SIZE
            for batch_start in range(0, len(uncached_idxs), BATCH_SIZE):
                batch_idxs  = uncached_idxs[batch_start:batch_start + BATCH_SIZE]
                batch_texts = [texts[i] for i in batch_idxs]

                embeddings, tokens = self._call_api_with_retry(batch_texts)
                api_calls    += 1
                total_tokens += tokens

                for j, idx in enumerate(batch_idxs):
                    vec = embeddings[j]
                    # Store in cache
                    self._cache[self._cache_key(texts[idx])] = vec
                    all_results[idx] = EmbeddingResult(
                        text      = texts[idx],
                        embedding = vec,
                        token_count = 0,   # per-item breakdown not available from API
                        cached    = False,
                    )

        elapsed = time.time() - start
        logger.info(
            "embedding_batch_complete",
            total   = len(texts),
            cached  = cache_hits,
            api_calls = api_calls,
            tokens  = total_tokens,
            elapsed = round(elapsed, 3),
        )

        return BatchEmbeddingResult(
            results         = all_results,
            total_tokens    = total_tokens,
            cache_hits      = cache_hits,
            api_calls       = api_calls,
            elapsed_seconds = elapsed,
        )

    def _call_api_with_retry(
        self,
        texts: List[str],
    ) -> tuple[List[List[float]], int]:
        """
        Calls the OpenAI Embeddings API with exponential backoff retry.

        Args:
            texts: Up to BATCH_SIZE strings (already validated by caller)

        Returns:
            (embeddings, total_tokens)
            embeddings: list of 1536-dim float vectors, same order as input
            total_tokens: total prompt tokens consumed

        Raises:
            RuntimeError: if all retries are exhausted
        """
        import openai

        client  = self._get_client()
        attempt = 0

        while attempt < MAX_RETRIES:
            try:
                response = client.embeddings.create(
                    model = EMBEDDING_MODEL,
                    input = texts,
                )
                # API returns items sorted by index field — sort to be safe
                sorted_data = sorted(response.data, key=lambda x: x.index)
                embeddings  = [item.embedding for item in sorted_data]
                tokens      = response.usage.total_tokens
                return embeddings, tokens

            except openai.RateLimitError:
                wait = BACKOFF_BASE_SECS * (2 ** attempt)
                logger.warning(
                    "embedding_rate_limit",
                    attempt = attempt + 1,
                    wait_secs = wait,
                )
                time.sleep(wait)
                attempt += 1

            except openai.APIStatusError as e:
                if e.status_code in (500, 503):
                    wait = BACKOFF_BASE_SECS * (2 ** attempt)
                    logger.warning(
                        "embedding_api_error",
                        status_code = e.status_code,
                        attempt     = attempt + 1,
                        wait_secs   = wait,
                    )
                    time.sleep(wait)
                    attempt += 1
                else:
                    raise

        raise RuntimeError(
            f"OpenAI Embeddings API failed after {MAX_RETRIES} retries"
        )

    def clear_cache(self) -> None:
        """Clears the in-memory embedding cache. Useful between test runs."""
        self._cache.clear()

    def cache_size(self) -> int:
        """Returns number of cached embeddings."""
        return len(self._cache)

    @staticmethod
    def _cache_key(text: str) -> str:
        """SHA-256 hash of the text — used as cache key."""
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


# Module-level singleton — one client, one cache, shared across pipeline
embedding_service = EmbeddingService()