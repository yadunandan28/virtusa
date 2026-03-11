"""
tests/phase3/test_phase3.py
============================
Tests for Phase 3: Embeddings & Hybrid Search

Covers:
    1. EmbeddingService  — batching, caching, cache_key, retry mocking
    2. VectorStore       — upsert, search with RBAC filter, deactivate, delete
    3. BM25Index         — build, tokenise, search with RBAC post-filter
    4. RRF Fusion        — score calculation, rank ordering, in_both detection
    5. Reranker          — passthrough mode, sigmoid normalisation, top_k
    6. HybridSearch      — full pipeline with mocked sub-components
"""

import json
import math
import pytest
from unittest.mock import MagicMock, patch, PropertyMock


# ── Helpers ───────────────────────────────────────────────────────

def make_vector(val=0.1, dim=1536) -> list:
    """Returns a dim-length float list."""
    return [val] * dim


def make_access_context(role="AML"):
    from rbac.access_control import AccessContext
    return AccessContext(
        user_id      = "u-001",
        user_role    = role,
        session_id   = "sess-001",
        query_domain = "aml",
        domain_allowed = True,
    )


def make_chunk_to_index(**kwargs):
    from search.vector_store import ChunkToIndex
    defaults = dict(
        chunk_id          = "c-001",
        content           = "AML policy states that transactions over $10,000 must be reported.",
        embedding         = make_vector(),
        source_doc_id     = "doc-001",
        content_type      = "text",
        allowed_roles     = ["AML", "Compliance", "Admin"],
        sensitivity_level = "Restricted",
    )
    defaults.update(kwargs)
    return ChunkToIndex(**defaults)


def make_bm25_chunk(**kwargs):
    from search.bm25_index import BM25Chunk
    defaults = dict(
        chunk_id          = "c-001",
        content           = "AML suspicious transaction threshold is $10,000.",
        source_doc_id     = "doc-001",
        content_type      = "text",
        allowed_roles     = ["AML", "Compliance", "Admin"],
        sensitivity_level = "Restricted",
    )
    defaults.update(kwargs)
    return BM25Chunk(**defaults)


def make_vector_result(**kwargs):
    from search.vector_store import VectorSearchResult
    defaults = dict(
        chunk_id      = "c-001",
        content       = "Wire transfer limit is $50,000 per day.",
        score         = 0.85,
        source_doc_id = "doc-001",
        content_type  = "text",
        metadata      = {
            "allowed_roles":    json.dumps(["L1_Operations", "Management", "Admin"]),
            "sensitivity_level": "Internal",
            "source_doc_id":    "doc-001",
            "content_type":     "text",
        },
    )
    defaults.update(kwargs)
    return VectorSearchResult(**defaults)


def make_bm25_result(**kwargs):
    from search.bm25_index import BM25SearchResult
    defaults = dict(
        chunk_id      = "c-001",
        content       = "Wire transfer limit is $50,000 per day.",
        bm25_score    = 3.5,
        source_doc_id = "doc-001",
        content_type  = "text",
        metadata      = {
            "allowed_roles":    ["L1_Operations", "Management", "Admin"],
            "sensitivity_level": "Internal",
            "source_doc_id":    "doc-001",
            "content_type":     "text",
        },
    )
    defaults.update(kwargs)
    return BM25SearchResult(**defaults)


def make_fused_result(**kwargs):
    from search.rrf_fusion import FusedResult
    defaults = dict(
        chunk_id      = "c-001",
        content       = "AML threshold text.",
        fusion_score  = 0.032,
        vector_score  = 0.85,
        bm25_score    = 3.5,
        vector_rank   = 1,
        bm25_rank     = 1,
        source_doc_id = "doc-001",
        content_type  = "text",
        metadata      = {
            "allowed_roles":    ["AML", "Admin"],
            "sensitivity_level": "Restricted",
        },
    )
    defaults.update(kwargs)
    return FusedResult(**defaults)


# ── EmbeddingService tests ────────────────────────────────────────

class TestEmbeddingService:

    def test_cache_key_is_64_chars(self):
        from embeddings.embedding_service import EmbeddingService
        key = EmbeddingService._cache_key("hello world")
        assert len(key) == 64

    def test_cache_key_deterministic(self):
        from embeddings.embedding_service import EmbeddingService
        k1 = EmbeddingService._cache_key("same text")
        k2 = EmbeddingService._cache_key("same text")
        assert k1 == k2

    def test_cache_key_different_text(self):
        from embeddings.embedding_service import EmbeddingService
        k1 = EmbeddingService._cache_key("text A")
        k2 = EmbeddingService._cache_key("text B")
        assert k1 != k2

    def test_embed_batch_empty_returns_empty(self):
        from embeddings.embedding_service import EmbeddingService
        service = EmbeddingService()
        result = service.embed_batch([])
        assert result.results == []
        assert result.total_tokens == 0

    def test_embed_batch_hits_cache_on_second_call(self):
        from embeddings.embedding_service import EmbeddingService
        service = EmbeddingService()

        mock_vec = make_vector(0.5)

        # Seed the cache manually
        key = EmbeddingService._cache_key("cached text")
        service._cache[key] = mock_vec

        result = service.embed_batch(["cached text"])
        assert result.results[0].cached is True
        assert result.cache_hits == 1
        assert result.api_calls == 0

    def test_embed_batch_calls_api_for_uncached(self):
        from embeddings.embedding_service import EmbeddingService
        service = EmbeddingService()

        mock_response = MagicMock()
        mock_response.data = [MagicMock(index=0, embedding=make_vector(0.3))]
        mock_response.usage.total_tokens = 10

        mock_client = MagicMock()
        mock_client.embeddings.create.return_value = mock_response
        service._client = mock_client

        result = service.embed_batch(["fresh text"])
        assert result.api_calls == 1
        assert result.cache_hits == 0
        assert len(result.results) == 1
        assert result.results[0].cached is False

    def test_embed_batch_result_is_in_cache_after_api_call(self):
        from embeddings.embedding_service import EmbeddingService
        service = EmbeddingService()

        mock_response = MagicMock()
        mock_response.data = [MagicMock(index=0, embedding=make_vector(0.4))]
        mock_response.usage.total_tokens = 8

        mock_client = MagicMock()
        mock_client.embeddings.create.return_value = mock_response
        service._client = mock_client

        service.embed_batch(["new text"])
        # Second call should be cached
        result2 = service.embed_batch(["new text"])
        assert result2.cache_hits == 1

    def test_embed_query_returns_single_result(self):
        from embeddings.embedding_service import EmbeddingService
        service = EmbeddingService()

        key = EmbeddingService._cache_key("query text")
        service._cache[key] = make_vector(0.7)

        result = service.embed_query("query text")
        assert result.embedding == make_vector(0.7)
        assert result.cached is True

    def test_clear_cache(self):
        from embeddings.embedding_service import EmbeddingService
        service = EmbeddingService()
        service._cache["x"] = [0.1]
        service._cache["y"] = [0.2]
        assert service.cache_size() == 2
        service.clear_cache()
        assert service.cache_size() == 0

    def test_embedding_result_dimension(self):
        from embeddings.embedding_service import EmbeddingResult
        r = EmbeddingResult(text="x", embedding=make_vector(dim=1536))
        assert r.dimension == 1536

    def test_batch_result_embeddings_shortcut(self):
        from embeddings.embedding_service import EmbeddingResult, BatchEmbeddingResult
        r1 = EmbeddingResult(text="a", embedding=[0.1, 0.2])
        r2 = EmbeddingResult(text="b", embedding=[0.3, 0.4])
        batch = BatchEmbeddingResult(results=[r1, r2])
        assert batch.embeddings == [[0.1, 0.2], [0.3, 0.4]]

    def test_multiple_texts_all_returned(self):
        from embeddings.embedding_service import EmbeddingService
        service = EmbeddingService()
        texts = ["text one", "text two", "text three"]

        # Seed cache for all
        for t in texts:
            key = EmbeddingService._cache_key(t)
            service._cache[key] = make_vector(0.1)

        result = service.embed_batch(texts)
        assert len(result.results) == 3
        assert result.cache_hits == 3


# ── ChunkToIndex and VectorSearchResult dataclass tests ──────────

class TestVectorStoreDataclasses:

    def test_chunk_to_index_fields(self):
        chunk = make_chunk_to_index()
        assert chunk.chunk_id == "c-001"
        assert chunk.content_type == "text"
        assert "AML" in chunk.allowed_roles

    def test_vector_search_result_allowed_roles_deserialised(self):
        result = make_vector_result(
            metadata={"allowed_roles": json.dumps(["AML", "Admin"]), "sensitivity_level": "Restricted"}
        )
        assert "AML" in result.allowed_roles
        assert "Admin" in result.allowed_roles

    def test_vector_search_result_sensitivity(self):
        result = make_vector_result(
            metadata={"allowed_roles": "[]", "sensitivity_level": "Confidential"}
        )
        assert result.sensitivity_level == "Confidential"

    def test_vector_search_result_bad_json_roles(self):
        """Malformed allowed_roles should return empty list, not crash."""
        result = make_vector_result(
            metadata={"allowed_roles": "not_json", "sensitivity_level": "Internal"}
        )
        assert result.allowed_roles == []


# ── VectorStore upsert tests (mocked ChromaDB) ───────────────────

class TestVectorStoreUpsert:

    def _store_with_mock_collection(self):
        from search.vector_store import VectorStore
        store = VectorStore()
        mock_col = MagicMock()
        mock_col.count.return_value = 0
        store._collection = mock_col
        return store, mock_col

    def test_upsert_empty_returns_zero(self):
        store, _ = self._store_with_mock_collection()
        assert store.upsert_chunks([]) == 0

    def test_upsert_calls_chroma_upsert(self):
        store, mock_col = self._store_with_mock_collection()
        chunk = make_chunk_to_index()
        count = store.upsert_chunks([chunk])
        assert count == 1
        mock_col.upsert.assert_called_once()

    def test_upsert_metadata_roles_json_encoded(self):
        """allowed_roles must be JSON-encoded string in ChromaDB metadata."""
        store, mock_col = self._store_with_mock_collection()
        chunk = make_chunk_to_index(allowed_roles=["AML", "Admin"])
        store.upsert_chunks([chunk])

        call_kwargs = mock_col.upsert.call_args[1]
        metadata    = call_kwargs["metadatas"][0]
        roles_raw   = metadata["allowed_roles"]
        # Must be a JSON string, not a list
        assert isinstance(roles_raw, str)
        assert json.loads(roles_raw) == ["AML", "Admin"]

    def test_upsert_is_active_true_by_default(self):
        store, mock_col = self._store_with_mock_collection()
        chunk = make_chunk_to_index()
        store.upsert_chunks([chunk])
        call_kwargs = mock_col.upsert.call_args[1]
        assert call_kwargs["metadatas"][0]["is_active"] is True

    def test_upsert_multiple_chunks(self):
        store, mock_col = self._store_with_mock_collection()
        chunks = [make_chunk_to_index(chunk_id=f"c-{i}") for i in range(5)]
        count = store.upsert_chunks(chunks)
        assert count == 5

    def test_upsert_passes_embeddings(self):
        store, mock_col = self._store_with_mock_collection()
        vec   = make_vector(0.42)
        chunk = make_chunk_to_index(embedding=vec)
        store.upsert_chunks([chunk])
        call_kwargs = mock_col.upsert.call_args[1]
        assert call_kwargs["embeddings"][0] == vec


# ── VectorStore deactivate / delete tests ────────────────────────

class TestVectorStoreVersionControl:

    def _store_with_mock_collection(self, chunk_ids):
        from search.vector_store import VectorStore
        store = VectorStore()
        mock_col = MagicMock()
        mock_col.count.return_value = len(chunk_ids)
        mock_col.get.return_value = {"ids": chunk_ids}
        store._collection = mock_col
        return store, mock_col

    def test_deactivate_updates_all_chunks(self):
        store, mock_col = self._store_with_mock_collection(["c-1", "c-2", "c-3"])
        count = store.deactivate_document("doc-OLD")
        assert count == 3
        # Each chunk should have been updated
        assert mock_col.update.call_count == 3

    def test_deactivate_sets_is_active_false(self):
        store, mock_col = self._store_with_mock_collection(["c-1"])
        store.deactivate_document("doc-OLD")
        call_kwargs = mock_col.update.call_args[1]
        assert call_kwargs["metadatas"][0]["is_active"] is False

    def test_deactivate_not_found_returns_zero(self):
        store, mock_col = self._store_with_mock_collection([])
        count = store.deactivate_document("nonexistent-doc")
        assert count == 0
        mock_col.update.assert_not_called()

    def test_delete_calls_chroma_delete(self):
        store, mock_col = self._store_with_mock_collection(["c-1", "c-2"])
        count = store.delete_document("doc-001")
        assert count == 2
        mock_col.delete.assert_called_once_with(ids=["c-1", "c-2"])

    def test_delete_nothing_does_not_crash(self):
        store, mock_col = self._store_with_mock_collection([])
        count = store.delete_document("ghost-doc")
        assert count == 0
        mock_col.delete.assert_not_called()


# ── BM25Index tests ───────────────────────────────────────────────

class TestBM25Index:

    def test_tokenise_lowercases(self):
        from search.bm25_index import BM25Index
        tokens = BM25Index._tokenise("AML KYC SWIFT")
        assert all(t == t.lower() for t in tokens)

    def test_tokenise_splits_on_punctuation(self):
        from search.bm25_index import BM25Index
        tokens = BM25Index._tokenise("wire,transfer;limit:$50,000")
        assert "wire" in tokens
        assert "transfer" in tokens
        assert "limit" in tokens

    def test_tokenise_filters_single_chars(self):
        from search.bm25_index import BM25Index
        tokens = BM25Index._tokenise("a b cc ddd")
        assert "a" not in tokens
        assert "b" not in tokens
        assert "cc" in tokens

    def test_tokenise_empty_string(self):
        from search.bm25_index import BM25Index
        assert BM25Index._tokenise("") == []

    def test_build_sets_is_built(self):
        from search.bm25_index import BM25Index
        index = BM25Index()
        assert index.is_built() is False
        index.build([make_bm25_chunk()])
        assert index.is_built() is True

    def test_build_sets_index_size(self):
        from search.bm25_index import BM25Index
        index = BM25Index()
        chunks = [make_bm25_chunk(chunk_id=f"c-{i}") for i in range(5)]
        index.build(chunks)
        assert index.index_size() == 5

    def test_search_on_empty_index_returns_empty(self):
        from search.bm25_index import BM25Index
        index = BM25Index()  # not built
        results = index.search("AML threshold", "AML", ["Restricted"])
        assert results == []

    def test_search_returns_relevant_chunks(self):
        from search.bm25_index import BM25Index
        index = BM25Index()
        # BM25 IDF requires N > df to produce positive scores.
        # With only 1-2 docs, IDF collapses to 0. Use 4+ docs for a realistic corpus.
        index.build([
            make_bm25_chunk(chunk_id="c-1", content="AML suspicious transaction threshold is 10000 dollars",
                             allowed_roles=["AML", "Admin"], sensitivity_level="Restricted"),
            make_bm25_chunk(chunk_id="c-2", content="Wire transfer daily limit for retail customers",
                             allowed_roles=["AML", "Admin"], sensitivity_level="Restricted"),
            make_bm25_chunk(chunk_id="c-3", content="KYC verification process for new account opening",
                             allowed_roles=["AML", "Admin"], sensitivity_level="Restricted"),
            make_bm25_chunk(chunk_id="c-4", content="SWIFT payment processing and correspondent banking",
                             allowed_roles=["AML", "Admin"], sensitivity_level="Restricted"),
        ])
        results = index.search("AML threshold", "AML", ["Public", "Internal", "Restricted", "Confidential"])
        # AML chunk should rank higher for "AML threshold" query
        assert len(results) > 0
        assert results[0].chunk_id == "c-1"

    def test_search_rbac_filters_by_role(self):
        from search.bm25_index import BM25Index
        index = BM25Index()
        index.build([
            make_bm25_chunk(chunk_id="c-aml", content="AML policy document",
                             allowed_roles=["AML", "Admin"], sensitivity_level="Restricted"),
            make_bm25_chunk(chunk_id="c-ops", content="AML operations guide",
                             allowed_roles=["L1_Operations", "Admin"], sensitivity_level="Internal"),
        ])
        # L1_Operations should not see the AML-only chunk
        results = index.search("AML", "L1_Operations", ["Public", "Internal"])
        chunk_ids = [r.chunk_id for r in results]
        assert "c-aml" not in chunk_ids

    def test_search_rbac_filters_by_sensitivity(self):
        from search.bm25_index import BM25Index
        index = BM25Index()
        index.build([
            make_bm25_chunk(chunk_id="c-restricted", content="AML restricted data",
                             allowed_roles=["AML", "Admin"], sensitivity_level="Restricted"),
        ])
        # AML role, but only cleared for Internal — should not see Restricted chunk
        results = index.search("AML data", "AML", ["Public", "Internal"])
        assert len(results) == 0

    def test_search_passes_rbac(self):
        from search.bm25_index import BM25Index
        index = BM25Index()
        # Corpus needs 4+ docs so BM25 IDF produces positive scores
        index.build([
            make_bm25_chunk(chunk_id="c-ok", content="AML data compliance allowed access",
                             allowed_roles=["AML", "Admin"], sensitivity_level="Restricted"),
            make_bm25_chunk(chunk_id="c-2", content="Wire transfer payment processing system",
                             allowed_roles=["AML", "Admin"], sensitivity_level="Restricted"),
            make_bm25_chunk(chunk_id="c-3", content="KYC identity verification customer onboarding",
                             allowed_roles=["AML", "Admin"], sensitivity_level="Restricted"),
            make_bm25_chunk(chunk_id="c-4", content="FATF guidelines financial crime prevention",
                             allowed_roles=["AML", "Admin"], sensitivity_level="Restricted"),
        ])
        results = index.search("AML data", "AML", ["Public", "Internal", "Restricted"])
        assert len(results) >= 1
        assert results[0].chunk_id == "c-ok"

    def test_search_results_sorted_by_score(self):
        from search.bm25_index import BM25Index
        index = BM25Index()
        index.build([
            make_bm25_chunk(chunk_id="c-1", content="AML AML AML transaction threshold",
                             allowed_roles=["AML", "Admin"], sensitivity_level="Restricted"),
            make_bm25_chunk(chunk_id="c-2", content="general banking compliance",
                             allowed_roles=["AML", "Admin"], sensitivity_level="Restricted"),
        ])
        results = index.search("AML threshold", "AML", ["Restricted"])
        if len(results) >= 2:
            assert results[0].bm25_score >= results[1].bm25_score

    def test_search_n_results_respected(self):
        from search.bm25_index import BM25Index
        index = BM25Index()
        chunks = [
            make_bm25_chunk(chunk_id=f"c-{i}",
                             content=f"AML compliance policy document section {i}",
                             allowed_roles=["AML", "Admin"], sensitivity_level="Restricted")
            for i in range(10)
        ]
        index.build(chunks)
        results = index.search("AML policy", "AML", ["Restricted"], n_results=3)
        assert len(results) <= 3

    def test_passes_rbac_true(self):
        from search.bm25_index import BM25Index, BM25Chunk
        chunk = make_bm25_chunk(allowed_roles=["AML", "Admin"], sensitivity_level="Restricted")
        assert BM25Index._passes_rbac(chunk, "AML", ["Restricted"]) is True

    def test_passes_rbac_false_role(self):
        from search.bm25_index import BM25Index
        chunk = make_bm25_chunk(allowed_roles=["AML", "Admin"], sensitivity_level="Restricted")
        assert BM25Index._passes_rbac(chunk, "L1_Operations", ["Restricted"]) is False

    def test_passes_rbac_false_sensitivity(self):
        from search.bm25_index import BM25Index
        chunk = make_bm25_chunk(allowed_roles=["AML", "Admin"], sensitivity_level="Confidential")
        assert BM25Index._passes_rbac(chunk, "AML", ["Public", "Internal"]) is False


# ── RRF Fusion tests ──────────────────────────────────────────────

class TestRRFFusion:

    def test_single_vector_result_gets_rrf_score(self):
        from search.rrf_fusion import reciprocal_rank_fusion
        v = make_vector_result(chunk_id="c-1")
        results = reciprocal_rank_fusion([v], [], k=60)
        assert len(results) == 1
        # Score = 1/(60+1) ≈ 0.01639
        expected = 1.0 / (60 + 1)
        assert abs(results[0].fusion_score - expected) < 1e-6

    def test_single_bm25_result_gets_rrf_score(self):
        from search.rrf_fusion import reciprocal_rank_fusion
        b = make_bm25_result(chunk_id="c-1")
        results = reciprocal_rank_fusion([], [b], k=60)
        assert len(results) == 1
        expected = 1.0 / (60 + 1)
        assert abs(results[0].fusion_score - expected) < 1e-6

    def test_chunk_in_both_lists_has_double_score(self):
        from search.rrf_fusion import reciprocal_rank_fusion
        v = make_vector_result(chunk_id="c-same")
        b = make_bm25_result(chunk_id="c-same")
        results = reciprocal_rank_fusion([v], [b], k=60)
        assert len(results) == 1
        expected = 2.0 / (60 + 1)
        assert abs(results[0].fusion_score - expected) < 1e-6

    def test_in_both_property_true(self):
        from search.rrf_fusion import reciprocal_rank_fusion
        v = make_vector_result(chunk_id="c-1")
        b = make_bm25_result(chunk_id="c-1")
        results = reciprocal_rank_fusion([v], [b])
        assert results[0].in_both is True

    def test_in_both_property_false(self):
        from search.rrf_fusion import reciprocal_rank_fusion
        v = make_vector_result(chunk_id="c-1")
        b = make_bm25_result(chunk_id="c-2")
        results = reciprocal_rank_fusion([v], [b])
        ids_in_both = [r for r in results if r.in_both]
        assert len(ids_in_both) == 0

    def test_results_sorted_by_fusion_score(self):
        from search.rrf_fusion import reciprocal_rank_fusion
        v1 = make_vector_result(chunk_id="c-1")
        v2 = make_vector_result(chunk_id="c-2")
        b1 = make_bm25_result(chunk_id="c-1")   # c-1 in both → higher score
        results = reciprocal_rank_fusion([v1, v2], [b1])
        assert results[0].chunk_id == "c-1"

    def test_top_n_respected(self):
        from search.rrf_fusion import reciprocal_rank_fusion
        vectors = [make_vector_result(chunk_id=f"c-{i}") for i in range(20)]
        results = reciprocal_rank_fusion(vectors, [], top_n=5)
        assert len(results) <= 5

    def test_empty_inputs_returns_empty(self):
        from search.rrf_fusion import reciprocal_rank_fusion
        assert reciprocal_rank_fusion([], []) == []

    def test_rank1_scores_higher_than_rank2(self):
        from search.rrf_fusion import reciprocal_rank_fusion
        v_rank1 = make_vector_result(chunk_id="c-1")
        v_rank2 = make_vector_result(chunk_id="c-2")
        results = reciprocal_rank_fusion([v_rank1, v_rank2], [])
        # Rank 1 → 1/(60+1), Rank 2 → 1/(60+2)
        scores = {r.chunk_id: r.fusion_score for r in results}
        assert scores["c-1"] > scores["c-2"]

    def test_fused_result_preserves_content(self):
        from search.rrf_fusion import reciprocal_rank_fusion
        v = make_vector_result(chunk_id="c-1", content="AML policy content")
        results = reciprocal_rank_fusion([v], [])
        assert results[0].content == "AML policy content"

    def test_fused_result_preserves_source_doc_id(self):
        from search.rrf_fusion import reciprocal_rank_fusion
        v = make_vector_result(chunk_id="c-1", source_doc_id="doc-XYZ")
        results = reciprocal_rank_fusion([v], [])
        assert results[0].source_doc_id == "doc-XYZ"


# ── Reranker tests ────────────────────────────────────────────────

class TestReranker:

    def test_sigmoid_maps_zero_to_half(self):
        from search.reranker import Reranker
        r = Reranker()
        assert abs(r._sigmoid(0.0) - 0.5) < 1e-6

    def test_sigmoid_positive_input_above_half(self):
        from search.reranker import Reranker
        r = Reranker()
        assert r._sigmoid(5.0) > 0.5

    def test_sigmoid_negative_input_below_half(self):
        from search.reranker import Reranker
        r = Reranker()
        assert r._sigmoid(-5.0) < 0.5

    def test_sigmoid_output_between_0_and_1(self):
        from search.reranker import Reranker
        r = Reranker()
        for x in [-100, -10, -1, 0, 1, 10, 100]:
            val = r._sigmoid(x)
            assert 0.0 < val < 1.0

    def test_passthrough_returns_top_k_by_fusion_score(self):
        from search.reranker import Reranker
        r = Reranker()
        candidates = [
            make_fused_result(chunk_id="c-1", fusion_score=0.030),
            make_fused_result(chunk_id="c-2", fusion_score=0.015),
            make_fused_result(chunk_id="c-3", fusion_score=0.045),
        ]
        results = r._passthrough(candidates, top_k=2)
        assert len(results) == 2
        # Highest fusion score first
        assert results[0].chunk_id == "c-3"

    def test_passthrough_rerank_score_equals_fusion_score(self):
        from search.reranker import Reranker
        r = Reranker()
        candidate = make_fused_result(fusion_score=0.032)
        results = r._passthrough([candidate], top_k=1)
        assert results[0].rerank_score == 0.032

    def test_rerank_empty_input_returns_empty(self):
        from search.reranker import Reranker
        r = Reranker()
        results = r.rerank("query", [], top_k=5)
        assert results == []

    def test_rerank_passthrough_mode_when_model_unavailable(self):
        """When model is 'passthrough', should still return results."""
        from search.reranker import Reranker
        r = Reranker()
        r._model = "passthrough"   # simulate unavailable model

        candidates = [make_fused_result(chunk_id=f"c-{i}", fusion_score=0.03 - i*0.005)
                      for i in range(5)]
        results = r.rerank("some query", candidates, top_k=3)
        assert len(results) == 3

    def test_rerank_top_k_respected(self):
        from search.reranker import Reranker
        r = Reranker()
        r._model = "passthrough"

        candidates = [make_fused_result(chunk_id=f"c-{i}") for i in range(10)]
        results = r.rerank("query", candidates, top_k=4)
        assert len(results) <= 4

    def test_ranked_result_preserves_content(self):
        from search.reranker import Reranker
        r = Reranker()
        r._model = "passthrough"
        candidate = make_fused_result(content="AML threshold policy")
        results = r.rerank("AML", [candidate], top_k=1)
        assert results[0].content == "AML threshold policy"


# ── HybridSearch integration tests (fully mocked) ────────────────

class TestHybridSearch:

    def _make_search_request(self, query="What is the AML threshold?", role="AML"):
        from search.hybrid_search import SearchRequest
        return SearchRequest(
            query          = query,
            access_context = make_access_context(role=role),
        )

    def test_search_returns_search_response(self):
        from search.hybrid_search import HybridSearch, SearchResponse
        hs = HybridSearch()

        with patch("search.hybrid_search.embedding_service") as mock_emb, \
             patch("search.hybrid_search.vector_store") as mock_vs, \
             patch("search.hybrid_search.bm25_index") as mock_bm25, \
             patch("search.hybrid_search.reranker") as mock_reranker, \
             patch("search.hybrid_search.access_controller") as mock_ac:

            mock_emb.embed_query.return_value = MagicMock(embedding=make_vector())
            mock_vs.semantic_search.return_value = []
            mock_bm25.search.return_value = []
            mock_reranker.rerank.return_value = []
            mock_ac.check_document_access.return_value = True

            response = hs.search(self._make_search_request())
            assert isinstance(response, SearchResponse)

    def test_search_response_has_query(self):
        from search.hybrid_search import HybridSearch
        hs = HybridSearch()

        with patch("search.hybrid_search.embedding_service") as mock_emb, \
             patch("search.hybrid_search.vector_store") as mock_vs, \
             patch("search.hybrid_search.bm25_index") as mock_bm25, \
             patch("search.hybrid_search.reranker") as mock_reranker, \
             patch("search.hybrid_search.access_controller") as mock_ac:

            mock_emb.embed_query.return_value = MagicMock(embedding=make_vector())
            mock_vs.semantic_search.return_value = []
            mock_bm25.search.return_value = []
            mock_reranker.rerank.return_value = []
            mock_ac.check_document_access.return_value = True

            response = hs.search(self._make_search_request("AML query"))
            assert response.query == "AML query"

    def test_search_calls_embedding_service(self):
        from search.hybrid_search import HybridSearch
        hs = HybridSearch()

        with patch("search.hybrid_search.embedding_service") as mock_emb, \
             patch("search.hybrid_search.vector_store") as mock_vs, \
             patch("search.hybrid_search.bm25_index") as mock_bm25, \
             patch("search.hybrid_search.reranker") as mock_reranker, \
             patch("search.hybrid_search.access_controller") as mock_ac:

            mock_emb.embed_query.return_value = MagicMock(embedding=make_vector())
            mock_vs.semantic_search.return_value = []
            mock_bm25.search.return_value = []
            mock_reranker.rerank.return_value = []
            mock_ac.check_document_access.return_value = True

            hs.search(self._make_search_request())
            mock_emb.embed_query.assert_called_once()

    def test_search_calls_vector_store(self):
        from search.hybrid_search import HybridSearch
        hs = HybridSearch()

        with patch("search.hybrid_search.embedding_service") as mock_emb, \
             patch("search.hybrid_search.vector_store") as mock_vs, \
             patch("search.hybrid_search.bm25_index") as mock_bm25, \
             patch("search.hybrid_search.reranker") as mock_reranker, \
             patch("search.hybrid_search.access_controller") as mock_ac:

            mock_emb.embed_query.return_value = MagicMock(embedding=make_vector())
            mock_vs.semantic_search.return_value = []
            mock_bm25.search.return_value = []
            mock_reranker.rerank.return_value = []
            mock_ac.check_document_access.return_value = True

            hs.search(self._make_search_request())
            mock_vs.semantic_search.assert_called_once()

    def test_search_calls_bm25(self):
        from search.hybrid_search import HybridSearch
        hs = HybridSearch()

        with patch("search.hybrid_search.embedding_service") as mock_emb, \
             patch("search.hybrid_search.vector_store") as mock_vs, \
             patch("search.hybrid_search.bm25_index") as mock_bm25, \
             patch("search.hybrid_search.reranker") as mock_reranker, \
             patch("search.hybrid_search.access_controller") as mock_ac:

            mock_emb.embed_query.return_value = MagicMock(embedding=make_vector())
            mock_vs.semantic_search.return_value = []
            mock_bm25.search.return_value = []
            mock_reranker.rerank.return_value = []
            mock_ac.check_document_access.return_value = True

            hs.search(self._make_search_request())
            mock_bm25.search.assert_called_once()

    def test_search_post_rbac_blocks_disallowed_chunks(self):
        """check_document_access returning False must exclude the chunk."""
        from search.hybrid_search import HybridSearch
        from search.reranker import RankedResult
        hs = HybridSearch()

        blocked_result = RankedResult(
            chunk_id="c-blocked", content="secret",
            rerank_score=0.9, fusion_score=0.9,
            source_doc_id="doc-1", content_type="text",
            metadata={"allowed_roles": ["Admin"], "sensitivity_level": "Confidential"},
        )

        with patch("search.hybrid_search.embedding_service") as mock_emb, \
             patch("search.hybrid_search.vector_store") as mock_vs, \
             patch("search.hybrid_search.bm25_index") as mock_bm25, \
             patch("search.hybrid_search.reranker") as mock_reranker, \
             patch("search.hybrid_search.access_controller") as mock_ac:

            mock_emb.embed_query.return_value = MagicMock(embedding=make_vector())
            mock_vs.semantic_search.return_value = []
            mock_bm25.search.return_value = []
            mock_reranker.rerank.return_value = [blocked_result]
            mock_ac.check_document_access.return_value = False  # BLOCKED

            response = hs.search(self._make_search_request())
            assert len(response.results) == 0

    def test_search_response_top_result_property(self):
        from search.hybrid_search import SearchResponse
        from search.reranker import RankedResult

        result = RankedResult(
            chunk_id="c-1", content="top result",
            rerank_score=0.9, fusion_score=0.9,
            source_doc_id="doc-1", content_type="text", metadata={},
        )
        resp = SearchResponse(results=[result], query="test")
        assert resp.top_result.chunk_id == "c-1"

    def test_search_response_top_result_none_when_empty(self):
        from search.hybrid_search import SearchResponse
        resp = SearchResponse(results=[], query="test")
        assert resp.top_result is None

    def test_search_unknown_role_returns_empty(self):
        """An unrecognised role should return an empty SearchResponse safely."""
        from search.hybrid_search import HybridSearch
        hs = HybridSearch()

        with patch("search.hybrid_search.embedding_service") as mock_emb:
            mock_emb.embed_query.return_value = MagicMock(embedding=make_vector())
            response = hs.search(self._make_search_request(role="UNKNOWN_ROLE_XYZ"))
            assert response.results == []