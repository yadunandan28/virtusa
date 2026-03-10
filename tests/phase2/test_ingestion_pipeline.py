"""
tests/phase2/test_ingestion_pipeline.py
========================================
Integration tests for the full ingestion pipeline,
version control, metadata extractor, semantic chunker,
and queue worker.
"""

import json
import os
import tempfile
from dataclasses import dataclass, field
from typing import List
from unittest.mock import MagicMock, patch
import pytest


# ── Fixtures ──────────────────────────────────────────────────────

@pytest.fixture
def sample_pdf_raw_doc():
    from ingestion.loaders.base_loader import RawDocument
    return RawDocument(
        file_path="/tmp/policy.pdf", file_type="pdf",
        file_name="policy.pdf", source_system="sharepoint",
        raw_bytes=b"%PDF fake",
        extra_metadata={
            "page_count": 2,
            "page_texts": {
                0: "Introduction\n\nThis is the introduction section.",
                1: "1. Wire Transfer Policy\n\nAll wires above $10,000 require dual auth.",
            },
            "scanned_pages": [], "is_mostly_scanned": False,
        },
    )


# ── Semantic Chunker Tests ─────────────────────────────────────────

class TestSemanticChunker:

    def test_short_section_one_chunk(self):
        from ingestion.chunkers.semantic_chunker import SemanticChunker
        from ingestion.processors.text_processor import ProcessedTextSection
        s      = ProcessedTextSection(content="Short content. " * 10, source_file="t.pdf")
        chunks = SemanticChunker().chunk([s])
        assert len(chunks) == 1

    def test_long_section_split(self):
        from ingestion.chunkers.semantic_chunker import SemanticChunker, MAX_CHUNK_CHARS
        from ingestion.processors.text_processor import ProcessedTextSection
        para    = "This is a long paragraph with enough words. " * 30
        content = "\n\n".join([para] * 6)
        s       = ProcessedTextSection(content=content, source_file="t.pdf")
        chunks  = SemanticChunker().chunk([s])
        assert len(chunks) > 1
        for c in chunks:
            assert len(c.content) <= MAX_CHUNK_CHARS + 300

    def test_chunks_sequential_index(self):
        from ingestion.chunkers.semantic_chunker import SemanticChunker
        from ingestion.processors.text_processor import ProcessedTextSection
        sections = [ProcessedTextSection(content="Content. " * 10, source_file="t.pdf") for _ in range(3)]
        chunks   = SemanticChunker().chunk(sections)
        for i, c in enumerate(chunks):
            assert c.chunk_index == i

    def test_heading_preserved(self):
        from ingestion.chunkers.semantic_chunker import SemanticChunker
        from ingestion.processors.text_processor import ProcessedTextSection
        s      = ProcessedTextSection(content="Content. " * 20,
                                      section_heading="AML Section 3.2",
                                      page_number=7, source_file="t.pdf")
        chunks = SemanticChunker().chunk([s])
        assert chunks[0].section_heading == "AML Section 3.2"
        assert chunks[0].page_number == 7

    def test_empty_sections_no_chunks(self):
        from ingestion.chunkers.semantic_chunker import SemanticChunker
        from ingestion.processors.text_processor import ProcessedTextSection
        sections = [ProcessedTextSection(content="", source_file="t.pdf")]
        assert SemanticChunker().chunk(sections) == []

    def test_token_count_estimated(self):
        from ingestion.chunkers.semantic_chunker import SemanticChunker
        from ingestion.processors.text_processor import ProcessedTextSection
        s      = ProcessedTextSection(content="word " * 400, source_file="t.pdf")
        chunks = SemanticChunker().chunk([s])
        assert chunks[0].token_count > 0


# ── Version Control Tests ──────────────────────────────────────────

class TestVersionControl:

    def test_hash_deterministic(self):
        from ingestion.pipeline.version_control import VersionController
        h1 = VersionController.compute_content_hash(b"content")
        h2 = VersionController.compute_content_hash(b"content")
        assert h1 == h2

    def test_different_content_different_hash(self):
        from ingestion.pipeline.version_control import VersionController
        h1 = VersionController.compute_content_hash(b"content A")
        h2 = VersionController.compute_content_hash(b"content B")
        assert h1 != h2

    def test_hash_is_64_chars(self):
        from ingestion.pipeline.version_control import VersionController
        assert len(VersionController.compute_content_hash(b"test")) == 64

    def test_version_check_result_duplicate(self):
        from ingestion.pipeline.version_control import VersionCheckResult
        r = VersionCheckResult(is_duplicate=True, is_new=False,
                               supersedes_id=None, existing_doc_id=None)
        assert r.is_duplicate is True
        assert r.is_new is False

    def test_version_check_result_new(self):
        from ingestion.pipeline.version_control import VersionCheckResult
        r = VersionCheckResult(is_duplicate=False, is_new=True,
                               supersedes_id=None, existing_doc_id=None)
        assert r.is_new is True


# ── Metadata Extractor Tests ───────────────────────────────────────

class TestMetadataExtractor:

    def test_compliance_dept(self):
        from ingestion.extractors.metadata_extractor import MetadataExtractor
        meta = MetadataExtractor().extract("/SharePoint/Compliance/AML_Policy.pdf")
        assert meta["department"] == "Compliance"

    def test_aml_dept(self):
        from ingestion.extractors.metadata_extractor import MetadataExtractor
        meta = MetadataExtractor().extract("/SharePoint/AML/Guide.pdf")
        assert meta["department"] == "AML"

    def test_version_detected(self):
        from ingestion.extractors.metadata_extractor import MetadataExtractor
        meta = MetadataExtractor().extract("/docs/Wire_SOP_v2.1.pdf")
        assert meta["version"] == "2.1"

    def test_date_detected(self):
        from ingestion.extractors.metadata_extractor import MetadataExtractor
        meta = MetadataExtractor().extract("/docs/Policy_2024-01-15.pdf")
        assert meta["effective_date"] == "2024-01-15"

    def test_sop_doctype(self):
        from ingestion.extractors.metadata_extractor import MetadataExtractor
        meta = MetadataExtractor().extract("/docs/Wire_Transfer_SOP.pdf")
        assert meta["document_type"] == "sop"

    def test_restricted_sensitivity(self):
        from ingestion.extractors.metadata_extractor import MetadataExtractor
        meta = MetadataExtractor().extract("/compliance/restricted/AML_Matrix.pdf")
        assert meta["sensitivity_level"] == "Restricted"

    def test_confidential_excludes_ops(self):
        from ingestion.extractors.metadata_extractor import MetadataExtractor
        meta = MetadataExtractor().extract("/docs/Board_Decision_Confidential.pdf")
        assert "L1_Operations" not in meta["allowed_roles"]

    def test_unknown_file_defaults(self):
        from ingestion.extractors.metadata_extractor import MetadataExtractor
        meta = MetadataExtractor().extract("/unknown/random_xyz.pdf")
        assert meta["sensitivity_level"] == "Internal"
        assert meta["version"] == "1.0"
        assert "L1_Operations" in meta["allowed_roles"]


# ── Ingestion Pipeline Tests ───────────────────────────────────────

class TestIngestionPipeline:

    def test_request_defaults(self):
        from ingestion.pipeline.ingestion_pipeline import IngestionRequest
        req = IngestionRequest(file_path="t.pdf", source_system="sharepoint")
        assert req.sensitivity_level == "Internal"
        assert req.document_type     == "policy"
        assert req.version           == "1.0"
        assert req.allowed_roles     == []

    def test_result_defaults(self):
        from ingestion.pipeline.ingestion_pipeline import IngestionResult
        r = IngestionResult()
        assert r.success        is False
        assert r.chunks_written == 0
        assert r.errors         == []

    def test_missing_file_returns_failure(self):
        from ingestion.pipeline.ingestion_pipeline import IngestionPipeline, IngestionRequest
        with patch("ingestion.pipeline.ingestion_pipeline.StorageWriter"), \
             patch("ingestion.pipeline.ingestion_pipeline.VersionController"):
            p      = IngestionPipeline()
            req    = IngestionRequest(file_path="/nonexistent/file.pdf",
                                      source_system="sharepoint")
            result = p.run(req)
        assert result.success is False

    def test_unknown_file_type_fails(self):
        from ingestion.pipeline.ingestion_pipeline import IngestionPipeline, IngestionRequest
        with tempfile.NamedTemporaryFile(suffix=".xyz", delete=False) as f:
            f.write(b"data")
            tmp = f.name
        try:
            p      = IngestionPipeline()
            req    = IngestionRequest(file_path=tmp, source_system="sharepoint")
            result = p.run(req)
            assert result.success is False
        finally:
            os.unlink(tmp)


# ── Queue Worker Tests ─────────────────────────────────────────────

class TestQueueWorker:

    def test_exhausted_retries_go_to_dlq(self):
        from ingestion.queue.queue_worker import QueueWorker
        worker = QueueWorker()
        mock_redis = MagicMock()
        worker._redis    = mock_redis
        worker.pipeline  = MagicMock()
        worker.pipeline.run.side_effect = RuntimeError("always fails")

        job = {"file_path": "/tmp/t.pdf", "source_system": "sharepoint",
               "allowed_roles": ["L1_Operations"], "retry_count": 0}

        with patch("time.sleep"):
            success = worker._process_job(job)

        assert success is False
        mock_redis.rpush.assert_called()

    def test_get_stats(self):
        from ingestion.queue.queue_worker import QueueWorker, QUEUE_NAME, DLQ_NAME
        worker = QueueWorker()
        mock_redis = MagicMock()
        mock_redis.llen.side_effect = lambda n: 5 if n == QUEUE_NAME else 2
        worker._redis = mock_redis
        stats = worker.get_stats()
        assert stats["queue_depth"] == 5
        assert stats["dlq_depth"]   == 2

    def test_requeue_dlq(self):
        from ingestion.queue.queue_worker import QueueWorker, QUEUE_NAME, DLQ_NAME
        worker = QueueWorker()
        mock_redis = MagicMock()
        jobs = [json.dumps({"file_path": f"/f{i}.pdf", "retry_count": 3,
                            "dlq_reason": "x", "dlq_time": "t"}) for i in range(3)]
        mock_redis.lpop.side_effect = jobs + [None]
        worker._redis = mock_redis
        count = worker.requeue_dlq(limit=10)
        assert count == 3
        assert mock_redis.rpush.call_count == 3


# ── Webhook Handler Tests ──────────────────────────────────────────

class TestWebhookHandler:

    def test_invalid_signature_rejected(self):
        from ingestion.queue.webhook_handler import WebhookHandler
        handler = WebhookHandler()
        with patch("ingestion.queue.webhook_handler.settings") as ms:
            ms.sharepoint_webhook_secret = "real-secret"
            result = handler.handle_sharepoint(b'{"value":[]}', "bad_sig")
        assert result == "rejected"

    def test_sensitivity_from_path(self):
        from ingestion.queue.webhook_handler import WebhookHandler
        h = WebhookHandler()
        assert h._infer_sensitivity_from_path("/compliance/restricted/doc") == "Restricted"
        assert h._infer_sensitivity_from_path("/docs/confidential/doc")     == "Confidential"
        assert h._infer_sensitivity_from_path("/general/doc")               == "Internal"

    def test_bulk_ingest_count(self):
        from ingestion.queue.webhook_handler import WebhookHandler
        handler = WebhookHandler()
        mock_redis = MagicMock()
        mock_redis.llen.return_value = 3
        handler._redis = mock_redis
        # Pass explicit allowed_roles so MetadataExtractor is not called
        # (avoids file path inference on fake paths like /f1.pdf)
        count = handler.trigger_bulk_ingest(
            ["/f1.pdf", "/f2.pdf", "/f3.pdf"],
            source_system="sharepoint",
            allowed_roles=["L1_Operations", "Management", "Admin"],
        )
        assert count == 3