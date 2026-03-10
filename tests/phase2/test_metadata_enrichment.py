"""
tests/phase2/test_metadata_enrichment.py
==========================================
Tests for the three new pieces added across phases:

1. IngestionPipeline._enrich_request_with_metadata()
   — fills empty allowed_roles from MetadataExtractor
   — upgrades sensitivity if inferred is higher
   — never overrides explicitly set values

2. StorageWriter._validate_document_access_control()
   — blocks empty allowed_roles
   — blocks unknown sensitivity_level
   — auto-adds Admin if missing

3. WebhookHandler — now uses MetadataExtractor per file path
   — _infer_sensitivity_from_path still works
   — bulk ingest uses MetadataExtractor for roles
"""

import pytest
from dataclasses import replace as dc_replace
from unittest.mock import MagicMock, patch


# ── Helper: build a minimal IngestionRequest ──────────────────────

def make_request(**kwargs):
    from ingestion.pipeline.ingestion_pipeline import IngestionRequest
    defaults = dict(
        file_path    = "/SharePoint/Compliance/AML/AML_Policy.pdf",
        source_system= "sharepoint",
    )
    defaults.update(kwargs)
    return IngestionRequest(**defaults)


def make_raw_doc(file_name="AML_Policy.pdf"):
    from ingestion.loaders.base_loader import RawDocument
    return RawDocument(
        file_path=f"/tmp/{file_name}", file_type="pdf",
        file_name=file_name, source_system="sharepoint",
        extra_metadata={},
    )


# ── _enrich_request_with_metadata tests ──────────────────────────

class TestEnrichRequestWithMetadata:

    def _enrich(self, request, raw_doc=None):
        from ingestion.pipeline.ingestion_pipeline import IngestionPipeline
        p = IngestionPipeline.__new__(IngestionPipeline)  # skip __init__
        return p._enrich_request_with_metadata(request, raw_doc or make_raw_doc())

    def test_empty_roles_filled_from_path(self):
        req    = make_request(file_path="/SharePoint/AML/AML_Policy.pdf",
                              allowed_roles=[])
        result = self._enrich(req)
        assert "AML" in result.allowed_roles

    def test_explicit_roles_not_overridden(self):
        req    = make_request(file_path="/SharePoint/AML/AML_Policy.pdf",
                              allowed_roles=["Risk", "Admin"])
        result = self._enrich(req)
        assert result.allowed_roles == ["Risk", "Admin"]

    def test_default_sensitivity_upgraded_from_path(self):
        req    = make_request(
            file_path="     /SharePoint/Compliance/Restricted/Policy.pdf",
            sensitivity_level="Internal",   # default value
            allowed_roles=[],
        )
        result = self._enrich(req)
        assert result.sensitivity_level == "Restricted"

    def test_explicit_sensitivity_not_overridden(self):
        req    = make_request(
            file_path="/SharePoint/Compliance/Confidential/Policy.pdf",
            sensitivity_level="Public",     # explicitly set (unusual but explicit)
            allowed_roles=[],
        )
        result = self._enrich(req)
        assert result.sensitivity_level == "Public"

    def test_department_inferred_when_none(self):
        req    = make_request(file_path="/SharePoint/Risk/Risk_Policy.pdf",
                              department=None, allowed_roles=[])
        result = self._enrich(req)
        assert result.department == "Risk"

    def test_explicit_department_not_overridden(self):
        req    = make_request(file_path="/SharePoint/Risk/Policy.pdf",
                              department="Compliance", allowed_roles=[])
        result = self._enrich(req)
        assert result.department == "Compliance"

    def test_version_inferred_from_filename(self):
        req = make_request(
            file_path="/SharePoint/AML/AML_Policy_v3.2.pdf",
            version="1.0",  # default
            allowed_roles=[],
        )
        result = self._enrich(req)
        assert result.version == "3.2"

    def test_explicit_version_not_overridden(self):
        req = make_request(
            file_path="/SharePoint/AML/AML_Policy_v3.2.pdf",
            version="5.0",  # explicitly set
            allowed_roles=[],
        )
        result = self._enrich(req)
        assert result.version == "5.0"

    def test_admin_always_in_inferred_roles(self):
        req    = make_request(file_path="/SharePoint/HR/HR_Policy.pdf",
                              allowed_roles=[])
        result = self._enrich(req)
        assert "Admin" in result.allowed_roles

    def test_unknown_path_gets_default_roles(self):
        req    = make_request(file_path="/unknown/xyz.pdf", allowed_roles=[])
        result = self._enrich(req)
        assert len(result.allowed_roles) > 0
        assert "Admin" in result.allowed_roles

    def test_effective_date_inferred_from_filename(self):
        req = make_request(
            file_path="/SharePoint/AML/AML_Policy_2024-03-15.pdf",
            effective_date=None,
            allowed_roles=[],
        )
        result = self._enrich(req)
        assert result.effective_date == "2024-03-15"


# ── _validate_document_access_control tests ───────────────────────

class TestValidateDocumentAccessControl:

    def _make_doc(self, allowed_roles, sensitivity="Internal"):
        doc = MagicMock()
        doc.allowed_roles     = allowed_roles
        doc.sensitivity_level = sensitivity
        doc.title             = "Test Document"
        doc.source_doc_id     = "test-001"
        return doc

    def _validate(self, doc):
        from ingestion.pipeline.storage_writer import StorageWriter
        writer = StorageWriter.__new__(StorageWriter)
        writer._validate_document_access_control(doc)

    def test_valid_doc_passes(self):
        doc = self._make_doc(["AML", "Compliance", "Admin"])
        self._validate(doc)  # Should not raise

    def test_empty_roles_raises(self):
        doc = self._make_doc([])
        with pytest.raises(ValueError, match="empty allowed_roles"):
            self._validate(doc)

    def test_unknown_sensitivity_raises(self):
        doc = self._make_doc(["Admin"], sensitivity="TopSecret")
        with pytest.raises(ValueError, match="unknown sensitivity_level"):
            self._validate(doc)

    def test_missing_admin_auto_added(self):
        doc = self._make_doc(["AML", "Compliance"])
        self._validate(doc)
        assert "Admin" in doc.allowed_roles

    def test_all_valid_sensitivity_levels_pass(self):
        for level in ("Public", "Internal", "Restricted", "Confidential"):
            doc = self._make_doc(["Admin"], sensitivity=level)
            self._validate(doc)  # Should not raise

    def test_none_roles_raises(self):
        doc = self._make_doc(None)
        with pytest.raises((ValueError, TypeError)):
            self._validate(doc)


# ── WebhookHandler role inference tests ───────────────────────────

class TestWebhookRoleInference:

    def test_sensitivity_from_restricted_path(self):
        from ingestion.queue.webhook_handler import WebhookHandler
        h = WebhookHandler()
        assert h._infer_sensitivity_from_path("/compliance/restricted/doc") == "Restricted"

    def test_sensitivity_from_confidential_path(self):
        from ingestion.queue.webhook_handler import WebhookHandler
        h = WebhookHandler()
        assert h._infer_sensitivity_from_path("/docs/confidential/board") == "Confidential"

    def test_sensitivity_default_internal(self):
        from ingestion.queue.webhook_handler import WebhookHandler
        h = WebhookHandler()
        assert h._infer_sensitivity_from_path("/general/ops/sop") == "Internal"

    def test_bulk_ingest_uses_metadata_extractor(self):
        """trigger_bulk_ingest must use MetadataExtractor per file, not hardcoded roles."""
        from ingestion.queue.webhook_handler import WebhookHandler
        import ingestion.queue.webhook_handler as wh_module
        h = WebhookHandler()

        mock_redis = MagicMock()
        mock_redis.llen.return_value = 0
        h._redis = mock_redis

        with patch.object(wh_module._meta_extractor, "extract") as mock_extract:
            mock_extract.return_value = {
                "allowed_roles":     ["AML", "Admin"],
                "sensitivity_level": "Restricted",
                "department":        "AML",
                "document_type":     "policy",
                "version":           "1.0",
                "effective_date":    None,
                "title":             "AML Policy",
            }
            # allowed_roles=None forces MetadataExtractor to be called per file
            h.trigger_bulk_ingest(
                ["/SharePoint/AML/AML_Policy.pdf"],
                source_system="sharepoint",
                allowed_roles=None,
            )
            mock_extract.assert_called_once_with("/SharePoint/AML/AML_Policy.pdf")

    def test_aml_path_gets_aml_role(self):
        from ingestion.extractors.metadata_extractor import MetadataExtractor
        meta = MetadataExtractor().extract("/SharePoint/AML/AML_Policy.pdf")
        assert "AML" in meta["allowed_roles"]

    def test_hr_path_excludes_ops(self):
        from ingestion.extractors.metadata_extractor import MetadataExtractor
        meta = MetadataExtractor().extract("/SharePoint/HR/HR_Policy.pdf")
        assert "L1_Operations" not in meta["allowed_roles"]
        assert "HR" in meta["allowed_roles"]

    def test_confidential_excludes_l1_l2(self):
        from ingestion.extractors.metadata_extractor import MetadataExtractor
        meta = MetadataExtractor().extract(
            "/SharePoint/Compliance/Confidential/Board_Decision.pdf"
        )
        assert "L1_Operations" not in meta["allowed_roles"]
        assert "L2_Operations" not in meta["allowed_roles"]
        assert "Admin" in meta["allowed_roles"]