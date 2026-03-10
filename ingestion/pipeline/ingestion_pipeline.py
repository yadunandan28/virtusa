"""
ingestion/pipeline/ingestion_pipeline.py
==========================================
PURPOSE:
    The main orchestrator for the entire ingestion flow.
    This is the single entry point for processing any document.

WHAT IT DOES (end-to-end):
    1. Detect file type
    2. Load the file using the correct loader
    3. Check version control (duplicate? new version?)
    4. Run text extraction
    5. Run table extraction
    6. Run image extraction
    7. Run OCR on scanned pages
    8. Run semantic chunking
    9. Generate table summaries
    10. Save everything to PostgreSQL + ChromaDB
    11. If email: process attachments recursively

DESIGN PRINCIPLE:
    Every step is isolated — if table extraction fails on a PDF,
    text extraction still succeeds. Partial ingestion is better
    than no ingestion. Errors are logged, not raised.

USAGE:
    # From CLI
    python -m ingestion.pipeline.ingestion_pipeline \\
        --file path/to/policy.pdf \\
        --source sharepoint \\
        --dept Compliance \\
        --sensitivity Restricted \\
        --roles "Compliance,Risk"

    # From code (used by queue_worker)
    pipeline = IngestionPipeline()
    result   = pipeline.run(
        file_path="path/to/policy.pdf",
        source_system="sharepoint",
        department="Compliance",
        sensitivity_level="Restricted",
        allowed_roles=["Compliance", "Risk"],
    )
"""

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Optional

from config.logging_config import get_logger
from ingestion.loaders import LOADER_MAP
from ingestion.loaders.base_loader import BaseLoader, RawDocument
from ingestion.processors.text_processor  import TextProcessor
from ingestion.processors.table_processor import TableProcessor
from ingestion.processors.image_processor import ImageProcessor
from ingestion.processors.email_processor import EmailProcessor
from ingestion.processors.ocr_processor   import OCRProcessor
from ingestion.chunkers.semantic_chunker   import SemanticChunker
from ingestion.pipeline.version_control   import VersionController
from ingestion.pipeline.storage_writer    import StorageWriter
from models import Document
from utils.validators import validate_document_input
from ingestion.extractors.metadata_extractor import MetadataExtractor

logger = get_logger(__name__)


@dataclass
class IngestionRequest:
    """
    Parameters for a single ingestion job.
    Passed from webhook_handler or CLI to pipeline.run().
    """
    file_path:         str
    source_system:     str
    department:        Optional[str]    = None
    sensitivity_level: str              = "Internal"
    allowed_roles:     List[str]        = field(default_factory=list)
    document_type:     str              = "policy"
    version:           str              = "1.0"
    effective_date:    Optional[str]    = None
    source_url:        Optional[str]    = None
    source_doc_id:     Optional[str]    = None
    title:             Optional[str]    = None   # Auto-detected if None
    modified_at:       Optional[str]    = None


@dataclass
class IngestionResult:
    """Summary of what was ingested."""
    success:          bool      = False
    document_id:      Optional[str] = None
    file_name:        str       = ""
    chunks_written:   int       = 0
    tables_written:   int       = 0
    images_written:   int       = 0
    was_duplicate:    bool      = False
    was_new_version:  bool      = False
    errors:           List[str] = field(default_factory=list)
    attachments_processed: int  = 0


class IngestionPipeline:
    """
    Full document ingestion pipeline.

    Instantiate once and call run() for each document.
    All processors are created once and reused (model loading is expensive).
    """

    def __init__(self):
        self.text_processor   = TextProcessor()
        self.table_processor  = TableProcessor()
        self.image_processor  = ImageProcessor()
        self.email_processor  = EmailProcessor()
        self.ocr_processor    = OCRProcessor()
        self.chunker          = SemanticChunker()
        self.version_ctrl     = VersionController()
        self.storage_writer   = StorageWriter()

    def run(self, request: IngestionRequest) -> IngestionResult:
        """
        Runs the full ingestion pipeline for a single document.

        This is the main method. Every step is wrapped in try/except
        so partial failures don't stop the whole ingestion.
        """
        result    = IngestionResult(file_name=request.file_path)
        file_type = BaseLoader.detect_file_type(request.file_path)

        logger.info(
            "ingestion_pipeline_start",
            file=request.file_path,
            file_type=file_type,
            source=request.source_system,
        )

        # ── Step 1: Load the file ────────────────────────────────
        raw_doc = self._load(request, file_type)
        if raw_doc is None:
            result.errors.append("File loading failed")
            return result

        # Auto-detect title from filename if not provided
        title = request.title or raw_doc.file_name.replace("_", " ").rsplit(".", 1)[0]
        result.file_name = raw_doc.file_name

        # ── Step 1b: Auto-detect metadata from file path ────────
        # If the caller didn't supply allowed_roles / sensitivity / department,
        # MetadataExtractor infers them from the file path and filename.
        # This is what bridges the gap between "file dropped in a folder"
        # and "chunk stored with correct RBAC metadata in ChromaDB".
        request = self._enrich_request_with_metadata(request, raw_doc)

        # ── Step 2: Validate ingestion request ───────────────────
        valid, errors = validate_document_input({
            "title":             title,
            "source_system":     request.source_system,
            "document_type":     request.document_type,
            "sensitivity_level": request.sensitivity_level,
            "allowed_roles":     request.allowed_roles,
        })
        if not valid:
            result.errors.extend(errors)
            logger.error("ingestion_validation_failed", errors=errors)
            return result

        # ── Step 3: Version control check ────────────────────────
        content_hash  = VersionController.compute_content_hash(raw_doc.raw_bytes or b"")
        version_check = self.version_ctrl.check_and_prepare(
            content_hash=content_hash,
            title=title,
            source_system=request.source_system,
            source_doc_id=request.source_doc_id,
        )

        if version_check.is_duplicate:
            result.was_duplicate = True
            result.success       = True
            result.document_id   = str(version_check.existing_doc_id)
            logger.info("ingestion_skipped_duplicate", title=title[:60])
            return result

        # Deactivate old version if this is an update
        if version_check.supersedes_id:
            self.version_ctrl.deactivate_old_version(version_check.supersedes_id)
            result.was_new_version = True

        # ── Step 4: Create Document record (not saved yet) ───────
        document = Document(
            title=             title,
            source_system=     request.source_system,
            source_url=        request.source_url or raw_doc.source_url,
            source_doc_id=     request.source_doc_id,
            document_type=     request.document_type,
            department=        request.department,
            sensitivity_level= request.sensitivity_level,
            allowed_roles=     request.allowed_roles,
            version=           request.version,
            effective_date=    request.effective_date,
            is_active=         True,
            supersedes_id=     version_check.supersedes_id,
            ingested_by=       "ingestion_pipeline",
            content_hash=      content_hash,
            page_count=        raw_doc.extra_metadata.get("page_count"),
        )

        # ── Step 5: Process content ───────────────────────────────
        chunks = []
        tables = []
        images = []
        email_result = None

        # Text extraction + OCR
        try:
            if file_type in ("eml", "msg"):
                email_result = self.email_processor.process(raw_doc)
                text_sections = self.text_processor.process(raw_doc)
            else:
                text_sections = self.text_processor.process(raw_doc)

            # Add OCR sections for scanned pages
            ocr_sections  = self.ocr_processor.process(raw_doc)
            all_sections  = text_sections + ocr_sections

            # Semantic chunking
            chunks = self.chunker.chunk(all_sections)

        except Exception as e:
            result.errors.append(f"Text processing failed: {e}")
            logger.error("text_processing_failed", file=raw_doc.file_name, error=str(e))

        # Table extraction
        if file_type not in ("eml", "msg"):
            try:
                tables = self.table_processor.process(raw_doc)
            except Exception as e:
                result.errors.append(f"Table processing failed: {e}")
                logger.warning("table_processing_failed", file=raw_doc.file_name, error=str(e))

        # Image extraction (PDFs and Word only)
        if file_type in ("pdf", "docx"):
            try:
                images = self.image_processor.process(raw_doc)
            except Exception as e:
                result.errors.append(f"Image processing failed: {e}")
                logger.warning("image_processing_failed", file=raw_doc.file_name, error=str(e))

        # ── Step 6: Write to storage ──────────────────────────────
        try:
            write_result = self.storage_writer.write_document(
                document=document,
                chunks=chunks,
                tables=tables,
                images=images,
                email=email_result.processed_email if email_result else None,
            )
            result.document_id    = str(write_result.document_id)
            result.chunks_written = write_result.chunks_written
            result.tables_written = write_result.tables_written
            result.images_written = write_result.images_written
            result.success        = True

        except Exception as e:
            result.errors.append(f"Storage write failed: {e}")
            logger.error("storage_write_failed", file=raw_doc.file_name, error=str(e))
            return result

        # ── Step 7: Process email attachments recursively ─────────
        if email_result and email_result.attachment_docs:
            for att_doc in email_result.attachment_docs:
                att_request = IngestionRequest(
                    file_path=        att_doc.file_path,
                    source_system=    request.source_system,
                    department=       request.department,
                    sensitivity_level=request.sensitivity_level,
                    allowed_roles=    request.allowed_roles,
                    document_type=    "email",
                    title=            att_doc.file_name,
                )
                att_result = self.run(att_request)
                if att_result.success:
                    result.attachments_processed += 1

        logger.info(
            "ingestion_pipeline_complete",
            file=raw_doc.file_name,
            doc_id=result.document_id,
            chunks=result.chunks_written,
            tables=result.tables_written,
            images=result.images_written,
            attachments=result.attachments_processed,
            errors=len(result.errors),
        )

        return result

    def _enrich_request_with_metadata(
        self, request: IngestionRequest, raw_doc: RawDocument
    ) -> IngestionRequest:
        """
        Fills in missing metadata fields using MetadataExtractor.

        WHY THIS EXISTS — THE CORE PROBLEM:
            Documents arrive through 3 paths:
            
            Path A — Webhook (SharePoint/Confluence event):
                The webhook payload contains the file path and source system.
                It does NOT contain sensitivity_level or allowed_roles —
                those must be inferred from the file's location in SharePoint.
            
            Path B — CLI bulk ingestion:
                An admin runs: python -m ingestion.pipeline ... --file policy.pdf
                They may or may not pass --roles and --sensitivity flags.
                If they forget, defaults are used (empty roles = disaster).
            
            Path C — Programmatic call (tests, admin tools):
                Code creates an IngestionRequest directly.
                allowed_roles=[] is the dataclass default.

            In ALL three paths, if allowed_roles is not explicitly set,
            MetadataExtractor is the safety net that prevents a document
            from being stored with empty roles.

        WHAT IT DOES:
            1. If allowed_roles is empty → infer from file path
            2. If sensitivity_level is default "Internal" and path suggests
               something higher → upgrade it
            3. If department is None → infer from path
            4. If document_type is default → infer from filename
            5. Never overrides values that were explicitly provided

        EXAMPLE:
            File: /SharePoint/Compliance/AML/Restricted/AML_Policy_v2.pdf
            
            MetadataExtractor infers:
                department        = "AML"
                sensitivity_level = "Restricted"
                allowed_roles     = ["AML", "Compliance", "Management", "Admin"]
                document_type     = "policy"
            
            These are used only if the request didn't provide them.
        """
        extractor = MetadataExtractor()
        inferred  = extractor.extract(request.file_path)

        # Build a new request with inferred values filling gaps
        # Rule: explicit value in request always wins over inferred value

        new_roles = request.allowed_roles
        if not new_roles:
            # Empty list = not set by caller → use inferred
            new_roles = inferred["allowed_roles"]
            logger.info(
                "metadata_roles_inferred",
                file=raw_doc.file_name,
                inferred_roles=new_roles,
                hint="Set allowed_roles explicitly in IngestionRequest to override.",
            )

        new_sensitivity = request.sensitivity_level
        if new_sensitivity == "Internal" and inferred["sensitivity_level"] != "Internal":
            # Caller used the default "Internal" → check if inferred is higher
            new_sensitivity = inferred["sensitivity_level"]
            logger.info(
                "metadata_sensitivity_inferred",
                file=raw_doc.file_name,
                inferred=new_sensitivity,
            )

        new_dept = request.department or inferred["department"]
        new_type = request.document_type
        if new_type == "policy" and inferred["document_type"] != "policy":
            # Caller used the default "policy" → use inferred
            new_type = inferred["document_type"]

        # Return a new IngestionRequest with gaps filled
        from dataclasses import replace as dc_replace
        return dc_replace(
            request,
            allowed_roles=     new_roles,
            sensitivity_level= new_sensitivity,
            department=        new_dept,
            document_type=     new_type,
            title=             request.title or inferred["title"],
            version=           request.version if request.version != "1.0"
                               else (inferred["version"] or request.version),
            effective_date=    request.effective_date or inferred["effective_date"],
        )

    def _load(self, request: IngestionRequest, file_type: str) -> Optional[RawDocument]:
        """Loads the file using the appropriate loader."""
        loader_class = LOADER_MAP.get(file_type)
        if not loader_class:
            logger.error("no_loader_for_file_type", file_type=file_type)
            return None

        try:
            loader = loader_class()
            return loader.load(
                request.file_path,
                source_system=request.source_system,
                source_url=request.source_url,
                source_doc_id=request.source_doc_id,
                modified_at=request.modified_at,
            )
        except Exception as e:
            logger.error("file_load_failed", file=request.file_path, error=str(e))
            return None


# ── CLI entry point ───────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ingest a document into the banking RAG system")
    parser.add_argument("--file",        required=True)
    parser.add_argument("--source",      required=True)
    parser.add_argument("--dept",        default=None)
    parser.add_argument("--sensitivity", default="Internal")
    parser.add_argument("--roles",       default="L1_Operations,Management,Admin")
    parser.add_argument("--type",        default="policy")
    parser.add_argument("--version",     default="1.0")
    parser.add_argument("--url",         default=None)
    parser.add_argument("--title",       default=None)
    args = parser.parse_args()

    pipeline = IngestionPipeline()
    req      = IngestionRequest(
        file_path=         args.file,
        source_system=     args.source,
        department=        args.dept,
        sensitivity_level= args.sensitivity,
        allowed_roles=     [r.strip() for r in args.roles.split(",")],
        document_type=     args.type,
        version=           args.version,
        source_url=        args.url,
        title=             args.title,
    )

    result = pipeline.run(req)
    print(f"\n{'✅' if result.success else '❌'} Ingestion {'complete' if result.success else 'FAILED'}")
    print(f"   Document ID:  {result.document_id}")
    print(f"   Chunks:       {result.chunks_written}")
    print(f"   Tables:       {result.tables_written}")
    print(f"   Images:       {result.images_written}")
    print(f"   Attachments:  {result.attachments_processed}")
    if result.errors:
        print(f"   Errors:       {result.errors}")