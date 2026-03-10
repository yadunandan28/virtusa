"""
ingestion/pipeline/version_control.py
=======================================
PURPOSE:
    Handles document version control — ensures old versions are marked
    inactive and new versions correctly reference what they replace.

THE RULE (non-negotiable for banking compliance):
    Old document records are NEVER deleted.
    They are marked is_active=FALSE and kept permanently.

    This means:
    - "What policy was in effect on 14 March 2024?" is always answerable
    - Regulators can audit exactly what information staff had access to
    - The RAG system only retrieves ACTIVE versions (is_active=TRUE)
      while history is preserved for compliance queries

HOW IT WORKS:
    When a document is re-ingested (updated source):

    1. Look up existing Document records with same source_doc_id or title
    2. Check if content has actually changed (compare SHA-256 hash)
    3. If changed:
       a. Mark all existing active chunks as is_active=FALSE
       b. Mark the old Document as is_active=FALSE
       c. Create new Document with is_active=TRUE
       d. Set new Document.supersedes_id = old Document.id
       e. Ingest new content
    4. If unchanged: skip ingestion (deduplication)
"""

import hashlib
from typing import Optional
from uuid import UUID

from config.logging_config import get_logger
from database.connection import get_db
from models import Document, TextChunk, TableRecord, ImageAsset

logger = get_logger(__name__)


class VersionController:
    """
    Manages document versioning during ingestion.

    Usage:
        vc = VersionController()
        result = vc.check_and_prepare(
            source_doc_id="sp-item-123",
            content_hash="abc123...",
            title="Wire Transfer SOP",
        )
        if result.is_duplicate:
            return  # Skip — content unchanged
        if result.supersedes_id:
            # Will replace result.supersedes_id
    """

    def check_and_prepare(
        self,
        content_hash: str,
        title: str,
        source_system: str,
        source_doc_id: Optional[str] = None,
    ) -> "VersionCheckResult":
        """
        Checks if a document already exists and whether it has changed.

        Returns a VersionCheckResult indicating what action to take.
        """
        with get_db() as db:
            # Look for existing active document with same source ID or title
            existing = None

            if source_doc_id:
                existing = db.query(Document).filter_by(
                    source_doc_id=source_doc_id,
                    source_system=source_system,
                    is_active=True,
                ).first()

            if not existing:
                existing = db.query(Document).filter_by(
                    title=title,
                    source_system=source_system,
                    is_active=True,
                ).first()

            # No existing document — fresh ingest
            if not existing:
                logger.info(
                    "version_control_new_document",
                    title=title[:60],
                    source_system=source_system,
                )
                return VersionCheckResult(
                    is_duplicate=False,
                    is_new=True,
                    supersedes_id=None,
                    existing_doc_id=None,
                )

            # Existing document found — check if content changed
            if existing.content_hash == content_hash:
                logger.info(
                    "version_control_duplicate_skipped",
                    title=title[:60],
                    doc_id=str(existing.id),
                )
                return VersionCheckResult(
                    is_duplicate=True,
                    is_new=False,
                    supersedes_id=None,
                    existing_doc_id=existing.id,
                )

            # Content has changed — prepare for new version
            logger.info(
                "version_control_new_version_detected",
                title=title[:60],
                old_doc_id=str(existing.id),
                old_hash=existing.content_hash,
                new_hash=content_hash,
            )

            return VersionCheckResult(
                is_duplicate=False,
                is_new=False,
                supersedes_id=existing.id,
                existing_doc_id=existing.id,
            )

    def deactivate_old_version(self, old_doc_id: UUID) -> int:
        """
        Marks an old document and all its chunks as inactive.

        Returns the count of records deactivated.
        """
        deactivated = 0

        with get_db() as db:
            # Deactivate the document
            old_doc = db.get(Document, old_doc_id)
            if old_doc:
                old_doc.is_active = False
                deactivated += 1

            # Deactivate all text chunks
            chunk_count = db.query(TextChunk).filter_by(
                document_id=old_doc_id, is_active=True
            ).update({"is_active": False})
            deactivated += chunk_count

            # Deactivate all table records
            table_count = db.query(TableRecord).filter_by(
                document_id=old_doc_id, is_active=True
            ).update({"is_active": False})
            deactivated += table_count

            # Deactivate all image assets
            image_count = db.query(ImageAsset).filter_by(
                document_id=old_doc_id, is_active=True
            ).update({"is_active": False})
            deactivated += image_count

        logger.info(
            "version_control_old_version_deactivated",
            old_doc_id=str(old_doc_id),
            records_deactivated=deactivated,
        )

        return deactivated

    @staticmethod
    def compute_content_hash(content: bytes) -> str:
        """
        Computes SHA-256 hash of document content.
        Used to detect if a re-ingested document has actually changed.
        """
        return hashlib.sha256(content).hexdigest()


class VersionCheckResult:
    """Result from VersionController.check_and_prepare()"""

    def __init__(
        self,
        is_duplicate: bool,
        is_new: bool,
        supersedes_id: Optional[UUID],
        existing_doc_id: Optional[UUID],
    ):
        self.is_duplicate    = is_duplicate     # True = unchanged, skip
        self.is_new          = is_new           # True = first time seeing this doc
        self.supersedes_id   = supersedes_id    # UUID of old doc to deactivate
        self.existing_doc_id = existing_doc_id  # UUID of found existing doc