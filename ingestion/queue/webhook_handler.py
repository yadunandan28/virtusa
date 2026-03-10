"""
ingestion/queue/webhook_handler.py
====================================
PURPOSE:
    Receives webhook events from SharePoint, Confluence, and other
    enterprise sources when documents are created or updated.

    Validates the event, builds an IngestionRequest, and pushes it
    onto the Redis message queue for the queue_worker to process.

WHY A QUEUE (not direct pipeline call):
    Webhooks must respond in < 3 seconds or the source system retries.
    Full document ingestion takes 5–60 seconds (OCR, VLM captioning).
    The handler just validates + enqueues. The worker does the work.

EVENTS HANDLED:
    SharePoint:  itemCreated, itemModified (via MS Graph webhook)
    Confluence:  page_created, page_updated (via Confluence webhook)
    Email:       new_message (via Exchange webhook or IMAP polling)

SECURITY:
    Every incoming webhook payload is validated against an HMAC
    signature provided in the request header. Invalid signatures
    are rejected immediately — this prevents spoofed ingestion events.
"""

import hashlib
import hmac
import json
from datetime import datetime, timezone
from typing import Optional

import redis

from config.logging_config import get_logger
from config.settings import settings
from ingestion.pipeline.ingestion_pipeline import IngestionRequest
from ingestion.extractors.metadata_extractor import MetadataExtractor

# Module-level extractor — instantiated once, used for all webhook events
_meta_extractor = MetadataExtractor()

logger = get_logger(__name__)

# Queue name in Redis
QUEUE_NAME = "banking_rag:ingestion_queue"


class WebhookHandler:
    """
    Validates incoming webhook events and enqueues ingestion jobs.

    Usage (in a FastAPI/Flask endpoint):
        handler = WebhookHandler()

        @app.post("/webhooks/sharepoint")
        def sharepoint_webhook(request: Request):
            body      = await request.body()
            signature = request.headers.get("X-SharePoint-Signature", "")
            result    = handler.handle_sharepoint(body, signature)
            return {"status": result}
    """

    def __init__(self):
        self._redis: Optional[redis.Redis] = None

    @property
    def redis_client(self) -> redis.Redis:
        if self._redis is None:
            self._redis = redis.from_url(
                settings.redis_url,
                decode_responses=True,
            )
        return self._redis

    # ── SharePoint ────────────────────────────────────────────────

    def handle_sharepoint(self, raw_body: bytes, signature: str) -> str:
        """
        Handles an incoming SharePoint webhook notification.

        MS Graph sends a POST when a file is created/modified.
        Payload contains the file item ID, site ID, drive ID.
        We enqueue a job to download and ingest the file.

        Returns: "queued" | "duplicate" | "rejected"
        """
        if not self._verify_signature(raw_body, signature, settings.sharepoint_webhook_secret):
            logger.warning("sharepoint_webhook_invalid_signature")
            return "rejected"

        try:
            payload = json.loads(raw_body)
        except json.JSONDecodeError:
            logger.warning("sharepoint_webhook_invalid_json")
            return "rejected"

        # MS Graph wraps notifications in a "value" array
        notifications = payload.get("value", [payload])

        queued = 0
        for notif in notifications:
            resource = notif.get("resource", "")
            change   = notif.get("changeType", "")

            if change not in ("created", "updated"):
                continue

            # Build a download URL from the resource path
            # In production: call MS Graph API to get the download URL
            download_url = f"https://graph.microsoft.com/v1.0/{resource}/content"

            request = IngestionRequest(
                file_path=         download_url,
                source_system=     "sharepoint",
                sensitivity_level= self._infer_sensitivity_from_path(resource),
                allowed_roles=     _meta_extractor.extract(resource)["allowed_roles"],
                source_url=        download_url,
                source_doc_id=     resource,
            )

            self._enqueue(request, priority="normal")
            queued += 1

        logger.info("sharepoint_webhook_processed", notifications=len(notifications), queued=queued)
        return "queued"

    # ── Confluence ────────────────────────────────────────────────

    def handle_confluence(self, raw_body: bytes, signature: str) -> str:
        """
        Handles a Confluence webhook event.

        Confluence sends page ID, space key, and event type.
        We use the Confluence REST API to download the page HTML.
        """
        if not self._verify_signature(raw_body, signature, settings.confluence_webhook_secret):
            logger.warning("confluence_webhook_invalid_signature")
            return "rejected"

        try:
            payload   = json.loads(raw_body)
        except json.JSONDecodeError:
            return "rejected"

        event_type = payload.get("webhookEvent", "")
        if event_type not in ("page_created", "page_updated", "page:created", "page:updated"):
            return "ignored"

        page      = payload.get("page", {})
        page_id   = page.get("id", "")
        space_key = page.get("spaceKey", "")
        title     = page.get("title", "")

        if not page_id:
            return "rejected"

        # Confluence API endpoint to export page as HTML
        export_url = (
            f"{settings.confluence_base_url}/wiki/spaces/{space_key}"
            f"/pages/{page_id}?format=html"
        )

        request = IngestionRequest(
            file_path=        export_url,
            source_system=    "confluence",
            title=            title,
            sensitivity_level="Internal",
            allowed_roles=    ["L1_Operations", "Management", "Admin"],
            source_url=       export_url,
            source_doc_id=    page_id,
        )

        self._enqueue(request, priority="normal")

        logger.info("confluence_webhook_processed", page_id=page_id, title=title[:60])
        return "queued"

    # ── Email ─────────────────────────────────────────────────────

    def handle_email_event(self, message_path: str, metadata: dict) -> str:
        """
        Handles a new email event (from IMAP poller or Exchange webhook).

        Args:
            message_path: Local path to the .eml or .msg file
            metadata:     Pre-extracted metadata if available
        """
        request = IngestionRequest(
            file_path=        message_path,
            source_system=    "email",
            sensitivity_level=metadata.get("sensitivity", "Internal"),
            allowed_roles=    metadata.get("allowed_roles", ["L1_Operations", "Management"]),
            source_doc_id=    metadata.get("message_id"),
            modified_at=      metadata.get("sent_at"),
        )

        self._enqueue(request, priority="high")   # Emails get high priority

        logger.info("email_event_queued", path=message_path)
        return "queued"

    # ── Manual trigger (for bulk ingestion / nightly batch) ───────

    def trigger_bulk_ingest(
        self,
        file_paths:        list,
        source_system:     str,
        department:        Optional[str] = None,
        sensitivity_level: str           = "Internal",
        allowed_roles:     list          = None,
        priority:          str           = "low",
    ) -> int:
        """
        Enqueues multiple files for ingestion in bulk.
        Used for:
        - Initial import of existing document library
        - Nightly batch sync

        Returns count of jobs enqueued.
        """
        enqueued = 0
        for path in file_paths:
            # Derive roles per file — each file may be in a different folder
            # with different sensitivity. If caller passed explicit roles, use those.
            file_roles = allowed_roles if allowed_roles is not None                 else _meta_extractor.extract(path)["allowed_roles"]

            request = IngestionRequest(
                file_path=         path,
                source_system=     source_system,
                department=        department,
                sensitivity_level= sensitivity_level,
                allowed_roles=     file_roles,
            )
            self._enqueue(request, priority=priority)
            enqueued += 1

        logger.info(
            "bulk_ingest_queued",
            count=enqueued,
            source_system=source_system,
        )
        return enqueued

    # ── Private helpers ───────────────────────────────────────────

    def _enqueue(self, request: IngestionRequest, priority: str = "normal") -> None:
        """
        Pushes an IngestionRequest onto the Redis queue.

        Priority: high → front of queue (LPUSH), others → back (RPUSH)
        """
        job = {
            "file_path":         request.file_path,
            "source_system":     request.source_system,
            "department":        request.department,
            "sensitivity_level": request.sensitivity_level,
            "allowed_roles":     request.allowed_roles,
            "document_type":     request.document_type,
            "version":           request.version,
            "source_url":        request.source_url,
            "source_doc_id":     request.source_doc_id,
            "title":             request.title,
            "modified_at":       request.modified_at,
            "priority":          priority,
            "queued_at":         datetime.now(timezone.utc).isoformat(),
        }

        job_json = json.dumps(job)

        if priority == "high":
            self.redis_client.lpush(QUEUE_NAME, job_json)   # Front of queue
        else:
            self.redis_client.rpush(QUEUE_NAME, job_json)   # Back of queue

        logger.info(
            "job_enqueued",
            file=request.file_path,
            priority=priority,
            queue_length=self.redis_client.llen(QUEUE_NAME),
        )

    def _verify_signature(self, body: bytes, signature: str, secret: str) -> bool:
        """
        Verifies HMAC-SHA256 signature of webhook payload.

        If no secret configured (dev mode), skip verification.
        """
        if not secret:
            logger.warning("webhook_secret_not_configured_skipping_verification")
            return True

        expected = hmac.new(
            secret.encode("utf-8"),
            body,
            hashlib.sha256,
        ).hexdigest()

        # Constant-time comparison prevents timing attacks
        return hmac.compare_digest(expected, signature.replace("sha256=", ""))

    def _infer_sensitivity_from_path(self, resource_path: str) -> str:
        """Infers sensitivity level from SharePoint path segments."""
        path_lower = resource_path.lower()
        if "confidential" in path_lower:
            return "Confidential"
        if "restricted" in path_lower or "compliance" in path_lower:
            return "Restricted"
        return "Internal"

    def get_queue_depth(self) -> int:
        """Returns current number of jobs waiting in the queue."""
        return self.redis_client.llen(QUEUE_NAME)