"""
ingestion/processors/email_processor.py
=========================================
PURPOSE:
    Processes a RawDocument loaded from an email file and produces
    a ProcessedEmail ready to be saved as an EmailMessage in PostgreSQL.

    This is PATH D in the ingestion pipeline:
    Emails → Structured Email Field Extraction → email_messages table

WHAT IT DOES:
    1. Reads all structured fields from extra_metadata (set by EmailLoader)
    2. Classifies the email type (policy_announcement, exception_approval, etc.)
    3. Detects sensitivity level from content patterns
    4. Identifies target roles from recipient addresses and content
    5. Separates attachments for independent processing
    6. Returns a ProcessedEmail ready for storage_writer

ATTACHMENT HANDLING:
    Each attachment in the email is returned as a separate RawDocument
    to be fed back into the ingestion pipeline. This is how:
    "Someone emailed a PDF policy doc" → the PDF gets fully processed
    (text extracted, tables extracted, images captioned) independently.
"""

from dataclasses import dataclass, field
from typing import List, Optional

from config.logging_config import get_logger
from ingestion.loaders.base_loader import RawDocument

logger = get_logger(__name__)


@dataclass
class ProcessedEmail:
    """
    A fully structured email record ready for PostgreSQL storage.

    Fields match the EmailMessage model columns exactly.
    """
    message_id:       Optional[str]
    thread_id:        Optional[str]
    sender_email:     str
    sender_name:      Optional[str]
    recipient_emails: List[str]
    cc_emails:        List[str]
    subject:          str
    body_plain:       Optional[str]
    body_html:        Optional[str]
    sent_at:          Optional[str]
    email_type:       str               # policy_announcement | exception_approval | escalation | general
    is_broadcast:     bool
    source_system:    str
    sensitivity_level: str
    allowed_roles:    List[str]
    target_roles:     List[str]
    attachment_names: List[str]
    attachment_docs:  List[RawDocument] = field(default_factory=list)  # For re-processing


class EmailProcessor:
    """
    Processes email RawDocuments into structured EmailMessage records.

    Usage:
        processor = EmailProcessor()
        result = processor.process(raw_doc)
        email   = result.processed_email
        attachments = result.attachment_docs   # Feed back into pipeline
    """

    # Keywords that indicate policy announcement emails
    POLICY_KEYWORDS = [
        "effective immediately", "policy update", "new policy",
        "please be advised", "regulatory", "circular", "directive",
        "compliance update", "mandatory", "effective from",
    ]

    # Keywords that indicate exception approval emails
    EXCEPTION_KEYWORDS = [
        "approved", "exception approved", "exception granted",
        "waiver", "override approved", "escalation approved",
    ]

    # Keywords that indicate escalation emails
    ESCALATION_KEYWORDS = [
        "escalation", "urgent", "critical", "immediate attention",
        "high priority", "please escalate",
    ]

    # Role inference from email domain/team patterns
    ROLE_DOMAIN_MAP = {
        "compliance":  "Compliance",
        "risk":        "Risk",
        "aml":         "AML",
        "hr":          "HR",
        "operations":  "L1_Operations",
        "ops":         "L1_Operations",
        "management":  "Management",
        "admin":       "Admin",
    }

    def process(self, raw_doc: RawDocument) -> "EmailProcessorResult":
        """
        Processes an email RawDocument.

        Returns an EmailProcessorResult containing:
        - processed_email: the structured EmailMessage data
        - attachment_docs: list of RawDocuments (one per attachment)
          to be fed back into the ingestion pipeline
        """
        meta = raw_doc.extra_metadata

        subject      = meta.get("subject", "")
        body_plain   = meta.get("body_plain", raw_doc.raw_text or "")
        sender_email = meta.get("sender_email", "")

        logger.info(
            "email_processor_start",
            from_addr=sender_email,
            subject=subject[:60],
        )

        # Classify email type
        email_type   = self._classify_email_type(subject, body_plain)

        # Detect if broadcast (sent to many recipients or a distribution list)
        recipients   = meta.get("recipient_emails", [])
        is_broadcast = self._is_broadcast(recipients, subject, body_plain)

        # Infer sensitivity from content
        sensitivity  = self._infer_sensitivity(subject, body_plain, email_type)

        # Infer target roles from recipients and content
        target_roles = self._infer_target_roles(
            sender_email, recipients,
            meta.get("cc_emails", []),
            subject, body_plain,
        )

        # Allowed roles = target roles + management + admin (always)
        allowed_roles = list(set(target_roles + ["Management", "Admin"]))
        if is_broadcast:
            # Broadcast emails go to all non-restricted roles
            allowed_roles = [
                "L1_Operations", "L2_Operations", "Compliance",
                "Risk", "HR", "Management", "Admin",
            ]

        # Build attachment RawDocuments for re-processing
        attachment_docs  = self._build_attachment_docs(
            meta.get("attachments", []),
            raw_doc.source_system,
        )
        attachment_names = [a.file_name for a in attachment_docs]

        processed_email = ProcessedEmail(
            message_id=       meta.get("message_id"),
            thread_id=        meta.get("thread_id"),
            sender_email=     sender_email,
            sender_name=      meta.get("sender_name"),
            recipient_emails= recipients,
            cc_emails=        meta.get("cc_emails", []),
            subject=          subject,
            body_plain=       body_plain,
            body_html=        meta.get("body_html"),
            sent_at=          meta.get("sent_at"),
            email_type=       email_type,
            is_broadcast=     is_broadcast,
            source_system=    raw_doc.source_system,
            sensitivity_level=sensitivity,
            allowed_roles=    allowed_roles,
            target_roles=     target_roles,
            attachment_names= attachment_names,
            attachment_docs=  attachment_docs,
        )

        logger.info(
            "email_processor_complete",
            subject=subject[:60],
            email_type=email_type,
            is_broadcast=is_broadcast,
            sensitivity=sensitivity,
            target_roles=target_roles,
            attachments=len(attachment_docs),
        )

        return EmailProcessorResult(
            processed_email=processed_email,
            attachment_docs=attachment_docs,
        )

    def _classify_email_type(self, subject: str, body: str) -> str:
        """Classifies email into one of: policy_announcement | exception_approval | escalation | general"""
        combined = (subject + " " + body).lower()

        if any(kw in combined for kw in self.EXCEPTION_KEYWORDS):
            return "exception_approval"
        if any(kw in combined for kw in self.ESCALATION_KEYWORDS):
            return "escalation"
        if any(kw in combined for kw in self.POLICY_KEYWORDS):
            return "policy_announcement"

        return "general"

    def _is_broadcast(self, recipients: List[str], subject: str, body: str) -> bool:
        """
        Returns True if this email was sent to a large group or distribution list.
        Heuristics:
        - More than 5 recipients
        - Subject contains "All Staff" / "Team" / "Notice"
        - Recipient address is a distribution list (e.g., all-staff@bank.com)
        """
        if len(recipients) > 5:
            return True

        broadcast_patterns = ["all staff", "all team", "notice", "announcement",
                               "all-", "dl-", "grp-"]
        combined = (subject + " " + " ".join(recipients)).lower()
        return any(p in combined for p in broadcast_patterns)

    def _infer_sensitivity(self, subject: str, body: str, email_type: str) -> str:
        """Infers sensitivity level from email content."""
        combined = (subject + " " + body).lower()

        confidential_terms = ["aml investigation", "sar", "suspicious activity",
                               "board decision", "m&a", "acquisition", "confidential"]
        restricted_terms   = ["exception threshold", "risk appetite", "aml",
                               "escalation limit", "regulatory finding"]

        if any(t in combined for t in confidential_terms):
            return "Confidential"
        if any(t in combined for t in restricted_terms):
            return "Restricted"
        if email_type == "exception_approval":
            return "Restricted"

        return "Internal"

    def _infer_target_roles(
        self,
        sender: str,
        recipients: List[str],
        cc: List[str],
        subject: str,
        body: str,
    ) -> List[str]:
        """
        Infers which roles this email is intended for, based on
        recipient email addresses and content keywords.
        """
        roles   = set()
        all_addr = [sender] + recipients + cc
        combined = (subject + " " + body).lower()

        for addr in all_addr:
            addr_lower = addr.lower()
            for pattern, role in self.ROLE_DOMAIN_MAP.items():
                if pattern in addr_lower:
                    roles.add(role)

        # Content-based role inference
        if "compliance" in combined:
            roles.add("Compliance")
        if "aml" in combined or "anti-money" in combined:
            roles.add("AML")
        if "risk" in combined:
            roles.add("Risk")
        if "operations" in combined or "ops team" in combined:
            roles.add("L1_Operations")

        # Default: at least L1_Operations if nothing detected
        if not roles:
            roles.add("L1_Operations")

        return sorted(roles)

    def _build_attachment_docs(
        self,
        attachments: List[dict],
        source_system: str,
    ) -> List[RawDocument]:
        """
        Converts attachment dicts from EmailLoader into RawDocument objects
        that can be fed back into the ingestion pipeline.

        Each attachment becomes its own independent document.
        """
        import tempfile
        import os
        from ingestion.loaders.base_loader import BaseLoader

        docs = []
        for att in attachments:
            att_bytes = att.get("bytes", b"")
            att_name  = att.get("name", "attachment")

            if not att_bytes or len(att_bytes) < 100:
                continue

            # Detect file type from name
            file_type = BaseLoader.detect_file_type(att_name)
            if file_type == "unknown":
                continue   # Skip unrecognised attachment types

            # Write to temp file so loaders can process it
            suffix = f".{file_type}"
            try:
                with tempfile.NamedTemporaryFile(
                    suffix=suffix, delete=False, prefix="attachment_"
                ) as tmp:
                    tmp.write(att_bytes)
                    tmp_path = tmp.name

                docs.append(RawDocument(
                    file_path=tmp_path,
                    file_type=file_type,
                    file_name=att_name,
                    file_size_bytes=len(att_bytes),
                    raw_bytes=att_bytes,
                    source_system=source_system,
                    extra_metadata={"is_email_attachment": True},
                ))
            except Exception as e:
                logger.warning("attachment_temp_file_failed", name=att_name, error=str(e))

        return docs


@dataclass
class EmailProcessorResult:
    """Return type from EmailProcessor.process()"""
    processed_email: ProcessedEmail
    attachment_docs: List[RawDocument] = field(default_factory=list)