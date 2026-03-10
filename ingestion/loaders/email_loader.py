"""
ingestion/loaders/email_loader.py
==================================
PURPOSE:
    Loads .eml and .msg email files and returns a RawDocument with
    all structured fields preserved (sender, recipients, subject,
    thread_id, body, attachments).

WHY EMAILS NEED A DEDICATED LOADER:
    Emails are NOT documents — they are structured records with
    metadata (sender, date, recipients) that is as important as
    the body text. A generic text loader would throw away this
    structure, making it impossible to answer:
    "What did the compliance team say about AML thresholds in March?"

    This loader preserves every field. The email_processor then
    decides how to store and chunk each part.

TWO EMAIL FORMATS:
    .eml — Standard RFC 2822 format (used by most mail clients)
    .msg — Outlook proprietary format (used in most banks)

ATTACHMENTS:
    Attachment bytes are extracted here and stored in
    extra_metadata["attachments"] as a list of dicts.
    Each attachment is then processed by the ingestion pipeline
    as its own document (PDF → pdf pipeline, XLSX → table pipeline).
"""

import email
import hashlib
from email import policy as email_policy
from pathlib import Path
from typing import List, Optional

from config.logging_config import get_logger
from ingestion.loaders.base_loader import BaseLoader, RawDocument

logger = get_logger(__name__)


class EmailLoader(BaseLoader):
    """
    Loads .eml and .msg email files.

    Returns a RawDocument where:
    - raw_text = plain text body
    - extra_metadata = all structured fields + attachment bytes
    """

    def load(
        self,
        source: str,
        source_system: str = "email",
        source_url: Optional[str] = None,
        **kwargs,
    ) -> RawDocument:
        """
        Load an email file.

        Supports:
            .eml — standard MIME email format
            .msg — Outlook binary format (requires extract-msg library)
        """
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Email file not found: {source}")

        file_type = path.suffix.lower().lstrip(".")
        if file_type not in ("eml", "msg"):
            raise ValueError(f"Expected .eml or .msg, got: {path.suffix}")

        logger.info("email_loader_start", file=path.name, type=file_type)

        if file_type == "eml":
            return self._load_eml(path, source_system, source_url)
        else:
            return self._load_msg(path, source_system, source_url)

    def _load_eml(self, path: Path, source_system: str, source_url: Optional[str]) -> RawDocument:
        """Parse an .eml file using Python's standard email library."""
        raw_bytes = path.read_bytes()

        msg = email.message_from_bytes(raw_bytes, policy=email_policy.default)

        # Extract structured fields
        sender_email = self._parse_address(str(msg.get("From", "")))
        sender_name  = self._parse_display_name(str(msg.get("From", "")))
        subject      = str(msg.get("Subject", "")).strip()
        date_str     = str(msg.get("Date", "")).strip()
        message_id   = str(msg.get("Message-ID", "")).strip().strip("<>")
        in_reply_to  = str(msg.get("In-Reply-To", "")).strip().strip("<>")

        # Thread ID: use In-Reply-To if it exists, else Message-ID
        # This groups all emails in a conversation chain
        thread_id = in_reply_to if in_reply_to else message_id

        recipients = self._parse_address_list(str(msg.get("To", "")))
        cc_list    = self._parse_address_list(str(msg.get("Cc", "")))

        # Extract body (prefer plain text over HTML)
        body_plain, body_html, attachments = self._extract_parts_eml(msg)

        logger.info(
            "email_loader_eml_parsed",
            from_addr=sender_email,
            subject=subject[:60],
            attachments=len(attachments),
        )

        return RawDocument(
            file_path=str(path.absolute()),
            file_type="eml",
            file_name=path.name,
            file_size_bytes=path.stat().st_size,
            raw_bytes=raw_bytes,
            raw_text=body_plain,
            source_system=source_system,
            source_url=source_url,
            modified_at=date_str,
            extra_metadata={
                "message_id":      message_id,
                "thread_id":       thread_id,
                "sender_email":    sender_email,
                "sender_name":     sender_name,
                "recipient_emails":recipients,
                "cc_emails":       cc_list,
                "subject":         subject,
                "sent_at":         date_str,
                "body_plain":      body_plain,
                "body_html":       body_html,
                "attachments":     attachments,  # [{name, bytes, mime_type}]
            },
        )

    def _load_msg(self, path: Path, source_system: str, source_url: Optional[str]) -> RawDocument:
        """
        Parse an Outlook .msg file using the extract-msg library.

        Falls back gracefully if extract-msg is not installed.
        """
        try:
            import extract_msg
        except ImportError:
            logger.error("extract_msg_not_installed",
                         hint="pip install extract-msg")
            raise ImportError(
                "extract-msg is required for .msg files: pip install extract-msg"
            )

        raw_bytes = path.read_bytes()
        msg = extract_msg.Message(str(path))

        sender_email = msg.sender or ""
        subject      = msg.subject or ""
        date_str     = str(msg.date) if msg.date else ""
        body_plain   = msg.body or ""
        body_html    = msg.htmlBody.decode("utf-8", errors="ignore") if msg.htmlBody else ""

        # Recipients
        recipients = [r.email for r in (msg.recipients or []) if hasattr(r, "email")]
        cc_list    = []  # extract_msg doesn't expose CC easily; leave empty

        # Attachments
        attachments = []
        for att in (msg.attachments or []):
            try:
                att_bytes = att.data
                attachments.append({
                    "name":      att.longFilename or att.shortFilename or "attachment",
                    "bytes":     att_bytes,
                    "mime_type": att.mimetype or "application/octet-stream",
                    "size":      len(att_bytes) if att_bytes else 0,
                })
            except Exception as e:
                logger.warning("msg_attachment_extract_failed", error=str(e))

        msg.close()

        logger.info(
            "email_loader_msg_parsed",
            from_addr=sender_email,
            subject=subject[:60],
            attachments=len(attachments),
        )

        return RawDocument(
            file_path=str(path.absolute()),
            file_type="msg",
            file_name=path.name,
            file_size_bytes=path.stat().st_size,
            raw_bytes=raw_bytes,
            raw_text=body_plain,
            source_system=source_system,
            source_url=source_url,
            modified_at=date_str,
            extra_metadata={
                "message_id":       hashlib.sha256(raw_bytes[:512]).hexdigest(),
                "thread_id":        None,  # .msg doesn't carry thread ID natively
                "sender_email":     sender_email,
                "sender_name":      sender_email,
                "recipient_emails": recipients,
                "cc_emails":        cc_list,
                "subject":          subject,
                "sent_at":          date_str,
                "body_plain":       body_plain,
                "body_html":        body_html,
                "attachments":      attachments,
            },
        )

    # ── Helpers ───────────────────────────────────────────────────

    def _parse_address(self, raw: str) -> str:
        """Extracts email address from 'Display Name <email@domain.com>'"""
        if "<" in raw and ">" in raw:
            return raw.split("<")[1].split(">")[0].strip()
        return raw.strip()

    def _parse_display_name(self, raw: str) -> str:
        """Extracts display name from 'Display Name <email@domain.com>'"""
        if "<" in raw:
            return raw.split("<")[0].strip().strip('"')
        return raw.strip()

    def _parse_address_list(self, raw: str) -> List[str]:
        """Parses a comma-separated list of email addresses."""
        if not raw:
            return []
        return [self._parse_address(addr.strip()) for addr in raw.split(",") if addr.strip()]

    def _extract_parts_eml(self, msg) -> tuple:
        """
        Extracts plain text body, HTML body, and attachments from an email message.

        Returns:
            (body_plain, body_html, attachments)
            attachments = [{name, bytes, mime_type, size}]
        """
        body_plain = ""
        body_html  = ""
        attachments = []

        if msg.is_multipart():
            for part in msg.walk():
                content_type = part.get_content_type()
                disposition  = str(part.get("Content-Disposition", ""))

                if "attachment" in disposition:
                    # This is an attachment
                    try:
                        att_bytes = part.get_payload(decode=True)
                        attachments.append({
                            "name":      part.get_filename() or "attachment",
                            "bytes":     att_bytes,
                            "mime_type": content_type,
                            "size":      len(att_bytes) if att_bytes else 0,
                        })
                    except Exception as e:
                        logger.warning("eml_attachment_extract_failed", error=str(e))
                elif content_type == "text/plain" and not body_plain:
                    body_plain = part.get_payload(decode=True).decode("utf-8", errors="ignore")
                elif content_type == "text/html" and not body_html:
                    body_html = part.get_payload(decode=True).decode("utf-8", errors="ignore")
        else:
            content_type = msg.get_content_type()
            payload = msg.get_payload(decode=True)
            if payload:
                text = payload.decode("utf-8", errors="ignore")
                if content_type == "text/plain":
                    body_plain = text
                elif content_type == "text/html":
                    body_html = text

        # If no plain text but HTML exists, strip HTML tags for plain
        if not body_plain and body_html:
            from bs4 import BeautifulSoup
            body_plain = BeautifulSoup(body_html, "html.parser").get_text(separator="\n")

        return body_plain.strip(), body_html.strip(), attachments