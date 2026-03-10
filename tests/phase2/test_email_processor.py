"""tests/phase2/test_email_processor.py — Email processor tests."""
import pytest
from ingestion.loaders.base_loader import RawDocument
from ingestion.processors.email_processor import EmailProcessor


def make_email_doc(subject, body, recipients=None, attachments=None):
    return RawDocument(
        file_path="/tmp/t.eml", file_type="eml",
        file_name="t.eml", source_system="email",
        raw_text=body,
        extra_metadata={
            "message_id":       "msg-001",
            "thread_id":        "thread-001",
            "sender_email":     "compliance@bank.com",
            "sender_name":      "Compliance Team",
            "recipient_emails": recipients or ["all-staff@bank.com"],
            "cc_emails":        ["management@bank.com"],
            "subject":          subject,
            "body_plain":       body,
            "body_html":        "",
            "sent_at":          "2024-01-15T09:00:00Z",
            "attachments":      attachments or [],
        },
    )


class TestEmailProcessor:

    def test_policy_announcement_classified(self):
        doc    = make_email_doc("Policy Update", "Effective immediately all staff must comply.")
        result = EmailProcessor().process(doc)
        assert result.processed_email.email_type == "policy_announcement"

    def test_exception_approval_classified(self):
        doc    = make_email_doc("Exception Approved", "The wire threshold exception has been approved.")
        result = EmailProcessor().process(doc)
        assert result.processed_email.email_type == "exception_approval"

    def test_escalation_classified(self):
        doc    = make_email_doc("Urgent Escalation Required", "Please escalate this matter immediately.")
        result = EmailProcessor().process(doc)
        assert result.processed_email.email_type == "escalation"

    def test_sender_extracted(self):
        doc    = make_email_doc("Test", "Body text.")
        result = EmailProcessor().process(doc)
        assert result.processed_email.sender_email == "compliance@bank.com"

    def test_subject_extracted(self):
        doc    = make_email_doc("AML Policy Update", "Body text.")
        result = EmailProcessor().process(doc)
        assert "AML" in result.processed_email.subject

    def test_broadcast_detected_many_recipients(self):
        doc    = make_email_doc("Notice", "Body.", recipients=["a@b.com","c@d.com","e@f.com","g@h.com","i@j.com","k@l.com"])
        result = EmailProcessor().process(doc)
        assert result.processed_email.is_broadcast is True

    def test_broadcast_detected_all_staff(self):
        doc    = make_email_doc("Notice", "Body.", recipients=["all-staff@bank.com"])
        result = EmailProcessor().process(doc)
        assert result.processed_email.is_broadcast is True

    def test_management_always_in_roles(self):
        doc    = make_email_doc("Test", "Body.")
        result = EmailProcessor().process(doc)
        assert "Management" in result.processed_email.allowed_roles

    def test_admin_always_in_roles(self):
        doc    = make_email_doc("Test", "Body.")
        result = EmailProcessor().process(doc)
        assert "Admin" in result.processed_email.allowed_roles

    def test_aml_email_gets_aml_role(self):
        doc    = make_email_doc("AML Report", "AML thresholds have changed.")
        result = EmailProcessor().process(doc)
        roles  = result.processed_email.allowed_roles
        assert "AML" in roles or "Compliance" in roles

    def test_exception_sensitivity_restricted(self):
        doc    = make_email_doc("Exception Approved", "Exception approved for this case.")
        result = EmailProcessor().process(doc)
        assert result.processed_email.sensitivity_level == "Restricted"

    def test_no_attachments_empty_list(self):
        doc    = make_email_doc("Test", "Body.")
        result = EmailProcessor().process(doc)
        assert result.attachment_docs == []

    def test_general_email_classified(self):
        doc    = make_email_doc("Team Lunch", "Let us meet for lunch tomorrow.")
        result = EmailProcessor().process(doc)
        assert result.processed_email.email_type == "general"