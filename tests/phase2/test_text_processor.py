"""tests/phase2/test_text_processor.py — Text processor tests."""
import pytest
from ingestion.loaders.base_loader import RawDocument
from ingestion.processors.text_processor import TextProcessor, ProcessedTextSection


def make_pdf_doc(page_texts, scanned=None):
    return RawDocument(
        file_path="/tmp/t.pdf", file_type="pdf",
        file_name="test.pdf", source_system="sharepoint",
        extra_metadata={
            "page_texts":  page_texts,
            "scanned_pages": scanned or [],
        },
    )


class TestTextProcessor:

    def test_process_returns_sections(self):
        doc = make_pdf_doc({
            0: "Introduction\n\nThis is the introduction section with enough text to pass.",
            1: "1. Wire Transfer Policy\n\nAll wires above $10,000 require dual auth.",
        })
        sections = TextProcessor().process(doc)
        assert len(sections) > 0

    def test_sections_not_empty(self):
        doc = make_pdf_doc({0: "1. Policy\n\nContent here with sufficient length to avoid filter."})
        sections = TextProcessor().process(doc)
        for s in sections:
            assert s.content.strip()
            assert s.char_count > 0

    def test_source_file_set(self):
        doc = make_pdf_doc({0: "1. Policy\n\nContent here with sufficient length."})
        sections = TextProcessor().process(doc)
        for s in sections:
            assert s.source_file == "test.pdf"

    def test_scanned_pages_skipped(self):
        doc = make_pdf_doc(
            # Content must be > 50 chars to pass TextProcessor's minimum section filter
            page_texts={
                0: "Digital text here with sufficient content to pass the minimum length filter.",
                1: "",
            },
            scanned=[1],
        )
        sections = TextProcessor().process(doc)
        # Page 1 scanned — only page 0 content present
        full = " ".join(s.content for s in sections)
        assert "Digital text" in full

    def test_empty_document_returns_empty(self):
        doc = make_pdf_doc({})
        assert TextProcessor().process(doc) == []

    def test_boilerplate_removed(self):
        doc = make_pdf_doc({
            0: "Page 1 of 5\nReal content here with enough length to pass the minimum filter threshold."
        })
        sections = TextProcessor().process(doc)
        full = " ".join(s.content for s in sections)
        assert "Page 1 of 5" not in full
        assert "Real content" in full

    def test_word_doc_processed(self):
        doc = RawDocument(
            file_path="/tmp/t.docx", file_type="docx",
            file_name="t.docx", source_system="sharepoint",
            extra_metadata={
                "paragraphs": [
                    {"text": "Policy Title", "style": "Heading 1"},
                    {"text": "This document describes the wire transfer policy for all operations staff.", "style": "Normal"},
                ],
                "raw_tables": [], "images": [],
            },
        )
        sections = TextProcessor().process(doc)
        assert len(sections) >= 1

    def test_email_subject_becomes_heading(self):
        doc = RawDocument(
            file_path="/tmp/t.eml", file_type="eml",
            file_name="t.eml", source_system="email",
            raw_text="AML policy update effective immediately for all staff.",
            extra_metadata={
                "subject": "AML Policy Update",
                "body_plain": "AML policy update effective immediately for all staff.",
                "message_id": "1", "thread_id": "1",
                "sender_email": "c@bank.com", "sender_name": "C",
                "recipient_emails": [], "cc_emails": [],
                "sent_at": "", "body_html": "", "attachments": [],
            },
        )
        sections = TextProcessor().process(doc)
        headings = [s.section_heading for s in sections if s.section_heading]
        assert any("AML" in (h or "") for h in headings)

    def test_looks_like_heading_numbered(self):
        p = TextProcessor()
        assert p._looks_like_heading("1. Wire Transfer Policy")
        assert p._looks_like_heading("1.2 Exception Process")
        assert p._looks_like_heading("Section 3 AML Thresholds")

    def test_looks_like_heading_sentence_not_heading(self):
        p = TextProcessor()
        assert not p._looks_like_heading("This is a regular sentence with a period.")
        assert not p._looks_like_heading("A" * 130)

    def test_processed_text_section_char_count(self):
        s = ProcessedTextSection(content="hello world", source_file="t.pdf")
        assert s.char_count == 11