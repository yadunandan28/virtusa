"""
ingestion/processors/text_processor.py
========================================
PURPOSE:
    Extracts clean, structured text from a RawDocument and produces
    a list of ProcessedTextSection objects ready for the chunker.

    This is PATH A in the ingestion pipeline:
    Text/PDFs → Text Extraction → Semantic Chunker → ChromaDB

WHAT IT DOES:
    1. Takes a RawDocument (from any loader)
    2. Cleans the text (removes boilerplate, normalises whitespace)
    3. Splits it into logical sections using heading boundaries
    4. Returns ProcessedTextSection objects, each with:
       - The text content
       - The section heading (for citations)
       - The page number (for citations)
       - A "ready for chunking" flag

    The semantic_chunker.py then takes these sections and further
    splits them into optimal retrieval chunks.

WHY SECTION-AWARE EXTRACTION:
    Simply extracting all text as one blob loses structure. When the
    LLM answers "What is in section 3.2 Wire Transfer Limits?", we
    want to be able to cite "Section 3.2, Page 7" not just "Page 7".
"""

import re
from dataclasses import dataclass, field
from typing import List, Optional

from config.logging_config import get_logger
from ingestion.loaders.base_loader import RawDocument

logger = get_logger(__name__)


@dataclass
class ProcessedTextSection:
    """
    A logical section of text extracted from a document.

    This is the output of text_processor and the input to semantic_chunker.

    Fields:
        content:         The cleaned text of this section
        section_heading: The heading that introduces this section (for citations)
        page_number:     Page where this section starts (for citations)
        char_count:      Length of content in characters
        source_file:     Original filename (for traceability)
    """
    content:         str
    section_heading: Optional[str] = None
    page_number:     Optional[int] = None
    char_count:      int = 0
    source_file:     str = ""

    def __post_init__(self):
        self.char_count = len(self.content)


class TextProcessor:
    """
    Extracts clean text sections from a RawDocument.

    Handles:
    - PDF (digital text, per-page)
    - Word documents (paragraph + heading structure)
    - HTML (heading-delimited sections)
    - Plain text

    Usage:
        processor = TextProcessor()
        sections = processor.process(raw_doc)
        # sections is a list of ProcessedTextSection objects
    """

    # Headings that indicate section boundaries
    HEADING_STYLES = {"H1","H2","H3","H4","Heading 1","Heading 2",
                      "Heading 3","Heading 4","Title"}

    # Boilerplate patterns to strip from banking documents
    BOILERPLATE_PATTERNS = [
        r"Page \d+ of \d+",
        r"CONFIDENTIAL — FOR INTERNAL USE ONLY",
        r"This document is the property of .{0,80}",
        r"Printed copies are uncontrolled",
        r"^\s*\d+\s*$",            # Lone page numbers
        r"^-{3,}$",                # Separator lines
    ]

    def process(self, raw_doc: RawDocument) -> List[ProcessedTextSection]:
        """
        Main entry point. Routes to the appropriate extraction method
        based on file_type.

        Returns:
            List of ProcessedTextSection, ordered as they appear in the document.
        """
        logger.info(
            "text_processor_start",
            file=raw_doc.file_name,
            file_type=raw_doc.file_type,
        )

        if raw_doc.file_type == "pdf":
            sections = self._process_pdf(raw_doc)
        elif raw_doc.file_type in ("docx", "doc"):
            sections = self._process_word(raw_doc)
        elif raw_doc.file_type == "html":
            sections = self._process_html(raw_doc)
        elif raw_doc.file_type in ("eml", "msg"):
            sections = self._process_email(raw_doc)
        else:
            # Fallback: treat raw_text as a single section
            sections = self._process_plain_text(raw_doc)

        # Filter out empty sections
        sections = [s for s in sections if len(s.content.strip()) > 50]

        logger.info(
            "text_processor_complete",
            file=raw_doc.file_name,
            sections=len(sections),
            total_chars=sum(s.char_count for s in sections),
        )
        return sections

    def _process_pdf(self, raw_doc: RawDocument) -> List[ProcessedTextSection]:
        """
        Processes a PDF by iterating over per-page text.
        Pages flagged as scanned are skipped here — OCR handles them.
        """
        sections = []
        page_texts  = raw_doc.extra_metadata.get("page_texts", {})
        scanned     = set(raw_doc.extra_metadata.get("scanned_pages", []))

        current_heading = None
        current_text    = []
        current_page    = None

        for page_num in sorted(page_texts.keys()):
            if page_num in scanned:
                # OCR processor will handle this page
                continue

            page_text = self._clean_text(page_texts[page_num])
            if not page_text:
                continue

            lines = page_text.split("\n")
            for line in lines:
                line = line.strip()
                if not line:
                    continue

                # Detect headings: lines in ALL CAPS or matching common heading patterns
                if self._looks_like_heading(line):
                    # Save current accumulated section
                    if current_text:
                        sections.append(ProcessedTextSection(
                            content="\n".join(current_text),
                            section_heading=current_heading,
                            page_number=current_page,
                            source_file=raw_doc.file_name,
                        ))
                        current_text = []
                    current_heading = line
                    current_page    = page_num + 1  # 1-based for citations
                else:
                    if current_page is None:
                        current_page = page_num + 1
                    current_text.append(line)

        # Flush remaining text
        if current_text:
            sections.append(ProcessedTextSection(
                content="\n".join(current_text),
                section_heading=current_heading,
                page_number=current_page,
                source_file=raw_doc.file_name,
            ))

        return sections

    def _process_word(self, raw_doc: RawDocument) -> List[ProcessedTextSection]:
        """
        Processes a Word document using the paragraph hierarchy
        extracted by WordLoader. Heading paragraphs become section
        boundaries.
        """
        paragraphs = raw_doc.extra_metadata.get("paragraphs", [])
        if not paragraphs and raw_doc.raw_text:
            return self._process_plain_text(raw_doc)

        sections = []
        current_heading = None
        current_text    = []

        for para in paragraphs:
            style = para.get("style", "Normal")
            text  = self._clean_text(para.get("text", ""))

            if not text:
                continue

            if style in self.HEADING_STYLES or style.startswith("Heading"):
                if current_text:
                    sections.append(ProcessedTextSection(
                        content="\n".join(current_text),
                        section_heading=current_heading,
                        source_file=raw_doc.file_name,
                    ))
                    current_text = []
                current_heading = text
            else:
                current_text.append(text)

        if current_text:
            sections.append(ProcessedTextSection(
                content="\n".join(current_text),
                section_heading=current_heading,
                source_file=raw_doc.file_name,
            ))

        return sections

    def _process_html(self, raw_doc: RawDocument) -> List[ProcessedTextSection]:
        """
        Processes HTML using the paragraph list from HTMLLoader.
        H1-H4 tags become section boundaries.
        """
        paragraphs = raw_doc.extra_metadata.get("paragraphs", [])
        sections   = []
        current_heading = None
        current_text    = []

        for para in paragraphs:
            style = para.get("style", "P").upper()
            text  = self._clean_text(para.get("text", ""))

            if not text:
                continue

            if style in ("H1","H2","H3","H4","H5","H6"):
                if current_text:
                    sections.append(ProcessedTextSection(
                        content="\n".join(current_text),
                        section_heading=current_heading,
                        source_file=raw_doc.file_name,
                    ))
                    current_text = []
                current_heading = text
            else:
                current_text.append(text)

        if current_text:
            sections.append(ProcessedTextSection(
                content="\n".join(current_text),
                section_heading=current_heading,
                source_file=raw_doc.file_name,
            ))

        return sections

    def _process_email(self, raw_doc: RawDocument) -> List[ProcessedTextSection]:
        """
        Processes email body as a single section.
        Email subject becomes the section heading.
        """
        subject    = raw_doc.extra_metadata.get("subject", "")
        body_plain = raw_doc.extra_metadata.get("body_plain", raw_doc.raw_text or "")
        body_plain = self._clean_text(body_plain)

        if not body_plain:
            return []

        # Split email at reply boundaries (lines starting with "From:" or "On ... wrote:")
        reply_pattern = re.compile(
            r"^(From:|On .{5,80} wrote:|>{1,}\s)", re.MULTILINE
        )
        parts = reply_pattern.split(body_plain)

        sections = []
        for i, part in enumerate(parts):
            part = part.strip()
            if len(part) > 80:
                sections.append(ProcessedTextSection(
                    content=part,
                    section_heading=subject if i == 0 else f"[Reply {i}] {subject}",
                    source_file=raw_doc.file_name,
                ))

        if not sections and body_plain:
            sections = [ProcessedTextSection(
                content=body_plain,
                section_heading=subject,
                source_file=raw_doc.file_name,
            )]

        return sections

    def _process_plain_text(self, raw_doc: RawDocument) -> List[ProcessedTextSection]:
        """Fallback: treat the entire raw_text as one section."""
        text = self._clean_text(raw_doc.raw_text or "")
        if not text:
            return []
        return [ProcessedTextSection(
            content=text,
            section_heading=raw_doc.file_name,
            source_file=raw_doc.file_name,
        )]

    def _clean_text(self, text: str) -> str:
        """
        Removes boilerplate, normalises whitespace, strips control chars.
        """
        if not text:
            return ""

        # Remove boilerplate patterns
        for pattern in self.BOILERPLATE_PATTERNS:
            text = re.sub(pattern, "", text, flags=re.MULTILINE | re.IGNORECASE)

        # Normalise whitespace
        text = re.sub(r"\r\n|\r", "\n", text)        # Normalise line endings
        text = re.sub(r"\t", " ", text)               # Tabs → spaces
        text = re.sub(r" {2,}", " ", text)            # Multiple spaces → one
        text = re.sub(r"\n{3,}", "\n\n", text)        # 3+ newlines → 2

        return text.strip()

    def _looks_like_heading(self, line: str) -> bool:
        """
        Heuristic: is this line likely a section heading?

        Conditions that suggest a heading:
        - Short line (< 100 chars)
        - All caps or title case
        - Matches heading numbering patterns (1., 1.1, A., etc.)
        - Contains no sentence-ending punctuation
        """
        if len(line) > 120:
            return False
        if line.endswith((".", "!", "?")):
            return False

        # Numbered heading: "1.", "1.1", "A.", "Section 3"
        if re.match(r"^(\d+[\.\d]*)\s+\w|^[A-Z]\.\s+\w|^Section\s+\d", line):
            return True

        # All caps line
        if line.isupper() and len(line.split()) >= 2:
            return True

        return False