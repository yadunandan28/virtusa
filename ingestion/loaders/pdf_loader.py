"""
ingestion/loaders/pdf_loader.py
================================
PURPOSE:
    Loads PDF files from the filesystem and returns a RawDocument.

    PDFs are the most complex source type because they can contain:
    - Digital text (directly extractable)
    - Scanned pages (needs OCR)
    - Embedded tables (needs Camelot/pdfplumber)
    - Embedded images and charts (needs PyMuPDF)

    This loader only READS the file. The processors handle extraction.

WHY KEEP RAW BYTES:
    We store raw_bytes so that:
    1. The image extractor (pdf_image_extractor.py) can pull images
       using PyMuPDF on the original bytes
    2. The table extractor (pdf_table_extractor.py) can run Camelot
       on the original bytes
    3. OCR processor can re-process pages that have no extractable text

    If we only stored extracted text, we'd lose images and tables.
"""

from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF

from config.logging_config import get_logger
from ingestion.loaders.base_loader import BaseLoader, RawDocument

logger = get_logger(__name__)


class PDFLoader(BaseLoader):
    """
    Loads a PDF file and performs a quick first-pass text extraction.

    The quick text extraction lets downstream processors know which
    pages are digital (have text) vs scanned (empty text → need OCR).
    """

    def load(
        self,
        source: str,
        source_system: str = "pdf",
        source_url: Optional[str] = None,
        source_doc_id: Optional[str] = None,
        modified_at: Optional[str] = None,
        **kwargs,
    ) -> RawDocument:
        """
        Load a PDF from a file path.

        Args:
            source:         Absolute or relative path to the PDF file
            source_system:  Where it came from (sharepoint | confluence | pdf)
            source_url:     URL of the original document (for citations)
            source_doc_id:  ID in the source system
            modified_at:    Last modified timestamp (ISO 8601)

        Returns:
            RawDocument with raw_bytes populated and a per-page text map
            stored in extra_metadata["page_texts"]
        """
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {source}")
        if not path.suffix.lower() == ".pdf":
            raise ValueError(f"Expected .pdf file, got: {path.suffix}")

        logger.info("pdf_loader_start", file=path.name, size_bytes=path.stat().st_size)

        # Read raw bytes (needed for image extraction and table extraction)
        raw_bytes = path.read_bytes()

        # Quick first-pass text extraction using PyMuPDF
        # This gives us per-page text so we know which pages are digital vs scanned
        page_texts = {}
        page_count = 0
        total_text_length = 0

        try:
            doc = fitz.open(stream=raw_bytes, filetype="pdf")
            page_count = len(doc)

            for page_num in range(page_count):
                page = doc[page_num]
                text = page.get_text("text").strip()
                page_texts[page_num] = text
                total_text_length += len(text)

            doc.close()

        except Exception as e:
            logger.warning("pdf_text_extraction_failed", file=path.name, error=str(e))
            # Don't fail — OCR processor will handle scanned pages

        # Determine if the PDF is mostly digital or mostly scanned
        # A page with < 50 chars of text is likely scanned
        scanned_pages = [
            p for p, text in page_texts.items()
            if len(text) < 50
        ]
        is_mostly_scanned = len(scanned_pages) > (page_count * 0.5) if page_count else False

        logger.info(
            "pdf_loader_complete",
            file=path.name,
            pages=page_count,
            scanned_pages=len(scanned_pages),
            total_text_chars=total_text_length,
            is_mostly_scanned=is_mostly_scanned,
        )

        return RawDocument(
            file_path=str(path.absolute()),
            file_type="pdf",
            file_name=path.name,
            file_size_bytes=path.stat().st_size,
            raw_bytes=raw_bytes,
            # Concatenated text as a quick preview (full extraction done by text_processor)
            raw_text="\n\n".join(
                f"[Page {p+1}]\n{text}"
                for p, text in page_texts.items()
                if text
            ) or None,
            source_system=source_system,
            source_url=source_url,
            source_doc_id=source_doc_id,
            modified_at=modified_at,
            extra_metadata={
                "page_count":        page_count,
                "page_texts":        page_texts,      # {page_num: text}
                "scanned_pages":     scanned_pages,   # [page_nums needing OCR]
                "is_mostly_scanned": is_mostly_scanned,
                "total_text_chars":  total_text_length,
            },
        )