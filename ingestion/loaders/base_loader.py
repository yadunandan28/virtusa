"""
ingestion/loaders/base_loader.py
================================
PURPOSE:
    Defines the abstract base class that every document loader inherits.

WHY AN ABSTRACT BASE:
    Every source system (SharePoint PDF, Confluence HTML, Outlook email)
    needs to be loaded differently, but the rest of the pipeline always
    receives the same standardised RawDocument object.

    Without a base class, the pipeline would need to know about every
    source format. With it, you can add a new loader (e.g., Notion) and
    the pipeline picks it up automatically.

WHAT A LOADER DOES:
    1. Accepts a file path, bytes, or URL
    2. Reads the raw content
    3. Returns a RawDocument with:
       - raw_text (if extractable)
       - raw_bytes (for binary formats like PDF images)
       - file_type ("pdf", "docx", "xlsx", "html", "eml", "msg")
       - source_metadata (filename, size, modified_at, source_url)

    The processors then work on the RawDocument — they never touch
    the filesystem directly.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class RawDocument:
    """
    Standardised container returned by every loader.

    This is what gets passed to the processors. It holds the raw
    content in whatever form the loader could extract it, plus
    enough metadata to build the Document record in PostgreSQL.

    Fields:
        file_path:      Original file path (for reference/audit)
        file_type:      Normalised type string: pdf | docx | xlsx | html | eml | msg
        file_name:      Original filename (used in citations)
        file_size_bytes:File size in bytes
        raw_bytes:      Raw file bytes — used for image extraction and OCR
        raw_text:       Pre-extracted text (if the loader can get it cheaply)
        source_system:  Where the file came from: sharepoint | confluence | email | pdf | etc.
        source_url:     URL or path to the original in the source system
        source_doc_id:  Document ID in the source system (SharePoint item ID, etc.)
        modified_at:    When the source document was last modified (ISO 8601)
        extra_metadata: Any additional loader-specific metadata
    """
    file_path:       str
    file_type:       str                        # pdf | docx | xlsx | html | eml | msg
    file_name:       str
    file_size_bytes: int = 0
    raw_bytes:       Optional[bytes] = None     # Full file bytes (needed for image extraction)
    raw_text:        Optional[str]  = None      # Pre-extracted text (optional shortcut)
    source_system:   str = "unknown"
    source_url:      Optional[str] = None
    source_doc_id:   Optional[str] = None
    modified_at:     Optional[str] = None
    extra_metadata:  dict = field(default_factory=dict)


class BaseLoader(ABC):
    """
    Abstract base class for all document loaders.

    Subclasses must implement:
        load(source) -> RawDocument

    Usage:
        loader = PDFLoader()
        raw_doc = loader.load("path/to/policy.pdf")
        # raw_doc.raw_bytes contains the PDF bytes
        # raw_doc.file_type == "pdf"
    """

    @abstractmethod
    def load(self, source: str, **kwargs) -> RawDocument:
        """
        Load a document from the given source.

        Args:
            source: File path, URL, or identifier for the document
            **kwargs: Loader-specific options (e.g., source_system, source_url)

        Returns:
            RawDocument ready for processing
        """
        raise NotImplementedError

    def _build_base_metadata(self, path: str, file_type: str) -> dict:
        """Helper to build common metadata from a file path."""
        p = Path(path)
        return {
            "file_name":       p.name,
            "file_size_bytes": p.stat().st_size if p.exists() else 0,
            "file_type":       file_type,
        }

    @staticmethod
    def detect_file_type(path: str) -> str:
        """
        Detects file type from extension.

        Returns one of: pdf | docx | doc | xlsx | xls | html | eml | msg | unknown
        """
        suffix = Path(path).suffix.lower().lstrip(".")
        type_map = {
            "pdf":  "pdf",
            "docx": "docx",
            "doc":  "doc",
            "xlsx": "xlsx",
            "xlsm": "xlsx",
            "xls":  "xlsx",
            "html": "html",
            "htm":  "html",
            "eml":  "eml",
            "msg":  "msg",
            "txt":  "txt",
        }
        return type_map.get(suffix, "unknown")