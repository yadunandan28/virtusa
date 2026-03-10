"""
ingestion/loaders/word_loader.py
=================================
PURPOSE:
    Loads .docx Word documents and returns a RawDocument with
    full text, paragraph structure, and embedded image bytes.

WHY WORD DOCS NEED SPECIAL HANDLING:
    Word documents have rich structure — headings, paragraphs,
    tables, inline images. python-docx gives us access to all of
    this natively. We preserve heading hierarchy so the chunker
    can use section boundaries as natural split points.
"""

from pathlib import Path
from typing import Optional

from config.logging_config import get_logger
from ingestion.loaders.base_loader import BaseLoader, RawDocument

logger = get_logger(__name__)


class WordLoader(BaseLoader):
    """Loads .docx files using python-docx."""

    def load(
        self,
        source: str,
        source_system: str = "sharepoint",
        source_url: Optional[str] = None,
        source_doc_id: Optional[str] = None,
        modified_at: Optional[str] = None,
        **kwargs,
    ) -> RawDocument:
        try:
            from docx import Document
        except ImportError:
            raise ImportError("python-docx required: pip install python-docx")

        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Word file not found: {source}")

        logger.info("word_loader_start", file=path.name)

        raw_bytes = path.read_bytes()
        doc       = Document(path)

        # Extract paragraphs with their style (heading level vs body)
        paragraphs = []
        full_text_parts = []

        for para in doc.paragraphs:
            text  = para.text.strip()
            style = para.style.name if para.style else "Normal"
            if text:
                paragraphs.append({"text": text, "style": style})
                full_text_parts.append(text)

        # Extract table data (will be passed to table_processor)
        raw_tables = []
        for i, tbl in enumerate(doc.tables):
            rows = []
            for row in tbl.rows:
                rows.append([cell.text.strip() for cell in row.cells])
            raw_tables.append({"table_index": i, "rows": rows})

        # Extract embedded images
        images = []
        for rel in doc.part.rels.values():
            if "image" in rel.reltype:
                try:
                    img_bytes = rel.target_part.blob
                    images.append({
                        "name":  rel.target_ref,
                        "bytes": img_bytes,
                        "size":  len(img_bytes),
                    })
                except Exception:
                    pass

        full_text = "\n\n".join(full_text_parts)

        logger.info(
            "word_loader_complete",
            file=path.name,
            paragraphs=len(paragraphs),
            tables=len(raw_tables),
            images=len(images),
        )

        return RawDocument(
            file_path=str(path.absolute()),
            file_type="docx",
            file_name=path.name,
            file_size_bytes=path.stat().st_size,
            raw_bytes=raw_bytes,
            raw_text=full_text,
            source_system=source_system,
            source_url=source_url,
            source_doc_id=source_doc_id,
            modified_at=modified_at,
            extra_metadata={
                "paragraphs":  paragraphs,   # [{text, style}] — preserves heading hierarchy
                "raw_tables":  raw_tables,   # [{table_index, rows}]
                "images":      images,       # [{name, bytes, size}]
                "para_count":  len(paragraphs),
                "table_count": len(raw_tables),
                "image_count": len(images),
            },
        )