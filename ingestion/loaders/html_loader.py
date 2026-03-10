"""
ingestion/loaders/html_loader.py
==================================
PURPOSE:
    Loads HTML files (Confluence page exports, SharePoint HTML exports)
    and extracts structured content: headings, paragraphs, and tables.

    Confluence exports pages as HTML with a predictable structure.
    We use BeautifulSoup to parse it into a clean document tree.
"""

from pathlib import Path
from typing import Optional

from bs4 import BeautifulSoup

from config.logging_config import get_logger
from ingestion.loaders.base_loader import BaseLoader, RawDocument

logger = get_logger(__name__)


class HTMLLoader(BaseLoader):
    """Loads HTML files using BeautifulSoup."""

    def load(
        self,
        source: str,
        source_system: str = "confluence",
        source_url: Optional[str] = None,
        source_doc_id: Optional[str] = None,
        modified_at: Optional[str] = None,
        **kwargs,
    ) -> RawDocument:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"HTML file not found: {source}")

        logger.info("html_loader_start", file=path.name)

        raw_bytes = path.read_bytes()
        html_text = raw_bytes.decode("utf-8", errors="ignore")

        soup = BeautifulSoup(html_text, "html.parser")

        # Remove navigation, headers, footers (boilerplate)
        for tag in soup.find_all(["nav", "header", "footer", "script", "style"]):
            tag.decompose()

        # Extract paragraphs with heading hierarchy
        paragraphs = []
        for tag in soup.find_all(["h1","h2","h3","h4","h5","h6","p","li"]):
            text = tag.get_text(separator=" ").strip()
            if text:
                paragraphs.append({
                    "text":  text,
                    "style": tag.name.upper(),   # H1, H2, P, LI
                })

        # Extract tables
        raw_tables = []
        for i, table in enumerate(soup.find_all("table")):
            rows = []
            for tr in table.find_all("tr"):
                row = [td.get_text(separator=" ").strip()
                       for td in tr.find_all(["td","th"])]
                if any(row):
                    rows.append(row)
            if rows:
                raw_tables.append({"table_index": i, "rows": rows})

        # Page title
        title = ""
        title_tag = soup.find("title") or soup.find("h1")
        if title_tag:
            title = title_tag.get_text().strip()

        full_text = "\n\n".join(p["text"] for p in paragraphs)

        logger.info(
            "html_loader_complete",
            file=path.name,
            paragraphs=len(paragraphs),
            tables=len(raw_tables),
            title=title[:60],
        )

        return RawDocument(
            file_path=str(path.absolute()),
            file_type="html",
            file_name=path.name,
            file_size_bytes=path.stat().st_size,
            raw_bytes=raw_bytes,
            raw_text=full_text,
            source_system=source_system,
            source_url=source_url or source_doc_id,
            source_doc_id=source_doc_id,
            modified_at=modified_at,
            extra_metadata={
                "title":       title,
                "paragraphs":  paragraphs,
                "raw_tables":  raw_tables,
                "para_count":  len(paragraphs),
                "table_count": len(raw_tables),
            },
        )