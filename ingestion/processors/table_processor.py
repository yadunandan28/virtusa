"""
ingestion/processors/table_processor.py
=========================================
PURPOSE:
    Extracts tables from documents and stores them as structured
    JSON rows in PostgreSQL — NOT as flattened plain text.

    This is PATH B in the ingestion pipeline:
    Tables → Structured Table Parsing → PostgreSQL rows + Summary Embedding

THE CRITICAL DESIGN (repeated from architecture):
    WRONG approach: table → "Fee Code | Amount | Threshold\nFC001 | 25 | <10000"
    RIGHT approach: table → [{fee_code: FC001, amount: 25, threshold: "<10000"}]

    Storing as structured rows means:
    1. The LLM gets accurate data — no misaligned columns
    2. SQL queries can filter: WHERE row_data->>'fee_code' = 'FC001'
    3. A natural language summary is generated and embedded for
       semantic discovery — the best of both worlds

SOURCES HANDLED:
    - PDF tables: via PDFTableExtractor (Camelot + pdfplumber)
    - Word tables: via rows extracted by WordLoader
    - Excel sheets: via ExcelLoader (every sheet is a table)
    - HTML tables: via HTMLLoader

OUTPUT:
    List of ProcessedTable objects, each ready to be saved as a
    TableRecord in PostgreSQL + a summary embedding in ChromaDB.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from config.logging_config import get_logger
from ingestion.loaders.base_loader import RawDocument

logger = get_logger(__name__)


@dataclass
class ProcessedTable:
    """
    A single table extracted from a document, ready for storage.

    Fields:
        table_index:     Position of this table in the document (0-based)
        page_number:     Page where the table appears (PDFs)
        table_title:     Caption detected above/below the table
        column_headers:  List of column names (from first row)
        rows_data:       List of dicts: [{column: value, ...}]
        row_count:       Number of data rows (excluding header)
        column_count:    Number of columns
        summary:         Natural language description (generated later by LLM)
        source_file:     Original filename
        extraction_tool: Which tool extracted this table (camelot/pdfplumber/openpyxl)
    """
    table_index:     int
    column_headers:  List[str]
    rows_data:       List[Dict[str, Any]]
    row_count:       int = 0
    column_count:    int = 0
    page_number:     Optional[int] = None
    table_title:     Optional[str] = None
    summary:         Optional[str] = None
    source_file:     str = ""
    extraction_tool: str = "unknown"

    def __post_init__(self):
        self.row_count    = len(self.rows_data)
        self.column_count = len(self.column_headers)


class TableProcessor:
    """
    Extracts tables from a RawDocument and returns ProcessedTable objects.

    Usage:
        processor = TableProcessor()
        tables = processor.process(raw_doc)
        for table in tables:
            print(table.column_headers)
            print(table.rows_data[:3])
    """

    def process(self, raw_doc: RawDocument) -> List[ProcessedTable]:
        """
        Routes to the appropriate table extraction method based on file_type.
        """
        logger.info(
            "table_processor_start",
            file=raw_doc.file_name,
            file_type=raw_doc.file_type,
        )

        if raw_doc.file_type == "pdf":
            tables = self._process_pdf_tables(raw_doc)
        elif raw_doc.file_type in ("docx", "doc"):
            tables = self._process_word_tables(raw_doc)
        elif raw_doc.file_type == "xlsx":
            tables = self._process_excel_tables(raw_doc)
        elif raw_doc.file_type == "html":
            tables = self._process_html_tables(raw_doc)
        else:
            tables = []

        # Filter out trivial tables (single row or single column — likely headers/footers)
        tables = [t for t in tables if t.row_count >= 1 and t.column_count >= 2]

        logger.info(
            "table_processor_complete",
            file=raw_doc.file_name,
            tables_found=len(tables),
        )

        return tables

    def _process_pdf_tables(self, raw_doc: RawDocument) -> List[ProcessedTable]:
        """
        Extracts tables from PDFs using Camelot (lattice mode for bordered tables)
        and pdfplumber (stream mode for borderless tables).

        Strategy:
        1. Try Camelot lattice first (best for tables with visible borders)
        2. Fall back to pdfplumber stream mode (for borderless/whitespace tables)
        """
        from ingestion.extractors.pdf_table_extractor import PDFTableExtractor
        extractor = PDFTableExtractor()
        return extractor.extract(raw_doc)

    def _process_word_tables(self, raw_doc: RawDocument) -> List[ProcessedTable]:
        """
        Processes tables extracted by WordLoader.
        Treats the first row as headers.
        """
        raw_tables = raw_doc.extra_metadata.get("raw_tables", [])
        tables     = []

        for raw_tbl in raw_tables:
            rows_raw = raw_tbl.get("rows", [])
            if len(rows_raw) < 2:
                continue  # Need at least a header row + one data row

            headers   = self._clean_headers(rows_raw[0])
            rows_data = []

            for row in rows_raw[1:]:
                # Pad or trim row to match header count
                row_padded = row + [""] * max(0, len(headers) - len(row))
                row_padded = row_padded[:len(headers)]
                row_dict   = dict(zip(headers, row_padded))
                if any(v.strip() for v in row_dict.values()):
                    rows_data.append(row_dict)

            if rows_data:
                tables.append(ProcessedTable(
                    table_index=raw_tbl["table_index"],
                    column_headers=headers,
                    rows_data=rows_data,
                    source_file=raw_doc.file_name,
                    extraction_tool="python-docx",
                ))

        return tables

    def _process_excel_tables(self, raw_doc: RawDocument) -> List[ProcessedTable]:
        """
        Processes Excel sheets extracted by ExcelLoader.
        Each sheet becomes one table. First row = headers.
        """
        sheets = raw_doc.extra_metadata.get("sheets", [])
        tables = []

        for i, sheet in enumerate(sheets):
            rows_raw  = sheet.get("rows", [])
            if len(rows_raw) < 2:
                continue

            headers   = self._clean_headers(rows_raw[0])
            rows_data = []

            for row in rows_raw[1:]:
                row_padded = row + [""] * max(0, len(headers) - len(row))
                row_padded = row_padded[:len(headers)]
                row_dict   = dict(zip(headers, row_padded))
                if any(str(v).strip() for v in row_dict.values()):
                    rows_data.append(row_dict)

            if rows_data:
                tables.append(ProcessedTable(
                    table_index=i,
                    column_headers=headers,
                    rows_data=rows_data,
                    table_title=sheet.get("sheet_name"),
                    source_file=raw_doc.file_name,
                    extraction_tool="openpyxl",
                ))

        return tables

    def _process_html_tables(self, raw_doc: RawDocument) -> List[ProcessedTable]:
        """
        Processes tables extracted by HTMLLoader.
        Treats first row as headers if it contains <th> elements.
        """
        raw_tables = raw_doc.extra_metadata.get("raw_tables", [])
        tables     = []

        for raw_tbl in raw_tables:
            rows_raw = raw_tbl.get("rows", [])
            if len(rows_raw) < 2:
                continue

            headers   = self._clean_headers(rows_raw[0])
            rows_data = []

            for row in rows_raw[1:]:
                row_padded = row + [""] * max(0, len(headers) - len(row))
                row_padded = row_padded[:len(headers)]
                row_dict   = dict(zip(headers, row_padded))
                if any(v.strip() for v in row_dict.values()):
                    rows_data.append(row_dict)

            if rows_data:
                tables.append(ProcessedTable(
                    table_index=raw_tbl["table_index"],
                    column_headers=headers,
                    rows_data=rows_data,
                    source_file=raw_doc.file_name,
                    extraction_tool="beautifulsoup4",
                ))

        return tables

    def generate_table_summary(self, table: ProcessedTable) -> str:
        """
        Generates a plain English summary of a table for embedding.

        This is what gets stored in the vector DB for semantic search.
        The actual row data stays in PostgreSQL for precise retrieval.

        For production: replace this with an LLM call to GPT-4o/Stellar.
        For dev: use this rule-based template.

        Example output:
            "Table with 4 columns and 12 rows containing data about:
             Fee Code, Amount USD, Transfer Type, Threshold.
             Appears on page 7 of Wire Transfer SOP v3.1."
        """
        cols_preview = ", ".join(table.column_headers[:6])
        if len(table.column_headers) > 6:
            cols_preview += f" (and {len(table.column_headers) - 6} more)"

        parts = [
            f"Table with {table.column_count} columns and {table.row_count} rows.",
            f"Columns: {cols_preview}.",
        ]

        if table.table_title:
            parts.append(f"Title: {table.table_title}.")
        if table.page_number:
            parts.append(f"Found on page {table.page_number}.")
        if table.source_file:
            parts.append(f"Source: {table.source_file}.")

        # Add a sample of values from the first row for context
        if table.rows_data:
            sample_vals = ", ".join(
                f"{k}: {v}" for k, v in list(table.rows_data[0].items())[:4]
                if v and str(v).strip()
            )
            if sample_vals:
                parts.append(f"Sample row: {sample_vals}.")

        return " ".join(parts)

    def _clean_headers(self, header_row: List[str]) -> List[str]:
        """
        Cleans header row values.
        Handles duplicate headers by appending _2, _3, etc.
        Handles empty headers by generating col_1, col_2, etc.
        """
        cleaned  = []
        seen     = {}

        for i, h in enumerate(header_row):
            h = str(h).strip()
            h = h.replace("\n", " ").replace("\r", "")

            if not h:
                h = f"col_{i+1}"

            # Handle duplicates
            if h in seen:
                seen[h] += 1
                h = f"{h}_{seen[h]}"
            else:
                seen[h] = 1

            cleaned.append(h)

        return cleaned