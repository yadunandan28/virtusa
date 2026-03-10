"""
ingestion/extractors/pdf_table_extractor.py
=============================================
PURPOSE:
    Extracts tables from PDFs using two complementary tools:

    1. Camelot (lattice mode)  — for tables with visible borders/grid lines
    2. pdfplumber (stream mode) — for borderless tables using whitespace alignment

    Most banking PDFs have both types:
    - Fee schedules → bordered grid → Camelot lattice
    - Threshold tables in policy docs → whitespace-aligned → pdfplumber stream

STRATEGY:
    Try Camelot first. If it finds tables with high accuracy (>85%), use them.
    For pages where Camelot finds nothing or low accuracy, try pdfplumber.
    Combine and deduplicate results.
"""

import tempfile
import os
from typing import List, Optional

from config.logging_config import get_logger
from ingestion.loaders.base_loader import RawDocument

logger = get_logger(__name__)


class PDFTableExtractor:
    """
    Extracts tables from PDFs using Camelot + pdfplumber.

    Used internally by table_processor._process_pdf_tables().
    """

    CAMELOT_ACCURACY_THRESHOLD = 85.0  # % — below this, fall back to pdfplumber

    def extract(self, raw_doc: RawDocument) -> list:
        """
        Extracts all tables from a PDF RawDocument.

        Returns a list of ProcessedTable objects.
        """
        from ingestion.processors.table_processor import ProcessedTable

        if not raw_doc.raw_bytes:
            return []

        # Write bytes to temp file (Camelot and pdfplumber need file paths)
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(raw_doc.raw_bytes)
                tmp_path = tmp.name

            tables = self._extract_with_camelot(tmp_path, raw_doc.file_name)

            if not tables:
                logger.info(
                    "camelot_found_no_tables_trying_pdfplumber",
                    file=raw_doc.file_name,
                )
                tables = self._extract_with_pdfplumber(tmp_path, raw_doc.file_name)

        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

        return tables

    def _extract_with_camelot(self, pdf_path: str, file_name: str) -> list:
        """
        Extracts tables using Camelot in lattice mode.
        Best for tables with visible borders (grid lines).

        Camelot returns TableList with accuracy scores.
        We only keep tables above our accuracy threshold.
        """
        try:
            import camelot
        except ImportError:
            logger.warning("camelot_not_installed", hint="pip install camelot-py[cv]")
            return []

        from ingestion.processors.table_processor import ProcessedTable, TableProcessor

        try:
            # pages="all" processes every page
            table_list = camelot.read_pdf(
                pdf_path,
                pages="all",
                flavor="lattice",   # For bordered tables
            )
        except Exception as e:
            logger.warning("camelot_extraction_failed", file=file_name, error=str(e))
            return []

        tables     = []
        processor  = TableProcessor()

        for i, tbl in enumerate(table_list):
            accuracy = tbl.accuracy

            if accuracy < self.CAMELOT_ACCURACY_THRESHOLD:
                logger.info(
                    "camelot_table_low_accuracy_skipping",
                    table_index=i,
                    accuracy=accuracy,
                )
                continue

            df      = tbl.df
            if df.empty or len(df) < 2:
                continue

            rows_raw = df.values.tolist()
            rows_raw = [[str(cell).strip() for cell in row] for row in rows_raw]

            headers   = processor._clean_headers(rows_raw[0])
            rows_data = []

            for row in rows_raw[1:]:
                row_padded = row + [""] * max(0, len(headers) - len(row))
                row_padded = row_padded[:len(headers)]
                row_dict   = dict(zip(headers, row_padded))
                if any(v.strip() for v in row_dict.values()):
                    rows_data.append(row_dict)

            if not rows_data:
                continue

            page_num = tbl.page

            processed = ProcessedTable(
                table_index=i,
                column_headers=headers,
                rows_data=rows_data,
                page_number=page_num,
                source_file=file_name,
                extraction_tool="camelot-lattice",
            )
            processed.summary = processor.generate_table_summary(processed)
            tables.append(processed)

        logger.info(
            "camelot_extraction_complete",
            file=file_name,
            tables_found=len(tables),
        )
        return tables

    def _extract_with_pdfplumber(self, pdf_path: str, file_name: str) -> list:
        """
        Extracts tables using pdfplumber in stream mode.
        Best for borderless tables aligned by whitespace.
        """
        try:
            import pdfplumber
        except ImportError:
            logger.warning("pdfplumber_not_installed", hint="pip install pdfplumber")
            return []

        from ingestion.processors.table_processor import ProcessedTable, TableProcessor

        tables    = []
        processor = TableProcessor()

        try:
            with pdfplumber.open(pdf_path) as pdf:
                table_global_index = 0

                for page_num, page in enumerate(pdf.pages):
                    page_tables = page.extract_tables({
                        "vertical_strategy":   "lines_strict",
                        "horizontal_strategy": "lines_strict",
                        "snap_tolerance":       3,
                        "join_tolerance":       3,
                    })

                    if not page_tables:
                        # Try with text strategy for borderless tables
                        page_tables = page.extract_tables({
                            "vertical_strategy":   "text",
                            "horizontal_strategy": "text",
                            "snap_tolerance":       5,
                        })

                    for tbl in (page_tables or []):
                        if not tbl or len(tbl) < 2:
                            continue

                        rows_raw = [[str(cell or "").strip() for cell in row] for row in tbl]

                        headers   = processor._clean_headers(rows_raw[0])
                        rows_data = []

                        for row in rows_raw[1:]:
                            row_padded = row + [""] * max(0, len(headers) - len(row))
                            row_padded = row_padded[:len(headers)]
                            row_dict   = dict(zip(headers, row_padded))
                            if any(v.strip() for v in row_dict.values()):
                                rows_data.append(row_dict)

                        if not rows_data:
                            continue

                        processed = ProcessedTable(
                            table_index=table_global_index,
                            column_headers=headers,
                            rows_data=rows_data,
                            page_number=page_num + 1,
                            source_file=file_name,
                            extraction_tool="pdfplumber-stream",
                        )
                        processed.summary = processor.generate_table_summary(processed)
                        tables.append(processed)
                        table_global_index += 1

        except Exception as e:
            logger.warning("pdfplumber_extraction_failed", file=file_name, error=str(e))

        logger.info(
            "pdfplumber_extraction_complete",
            file=file_name,
            tables_found=len(tables),
        )
        return tables