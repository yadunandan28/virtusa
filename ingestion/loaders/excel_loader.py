"""
ingestion/loaders/excel_loader.py
===================================
PURPOSE:
    Loads .xlsx/.xlsm Excel files and returns a RawDocument with
    all sheets preserved as raw table data.

WHY EXCEL IS ALWAYS TREATED AS TABLES:
    Excel files in a banking context are almost exclusively
    fee schedules, rate tables, threshold matrices, and reports.
    Every sheet is a table. We never treat Excel as plain text.
    The table_processor handles the actual structuring.
"""

from pathlib import Path
from typing import Optional

from config.logging_config import get_logger
from ingestion.loaders.base_loader import BaseLoader, RawDocument

logger = get_logger(__name__)


class ExcelLoader(BaseLoader):
    """Loads .xlsx files using openpyxl."""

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
            import openpyxl
        except ImportError:
            raise ImportError("openpyxl required: pip install openpyxl")

        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Excel file not found: {source}")

        logger.info("excel_loader_start", file=path.name)

        raw_bytes = path.read_bytes()

        # Load workbook (data_only=True reads values not formulas)
        wb = openpyxl.load_workbook(
            path,
            data_only=True,      # Get computed values, not formula strings
            read_only=True,      # Memory-efficient for large files
        )

        sheets = []
        total_rows = 0

        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = []
            for row in ws.iter_rows(values_only=True):
                # Convert all cells to string, skip entirely empty rows
                row_data = [str(cell) if cell is not None else "" for cell in row]
                if any(cell for cell in row_data):   # skip blank rows
                    rows.append(row_data)

            sheets.append({
                "sheet_name":  sheet_name,
                "rows":        rows,
                "row_count":   len(rows),
                "col_count":   max((len(r) for r in rows), default=0),
            })
            total_rows += len(rows)

        wb.close()

        logger.info(
            "excel_loader_complete",
            file=path.name,
            sheets=len(sheets),
            total_rows=total_rows,
        )

        return RawDocument(
            file_path=str(path.absolute()),
            file_type="xlsx",
            file_name=path.name,
            file_size_bytes=path.stat().st_size,
            raw_bytes=raw_bytes,
            raw_text=None,           # Excel has no meaningful raw text
            source_system=source_system,
            source_url=source_url,
            source_doc_id=source_doc_id,
            modified_at=modified_at,
            extra_metadata={
                "sheets":      sheets,       # [{sheet_name, rows, row_count, col_count}]
                "sheet_count": len(sheets),
                "total_rows":  total_rows,
            },
        )