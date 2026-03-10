"""tests/phase2/test_table_processor.py — Table processor tests."""
import pytest
from ingestion.loaders.base_loader import RawDocument
from ingestion.processors.table_processor import TableProcessor


def make_word_doc_with_table(rows):
    return RawDocument(
        file_path="/tmp/t.docx", file_type="docx",
        file_name="fee_schedule.docx", source_system="sharepoint",
        extra_metadata={
            "paragraphs": [],
            "raw_tables": [{"table_index": 0, "rows": rows}],
            "images": [],
        },
    )


FEE_TABLE = [
    ["Fee Code", "Description",       "Amount USD", "Threshold"],
    ["FC001",    "Domestic Wire",      "25.00",      "< $10,000"],
    ["FC002",    "International Wire", "45.00",      "< $50,000"],
    ["FC003",    "RTGS Transfer",      "100.00",     "> $100,000"],
]


class TestTableProcessor:

    def test_extracts_one_table(self):
        doc    = make_word_doc_with_table(FEE_TABLE)
        tables = TableProcessor().process(doc)
        assert len(tables) == 1

    def test_correct_headers(self):
        tables  = TableProcessor().process(make_word_doc_with_table(FEE_TABLE))
        headers = tables[0].column_headers
        assert "Fee Code"    in headers
        assert "Amount USD"  in headers
        assert "Description" in headers

    def test_rows_are_dicts(self):
        tables = TableProcessor().process(make_word_doc_with_table(FEE_TABLE))
        for row in tables[0].rows_data:
            assert isinstance(row, dict)

    def test_row_count(self):
        tables = TableProcessor().process(make_word_doc_with_table(FEE_TABLE))
        assert tables[0].row_count == 3

    def test_values_correct(self):
        tables = TableProcessor().process(make_word_doc_with_table(FEE_TABLE))
        assert tables[0].rows_data[0]["Fee Code"]   == "FC001"
        assert tables[0].rows_data[0]["Amount USD"] == "25.00"

    def test_tables_not_flat_text(self):
        """Critical: rows must be dicts, never strings."""
        tables = TableProcessor().process(make_word_doc_with_table(FEE_TABLE))
        for t in tables:
            for row in t.rows_data:
                assert isinstance(row, dict), "Row must be dict not string"

    def test_summary_contains_column_names(self):
        p      = TableProcessor()
        tables = p.process(make_word_doc_with_table(FEE_TABLE))
        summary = p.generate_table_summary(tables[0])
        assert any(h.lower() in summary.lower() for h in tables[0].column_headers)

    def test_summary_contains_row_count(self):
        p      = TableProcessor()
        tables = p.process(make_word_doc_with_table(FEE_TABLE))
        summary = p.generate_table_summary(tables[0])
        assert "3" in summary

    def test_single_column_table_filtered(self):
        doc = make_word_doc_with_table([["Header"], ["Row1"], ["Row2"]])
        assert TableProcessor().process(doc) == []

    def test_clean_headers_deduplicates(self):
        p = TableProcessor()
        h = p._clean_headers(["Amount", "Amount", "Amount"])
        assert len(set(h)) == len(h)

    def test_clean_headers_fills_empty(self):
        p = TableProcessor()
        h = p._clean_headers(["Name", "", "Value"])
        assert all(x.strip() for x in h)

    def test_excel_sheet_processed(self):
        doc = RawDocument(
            file_path="/tmp/t.xlsx", file_type="xlsx",
            file_name="t.xlsx", source_system="sharepoint",
            extra_metadata={
                "sheets": [{
                    "sheet_name": "Limits",
                    "rows": [
                        ["Type",        "Amount",  "Currency"],
                        ["Daily Limit", "50000",   "USD"],
                        ["Monthly",     "500000",  "USD"],
                    ],
                    "row_count": 3, "col_count": 3,
                }],
                "sheet_count": 1, "total_rows": 3,
            },
        )
        tables = TableProcessor().process(doc)
        assert len(tables) == 1
        assert tables[0].row_count == 2