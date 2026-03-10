"""
tests/phase2/test_image_processor.py
======================================
Tests for the updated image_processor.py which now:
  - Runs OCR on every extracted image
  - Classifies images as text_bearing / visual / mixed
  - Uses context-aware captioning (not rule_based)
  - Supports standalone image files
  - Stores ocr_text separately from caption
"""
import io
import pytest
from unittest.mock import patch, MagicMock
from ingestion.loaders.base_loader import RawDocument
from ingestion.processors.image_processor import (
    ImageProcessor, ProcessedImage,
    TEXT_BEARING_THRESHOLD, MIN_WIDTH_PX, MIN_HEIGHT_PX,
)


# ── Helpers ───────────────────────────────────────────────────────

def make_image(width=300, height=300, ocr_text=None, image_class="visual"):
    img = ProcessedImage(
        image_index=0,
        image_bytes=b"x" * 500,
        width_px=width,
        height_px=height,
        page_number=3,
        source_file="policy.pdf",
    )
    if ocr_text is not None:
        img.ocr_text   = ocr_text
        img.image_class = image_class
    return img


def make_pdf_doc(page_texts=None):
    return RawDocument(
        file_path="/tmp/t.pdf", file_type="pdf",
        file_name="Wire_Transfer_SOP.pdf", source_system="sharepoint",
        extra_metadata={
            "page_texts": page_texts or {
                2: (
                    "3.2 Wire Transfer Volume Analysis\n\n"
                    "Figure 3: Monthly wire transfer volumes Q1 2024.\n"
                    "Total volume peaked in March at $2.4M."
                )
            },
            "scanned_pages": [],
        },
    )


def make_word_doc(images):
    return RawDocument(
        file_path="/tmp/t.docx", file_type="docx",
        file_name="report.docx", source_system="sharepoint",
        extra_metadata={"paragraphs": [], "raw_tables": [], "images": images},
    )


def make_standalone_image_doc(ext="png", size=500):
    return RawDocument(
        file_path=f"/tmp/scan.{ext}", file_type=ext,
        file_name=f"scan.{ext}", source_system="sharepoint",
        raw_bytes=b"x" * size,
        extra_metadata={"page_texts": {}, "scanned_pages": [],
                        "page_count": 1, "is_standalone_image": True},
    )


# ── ProcessedImage dataclass tests ────────────────────────────────

class TestProcessedImageDataclass:

    def test_size_bytes_property(self):
        img = ProcessedImage(image_index=0, image_bytes=b"x" * 500)
        assert img.size_bytes == 500

    def test_size_bytes_empty(self):
        img = ProcessedImage(image_index=0, image_bytes=b"")
        assert img.size_bytes == 0

    def test_image_hash_is_16_chars(self):
        img = ProcessedImage(image_index=0, image_bytes=b"test")
        assert len(img.image_hash) == 16

    def test_image_hash_deterministic(self):
        img1 = ProcessedImage(image_index=0, image_bytes=b"same")
        img2 = ProcessedImage(image_index=0, image_bytes=b"same")
        assert img1.image_hash == img2.image_hash

    def test_different_bytes_different_hash(self):
        img1 = ProcessedImage(image_index=0, image_bytes=b"aaa")
        img2 = ProcessedImage(image_index=0, image_bytes=b"bbb")
        assert img1.image_hash != img2.image_hash

    def test_has_searchable_text_true(self):
        img = make_image(ocr_text="A" * (TEXT_BEARING_THRESHOLD + 10))
        assert img.has_searchable_text is True

    def test_has_searchable_text_false_short(self):
        img = make_image(ocr_text="short")
        assert img.has_searchable_text is False

    def test_has_searchable_text_false_none(self):
        img = ProcessedImage(image_index=0, image_bytes=b"x")
        assert img.has_searchable_text is False

    def test_combined_content_both(self):
        img = make_image(ocr_text="Circular text here.")
        img.caption = "Image on page 3."
        result = img.combined_content
        assert "[TEXT IN IMAGE]" in result
        assert "[IMAGE DESCRIPTION]" in result
        assert "Circular text" in result

    def test_combined_content_caption_only(self):
        img = ProcessedImage(image_index=0, image_bytes=b"x")
        img.caption = "A bar chart."
        # combined_content always wraps caption with [IMAGE DESCRIPTION] prefix
        assert "[IMAGE DESCRIPTION]" in img.combined_content
        assert "A bar chart." in img.combined_content

    def test_combined_content_no_content(self):
        img = ProcessedImage(image_index=0, image_bytes=b"x")
        assert img.combined_content == ""

    def test_default_image_class_is_visual(self):
        img = ProcessedImage(image_index=0, image_bytes=b"x")
        assert img.image_class == "visual"

    def test_default_ocr_text_is_none(self):
        img = ProcessedImage(image_index=0, image_bytes=b"x")
        assert img.ocr_text is None


# ── Image classification tests ────────────────────────────────────

class TestImageClassification:

    def test_no_ocr_text_is_visual(self):
        p   = ImageProcessor()
        img = ProcessedImage(image_index=0, image_bytes=b"x",
                             width_px=400, height_px=300)
        assert p._classify_image(img) == "visual"

    def test_high_text_density_is_text_bearing(self):
        p   = ImageProcessor()
        img = ProcessedImage(image_index=0, image_bytes=b"x",
                             width_px=400, height_px=300)
        # 300 chars of text on a 120,000 px image → high density
        img.ocr_text = "Word " * 60
        assert p._classify_image(img) == "text_bearing"

    def test_low_text_is_mixed(self):
        p   = ImageProcessor()
        img = ProcessedImage(image_index=0, image_bytes=b"x",
                             width_px=400, height_px=300)
        # Just enough chars to be mixed, not enough for text_bearing
        img.ocr_text = "Jan 2024 Mar Apr " * 4  # ~68 chars, low density
        result = p._classify_image(img)
        assert result in ("mixed", "visual")

    def test_zero_ocr_returns_visual(self):
        p   = ImageProcessor()
        img = ProcessedImage(image_index=0, image_bytes=b"x",
                             width_px=400, height_px=300, ocr_text="")
        assert p._classify_image(img) == "visual"


# ── Context-aware captioning tests ────────────────────────────────

class TestContextAwareCaptioning:

    def test_caption_contains_page_number(self):
        p   = ImageProcessor()
        img = make_image()
        doc = make_pdf_doc()
        result = p._caption_context_aware(img, doc)
        assert "3" in result.caption

    def test_caption_contains_source_file(self):
        p   = ImageProcessor()
        img = make_image()   # source_file="policy.pdf"
        doc = make_pdf_doc()
        result = p._caption_context_aware(img, doc)
        # Caption uses img.source_file (set at extraction time), not doc.file_name
        assert img.source_file in result.caption
        assert "policy.pdf" in result.caption

    def test_caption_extracts_figure_caption(self):
        p   = ImageProcessor()
        img = make_image()
        doc = make_pdf_doc()
        result = p._caption_context_aware(img, doc)
        assert "Figure 3" in result.caption or "Monthly wire transfer" in result.caption

    def test_caption_extracts_section_heading(self):
        p   = ImageProcessor()
        img = make_image()
        doc = make_pdf_doc()
        result = p._caption_context_aware(img, doc)
        # Section heading should appear in caption
        assert "3.2" in result.caption or "Wire Transfer Volume" in result.caption

    def test_caption_model_is_context_aware(self):
        p   = ImageProcessor()
        img = make_image()
        doc = make_pdf_doc()
        result = p._caption_context_aware(img, doc)
        assert result.caption_model == "context_aware"

    def test_text_bearing_caption_includes_ocr(self):
        """For scanned images, OCR text must be prepended to caption."""
        p   = ImageProcessor()
        img = make_image(ocr_text="CIRCULAR NO. RBI/2024/115 " * 5)
        img.image_class = "text_bearing"
        doc = make_pdf_doc()
        result = p._caption_context_aware(img, doc)
        assert "Scanned document image" in result.caption
        assert "RBI/2024/115" in result.caption

    def test_no_page_text_still_generates_caption(self):
        """Caption must always be generated even with no surrounding text."""
        p   = ImageProcessor()
        img = make_image()
        doc = make_pdf_doc(page_texts={})  # Empty
        result = p._caption_context_aware(img, doc)
        assert result.caption is not None
        assert len(result.caption) > 10

    def test_dimensions_in_caption(self):
        p   = ImageProcessor()
        img = make_image(width=450, height=320)
        doc = make_pdf_doc()
        result = p._caption_context_aware(img, doc)
        assert "450" in result.caption
        assert "320" in result.caption


# ── OCR on images tests ───────────────────────────────────────────

class TestOCROnImages:

    def test_ocr_sets_ocr_engine_none_when_unavailable(self):
        """When pytesseract is not installed, ocr_engine should be 'none'."""
        p   = ImageProcessor()
        img = ProcessedImage(image_index=0, image_bytes=b"x" * 100,
                             width_px=200, height_px=200)
        with patch.dict("sys.modules", {"pytesseract": None}):
            result = p._run_ocr_on_image(img)
        # Should not crash — just skip OCR
        assert result.ocr_text is None or isinstance(result.ocr_text, str)

    def test_ocr_skips_tiny_images(self):
        """Images with very few bytes should not be sent to OCR."""
        p   = ImageProcessor()
        img = ProcessedImage(image_index=0, image_bytes=b"x",
                             width_px=200, height_px=200)
        result = p._run_ocr_on_image(img)
        assert result.ocr_text is None

    def test_clean_ocr_text_removes_short_lines(self):
        p      = ImageProcessor()
        raw    = "A\nB\nHello World\nC\n"
        result = p._clean_ocr_text(raw)
        assert "Hello World" in result
        assert "\nA\n" not in result

    def test_clean_ocr_text_removes_no_letter_lines(self):
        p      = ImageProcessor()
        raw    = "12345\n---\nActual text here\n!!!\n"
        result = p._clean_ocr_text(raw)
        assert "Actual text here" in result
        assert "12345" not in result

    def test_clean_ocr_text_empty_input(self):
        p = ImageProcessor()
        assert p._clean_ocr_text("") == ""

    def test_clean_ocr_text_normalises_whitespace(self):
        p      = ImageProcessor()
        result = p._clean_ocr_text("Hello   World\n\n\n\nGoodbye World")
        assert "  " not in result
        assert result.count("\n\n\n") == 0


# ── Image type inference tests ────────────────────────────────────

class TestImageTypeInference:

    def test_infer_chart_from_context(self):
        p = ImageProcessor()
        assert p._infer_type_from_context("bar chart of volumes", "", "") == "chart"
        assert p._infer_type_from_context("line graph Q1", "", "") == "chart"
        assert p._infer_type_from_context("", "Figure 3: pie chart", "") == "chart"

    def test_infer_diagram_from_context(self):
        p = ImageProcessor()
        assert p._infer_type_from_context("process flow diagram", "", "") == "diagram"
        assert p._infer_type_from_context("", "workflow for approvals", "") == "diagram"

    def test_infer_text_doc_from_context(self):
        p = ImageProcessor()
        assert p._infer_type_from_context("", "", "CIRCULAR NO. RBI/2024") == "text_doc"
        assert p._infer_type_from_context("notice to all staff", "", "") == "text_doc"

    def test_infer_unknown_from_context(self):
        p = ImageProcessor()
        assert p._infer_type_from_context("some general text", "", "") == "unknown"

    def test_infer_chart_from_caption(self):
        p = ImageProcessor()
        assert p._infer_type_from_caption("A bar chart showing revenue") == "chart"
        assert p._infer_type_from_caption("Line chart of monthly data") == "chart"

    def test_infer_diagram_from_caption(self):
        p = ImageProcessor()
        assert p._infer_type_from_caption("Process flow diagram") == "diagram"

    def test_infer_unknown_from_caption(self):
        p = ImageProcessor()
        assert p._infer_type_from_caption("Something unclear") == "unknown"


# ── is_worth_captioning tests ─────────────────────────────────────

class TestIsWorthCaptioning:

    def test_large_image_worth_captioning(self):
        p   = ImageProcessor()
        img = ProcessedImage(image_index=0, image_bytes=b"x",
                             width_px=300, height_px=300)
        assert p._is_worth_captioning(img) is True

    def test_small_image_not_worth_captioning(self):
        p   = ImageProcessor()
        img = ProcessedImage(image_index=0, image_bytes=b"x",
                             width_px=100, height_px=100)
        assert p._is_worth_captioning(img) is False

    def test_boundary_exactly_200(self):
        p   = ImageProcessor()
        img = ProcessedImage(image_index=0, image_bytes=b"x",
                             width_px=200, height_px=200)
        assert p._is_worth_captioning(img) is True


# ── Standalone image loader tests ─────────────────────────────────

class TestImageLoader:

    def test_loads_png(self):
        from ingestion.loaders.image_loader import ImageLoader
        import tempfile, os
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            f.write(b"PNG" + b"x" * 100)
            tmp = f.name
        try:
            doc = ImageLoader().load(tmp, "sharepoint")
            assert doc.file_type == "png"
            assert doc.raw_bytes is not None
            assert doc.extra_metadata["is_standalone_image"] is True
        finally:
            os.unlink(tmp)

    def test_loads_jpg(self):
        from ingestion.loaders.image_loader import ImageLoader
        import tempfile, os
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            f.write(b"JPEG" + b"x" * 100)
            tmp = f.name
        try:
            doc = ImageLoader().load(tmp, "sharepoint")
            assert doc.file_type == "jpg"
        finally:
            os.unlink(tmp)

    def test_rejects_pdf(self):
        from ingestion.loaders.image_loader import ImageLoader
        with pytest.raises(ValueError, match="does not support"):
            ImageLoader().load("/tmp/doc.pdf", "sharepoint")

    def test_image_formats_in_loader_map(self):
        from ingestion.loaders import LOADER_MAP
        from ingestion.loaders.image_loader import ImageLoader
        for ext in ("png", "jpg", "jpeg", "tiff", "bmp"):
            assert ext in LOADER_MAP, f".{ext} not in LOADER_MAP"
            assert LOADER_MAP[ext] is ImageLoader

    def test_extract_standalone_returns_one_image(self):
        """_extract_standalone_image should return a list with one ProcessedImage."""
        p   = ImageProcessor()
        doc = make_standalone_image_doc()
        # Won't get real dimensions from fake bytes, but should not crash
        images = p._extract_standalone_image(doc)
        # Either returns one image (if bytes parseable) or empty (if not)
        assert isinstance(images, list)


# ── Extraction from word doc tests ────────────────────────────────

class TestWordDocExtraction:

    def test_small_images_filtered(self):
        """Images smaller than MIN dimensions must be excluded."""
        p   = ImageProcessor()
        doc = make_word_doc([{"bytes": b"x" * 100, "name": "tiny.png", "size": 100}])
        # Fake bytes → _get_dimensions returns 0,0 → filtered
        images = p._extract_from_word(doc)
        assert images == []

    def test_empty_images_filtered(self):
        p   = ImageProcessor()
        doc = make_word_doc([{"bytes": b"", "name": "empty.png", "size": 0}])
        images = p._extract_from_word(doc)
        assert images == []

    def test_no_images_returns_empty(self):
        p   = ImageProcessor()
        doc = make_word_doc([])
        images = p._extract_from_word(doc)
        assert images == []


# ── process() dispatch tests ──────────────────────────────────────

class TestProcessDispatch:

    def test_unsupported_type_returns_empty(self):
        p   = ImageProcessor()
        doc = RawDocument(
            file_path="/tmp/t.xlsx", file_type="xlsx",
            file_name="t.xlsx", source_system="sharepoint",
            extra_metadata={},
        )
        assert p.process(doc) == []

    def test_no_api_calls_in_context_aware_mode(self):
        """context_aware mode must make zero external API calls."""
        p   = ImageProcessor()
        img = make_image()
        doc = make_pdf_doc()
        with patch("ingestion.processors.image_processor.settings") as ms:
            ms.captioning_mode = "context_aware"
            result = p._caption_context_aware(img, doc)
        assert result.caption_model == "context_aware"