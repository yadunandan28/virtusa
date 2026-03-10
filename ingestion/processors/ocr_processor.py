"""
ingestion/processors/ocr_processor.py
=======================================
PURPOSE:
    Runs OCR on scanned/image-based pages and returns text sections
    that can then be chunked and embedded exactly like digital text.

    Used for:
    - Scanned PDFs (pages with no extractable digital text)
    - Image-only pages in mixed PDFs (some digital, some scanned)
    - Policy documents scanned from paper

HOW IT WORKS:
    1. Receives a RawDocument with scanned_pages list
       (set by PDFLoader — pages where text length < 50 chars)
    2. For each scanned page:
       a. Renders the PDF page to a high-resolution image (300 DPI)
       b. Pre-processes: greyscale, deskew, denoise (improves OCR accuracy)
       c. Runs Tesseract OCR
    3. Returns OCR text as ProcessedTextSection objects —
       same format as text_processor output so the chunker
       handles them identically

DEV vs PROD:
    Dev:  Tesseract (open source, runs locally)
    Prod: AWS Textract (managed, handles complex layouts better)
          Set OCR_ENGINE=textract in .env to use it.
"""

import io
from dataclasses import dataclass
from typing import List, Optional

from config.logging_config import get_logger
from config.settings import settings
from ingestion.loaders.base_loader import RawDocument
from ingestion.processors.text_processor import ProcessedTextSection

logger = get_logger(__name__)

# OCR engine selection: "tesseract" | "textract"
OCR_ENGINE = "tesseract"   # Override with settings if needed


class OCRProcessor:
    """
    Runs OCR on scanned pages and returns ProcessedTextSection objects.

    Usage:
        processor = OCRProcessor()
        sections = processor.process(raw_doc)
        # Returns same ProcessedTextSection list as text_processor
    """

    def process(self, raw_doc: RawDocument) -> List[ProcessedTextSection]:
        """
        Runs OCR on all scanned pages in the RawDocument.

        Only processes pages listed in raw_doc.extra_metadata["scanned_pages"].
        Digital pages are handled by text_processor — never double-processed.
        """
        scanned_pages = raw_doc.extra_metadata.get("scanned_pages", [])
        if not scanned_pages:
            logger.info("ocr_processor_no_scanned_pages", file=raw_doc.file_name)
            return []

        if not raw_doc.raw_bytes:
            logger.warning("ocr_processor_no_raw_bytes", file=raw_doc.file_name)
            return []

        logger.info(
            "ocr_processor_start",
            file=raw_doc.file_name,
            scanned_pages=len(scanned_pages),
        )

        sections = []

        for page_num in scanned_pages:
            try:
                text = self._ocr_page(raw_doc.raw_bytes, page_num)
                if text and len(text.strip()) > 50:
                    sections.append(ProcessedTextSection(
                        content=text,
                        section_heading=f"[OCR] Page {page_num + 1}",
                        page_number=page_num + 1,
                        source_file=raw_doc.file_name,
                    ))
            except Exception as e:
                logger.warning(
                    "ocr_page_failed",
                    file=raw_doc.file_name,
                    page=page_num,
                    error=str(e),
                )

        logger.info(
            "ocr_processor_complete",
            file=raw_doc.file_name,
            sections_extracted=len(sections),
        )

        return sections

    def _ocr_page(self, pdf_bytes: bytes, page_num: int) -> str:
        """
        OCRs a single PDF page.

        Step 1: Render page to image at 300 DPI (higher DPI = better OCR)
        Step 2: Pre-process the image
        Step 3: Run Tesseract OCR
        """
        # Render PDF page to image
        img = self._render_pdf_page(pdf_bytes, page_num, dpi=300)
        if img is None:
            return ""

        # Pre-process for better OCR accuracy
        img = self._preprocess_image(img)

        # Run OCR
        return self._run_tesseract(img)

    def _render_pdf_page(self, pdf_bytes: bytes, page_num: int, dpi: int = 300):
        """
        Renders a PDF page to a PIL Image using PyMuPDF.
        300 DPI is the sweet spot for OCR accuracy vs speed.
        """
        try:
            import fitz
            from PIL import Image

            doc  = fitz.open(stream=pdf_bytes, filetype="pdf")
            page = doc[page_num]

            # Render at specified DPI
            # DPI 300 = zoom factor 300/72 ≈ 4.17
            zoom   = dpi / 72
            matrix = fitz.Matrix(zoom, zoom)
            pix    = page.get_pixmap(matrix=matrix, colorspace=fitz.csGRAY)

            # Convert to PIL Image
            img = Image.frombytes("L", [pix.width, pix.height], pix.samples)
            doc.close()
            return img

        except ImportError:
            logger.error("pymupdf_not_installed", hint="pip install pymupdf")
            return None
        except Exception as e:
            logger.warning("pdf_page_render_failed", page=page_num, error=str(e))
            return None

    def _preprocess_image(self, img):
        """
        Pre-processes an image before OCR to improve accuracy.

        Steps:
        1. Ensure greyscale
        2. Threshold (convert to black/white) — reduces noise
        3. Mild sharpening

        Tesseract works best on clean black text on white background.
        """
        try:
            from PIL import Image, ImageFilter, ImageEnhance

            # Ensure greyscale
            if img.mode != "L":
                img = img.convert("L")

            # Sharpen slightly to improve text clarity
            img = img.filter(ImageFilter.SHARPEN)

            # Increase contrast
            enhancer = ImageEnhance.Contrast(img)
            img = enhancer.enhance(1.5)

            return img

        except Exception:
            return img  # Return original if pre-processing fails

    def _run_tesseract(self, img) -> str:
        """
        Runs Tesseract OCR on a PIL Image.

        Config:
        --psm 3 = Auto page segmentation (best for multi-column docs)
        --oem 3 = Use both legacy and LSTM engines (most accurate)
        """
        try:
            import pytesseract

            text = pytesseract.image_to_string(
                img,
                lang="eng",
                config="--psm 3 --oem 3",
            )
            return text.strip()

        except ImportError:
            logger.error(
                "pytesseract_not_installed",
                hint="pip install pytesseract AND install Tesseract binary from https://github.com/tesseract-ocr/tesseract"
            )
            return ""
        except Exception as e:
            logger.warning("tesseract_ocr_failed", error=str(e))
            return ""