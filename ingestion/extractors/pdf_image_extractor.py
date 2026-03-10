"""
ingestion/extractors/pdf_image_extractor.py
============================================
PURPOSE:
    Extracts embedded images from PDF files using PyMuPDF (fitz).
    Called by image_processor._extract_from_pdf().

    This is a dedicated extractor so the image_processor stays clean
    and this logic can be tested independently.

WHAT IT DOES:
    1. Opens PDF from raw bytes
    2. Iterates every page
    3. For each page, gets the list of embedded images (xref IDs)
    4. Extracts each image as raw bytes
    5. Filters out tiny images (logos, icons, decorative elements)
    6. Returns a list of RawImageData objects

FILTER LOGIC:
    Images smaller than MIN_WIDTH x MIN_HEIGHT pixels are discarded.
    In banking PDFs, useful images (charts, diagrams, screenshots)
    are always at least 100x100px. Smaller ones are decorative.
"""

from dataclasses import dataclass, field
from typing import List, Optional

from config.logging_config import get_logger

logger = get_logger(__name__)

MIN_WIDTH_PX  = 100
MIN_HEIGHT_PX = 100


@dataclass
class RawImageData:
    """
    Raw image bytes extracted from a PDF page, before captioning.

    Fields:
        image_index:  Global index across all pages (0-based)
        page_number:  1-based page number where image appears
        image_bytes:  PNG or JPEG bytes
        width_px:     Image width in pixels
        height_px:    Image height in pixels
        ext:          Original format: png | jpeg | jpg
        xref:         PyMuPDF internal reference (for debugging)
    """
    image_index:  int
    page_number:  int
    image_bytes:  bytes
    width_px:     int
    height_px:    int
    ext:          str = "png"
    xref:         int = 0


class PDFImageExtractor:
    """
    Extracts images from a PDF given its raw bytes.

    Usage:
        extractor = PDFImageExtractor()
        images = extractor.extract(pdf_bytes, file_name="policy.pdf")
        for img in images:
            print(f"Page {img.page_number}: {img.width_px}x{img.height_px}")
    """

    def extract(
        self,
        pdf_bytes: bytes,
        file_name: str = "document.pdf",
        min_width:  int = MIN_WIDTH_PX,
        min_height: int = MIN_HEIGHT_PX,
    ) -> List[RawImageData]:
        """
        Extracts all qualifying images from a PDF.

        Args:
            pdf_bytes:  Raw PDF file bytes
            file_name:  Original filename (for logging only)
            min_width:  Minimum width in px to keep (default 100)
            min_height: Minimum height in px to keep (default 100)

        Returns:
            List of RawImageData, one per qualifying image
        """
        try:
            import fitz  # PyMuPDF
        except ImportError:
            logger.error(
                "pymupdf_not_installed",
                hint="pip install pymupdf",
            )
            return []

        images      = []
        img_index   = 0
        total_found = 0
        total_kept  = 0

        try:
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")

            for page_num in range(len(doc)):
                page     = doc[page_num]
                img_list = page.get_images(full=True)

                for img_info in img_list:
                    xref = img_info[0]
                    total_found += 1

                    try:
                        base_image = doc.extract_image(xref)
                        width      = base_image.get("width",  0)
                        height     = base_image.get("height", 0)
                        ext        = base_image.get("ext",    "png").lower()
                        img_bytes  = base_image["image"]

                        # Skip images that are too small
                        if width < min_width or height < min_height:
                            logger.info(
                                "pdf_image_skipped_too_small",
                                page=page_num + 1,
                                width=width,
                                height=height,
                            )
                            continue

                        # Normalise to PNG if not already PNG/JPEG
                        if ext not in ("png", "jpeg", "jpg"):
                            img_bytes = self._convert_to_png(img_bytes)
                            ext = "png"

                        images.append(RawImageData(
                            image_index=img_index,
                            page_number=page_num + 1,
                            image_bytes=img_bytes,
                            width_px=width,
                            height_px=height,
                            ext=ext,
                            xref=xref,
                        ))
                        img_index  += 1
                        total_kept += 1

                    except Exception as e:
                        logger.warning(
                            "pdf_image_extract_error",
                            file=file_name,
                            page=page_num + 1,
                            xref=xref,
                            error=str(e),
                        )

            doc.close()

        except Exception as e:
            logger.error(
                "pdf_image_extraction_failed",
                file=file_name,
                error=str(e),
            )

        logger.info(
            "pdf_image_extractor_complete",
            file=file_name,
            total_found=total_found,
            total_kept=total_kept,
            filtered_out=total_found - total_kept,
        )

        return images

    def _convert_to_png(self, img_bytes: bytes) -> bytes:
        """
        Converts image bytes to PNG format using Pillow.
        Used for uncommon formats like TIFF, BMP, etc.
        Falls back to original bytes if Pillow not available.
        """
        try:
            import io
            from PIL import Image
            img = Image.open(io.BytesIO(img_bytes))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()
        except Exception:
            return img_bytes  # Return as-is if conversion fails