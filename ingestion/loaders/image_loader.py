"""
ingestion/loaders/image_loader.py
===================================
PURPOSE:
    Loads standalone image files (.png, .jpg, .jpeg, .tiff, .bmp)
    that are uploaded directly — not embedded inside a PDF or Word doc.

WHEN IS THIS USED:
    - Someone uploads a scanned circular as a PNG
    - A screenshot of a policy table saved as JPEG
    - A photographed approval form
    - Any image file dropped into the ingestion folder

WHAT IT DOES:
    Reads the image bytes and wraps them in a RawDocument so the
    rest of the pipeline (ImageProcessor → StorageWriter) can handle it
    exactly like an image extracted from a PDF.

    The image_processor will then:
    1. Run OCR → extract any text inside the image
    2. Classify: text_bearing / visual / mixed
    3. Generate caption from context (or Ollama if configured)
    4. StorageWriter stores OCR text as searchable chunk + caption embedding
"""

from pathlib import Path
from ingestion.loaders.base_loader import BaseLoader, RawDocument
from config.logging_config import get_logger

logger = get_logger(__name__)

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"}


class ImageLoader(BaseLoader):
    """Loads standalone image files into RawDocument format."""

    def load(self, file_path: str, source_system: str, **kwargs) -> RawDocument:
        path = Path(file_path)

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"ImageLoader does not support {path.suffix}. "
                f"Supported: {SUPPORTED_EXTENSIONS}"
            )

        raw_bytes = path.read_bytes()
        file_type = path.suffix.lower().lstrip(".")
        if file_type in ("jpg", "jpeg"):
            file_type = "jpg"

        logger.info(
            "image_loader_loaded",
            file=path.name,
            size_kb=round(len(raw_bytes) / 1024, 1),
        )

        return RawDocument(
            file_path=str(path),
            file_type=file_type,
            file_name=path.name,
            source_system=source_system,
            raw_bytes=raw_bytes,
            raw_text=None,
            extra_metadata={
                "page_texts":    {},     # No surrounding text for standalone images
                "scanned_pages": [],
                "page_count":    1,
                "is_standalone_image": True,
            },
        )