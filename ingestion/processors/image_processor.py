"""
ingestion/processors/image_processor.py
=========================================

THE FULL PICTURE — what this file does and why:

Banking documents contain three kinds of images:

  TYPE A — Pure visual (chart, diagram, photo)
      No readable text inside the image.
      Example: a bar chart of wire transfer volumes,
               a process flow diagram.
      Solution: context-aware caption from surrounding text.

  TYPE B — Text-bearing image (scanned notice, screenshot, form)
      The image IS the text — it's a photograph of a document.
      Example: a scanned circular from the regulator,
               a screenshot of a policy table,
               a photographed approval form.
      Solution: OCR extracts ALL text from the image pixels.
               This text becomes a searchable text chunk.
               Without this, all information in the image is LOST.

  TYPE C — Mixed (chart WITH annotations, diagram WITH labels)
      Has both visual content and embedded text.
      Example: a bar chart with data labels and footnotes,
               a process diagram with text in each box.
      Solution: OCR extracts the text labels/annotations FIRST.
               Then context-aware caption adds visual description.
               Both combined = rich, accurate caption.

WHY TYPE B IS CRITICAL FOR BANKING:
  Many banking documents include:
  - Scanned regulatory circulars (RBI, SEBI, etc.)
  - Photographed approval signatures
  - Screenshots of system outputs
  - Images of filled forms
  All of this is TEXT trapped inside image pixels.
  Without OCR on images, your RAG system cannot answer ANY
  question about these documents.

HOW RETRIEVAL WORKS AFTER THIS FIX:
  Type A image stored as:  "Section: Wire Transfer Policy.
                            Figure 3: Monthly volumes Q1 2024."
  → Retrievable by: "what does the volume chart show"

  Type B image stored as:  "[OCR TEXT] CIRCULAR NO. RBI/2024/115
                            All banks must implement two-factor
                            authentication for wire transfers above
                            USD 50,000 effective 1 April 2024."
  → Retrievable by: "what is the RBI circular about authentication"
                    "what is the threshold for two-factor auth"
                    "when does the new authentication rule start"

  Type C image stored as:  "[OCR TEXT] Jan: 1.2M Feb: 1.8M Mar: 2.4M
                            [VISUAL] Bar chart showing wire transfer
                            volumes Q1 2024. Section: Volume Analysis."
  → Retrievable by both visual queries AND specific value queries

API CALL POLICY (zero cost default):
  OCR:              Tesseract — runs locally, zero cost
  Context caption:  Pure Python — zero cost
  Ollama (opt):     Local LLaVA — zero cost if self-hosted
  OpenAI (opt):     Paid, demo only, never in production
"""

import base64
import hashlib
import io
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from config.logging_config import get_logger
from config.settings import settings
from ingestion.loaders.base_loader import RawDocument

logger = get_logger(__name__)

# Image size thresholds
MIN_WIDTH_PX      = 100    # Images smaller than this are decorative — skip
MIN_HEIGHT_PX     = 100
VLM_MIN_WIDTH_PX  = 200    # Only worth calling a VLM for images this size+
VLM_MIN_HEIGHT_PX = 200

# OCR: images with more than this many characters of extracted text
# are classified as TYPE B (text-bearing) or TYPE C (mixed)
TEXT_BEARING_THRESHOLD = 50   # chars — if OCR finds > 50 chars, text is significant

# Context window for surrounding page text
CONTEXT_WINDOW_CHARS = 400


@dataclass
class ProcessedImage:
    """
    A fully processed image ready for storage.

    KEY FIELDS FOR RETRIEVAL:
        ocr_text:   ALL text extracted from inside the image pixels.
                    Stored as a separate TEXT CHUNK in ChromaDB.
                    This is what makes text-bearing images searchable.

        caption:    Description of the image for visual/context search.
                    Stored as an IMAGE CAPTION embedding in ChromaDB.

        image_class: "text_bearing" | "visual" | "mixed"
                    Determines storage strategy.

    STORAGE STRATEGY BY TYPE:
        text_bearing:  ocr_text → text chunk in ChromaDB (searchable as text)
                       caption  → image caption in ChromaDB (for context)
        visual:        caption  → image caption in ChromaDB only
        mixed:         ocr_text → text chunk in ChromaDB
                       caption (combined) → image caption in ChromaDB
    """
    image_index:    int
    image_bytes:    bytes
    width_px:       int = 0
    height_px:      int = 0
    page_number:    Optional[int] = None
    image_type:     str = "unknown"       # chart | diagram | table_screenshot | text_doc | photo
    image_class:    str = "visual"        # visual | text_bearing | mixed
    caption:        Optional[str] = None  # Visual/context description → image embedding
    ocr_text:       Optional[str] = None  # Text found inside image → text chunk
    extracted_data: Optional[Dict[str, Any]] = None
    caption_model:  str = "context_aware"
    ocr_engine:     str = "none"
    source_file:    str = ""

    @property
    def size_bytes(self) -> int:
        return len(self.image_bytes) if self.image_bytes else 0

    @property
    def image_hash(self) -> str:
        return hashlib.sha256(self.image_bytes).hexdigest()[:16]

    @property
    def has_searchable_text(self) -> bool:
        """True if this image contains extracted text worth indexing."""
        return bool(self.ocr_text and len(self.ocr_text.strip()) > TEXT_BEARING_THRESHOLD)

    @property
    def combined_content(self) -> str:
        """
        Returns everything we know about this image as a single string.
        This is the richest possible representation for embedding.
        """
        parts = []
        if self.ocr_text and self.ocr_text.strip():
            parts.append(f"[TEXT IN IMAGE] {self.ocr_text.strip()}")
        if self.caption:
            parts.append(f"[IMAGE DESCRIPTION] {self.caption}")
        return "\n".join(parts) if parts else (self.caption or "")


class ImageProcessor:
    """
    Unified image intelligence processor.

    For every image found in a document:
    1. Run OCR to extract any text inside the image
    2. Classify: is it text-bearing, visual, or mixed?
    3. Generate an appropriate caption
    4. Return a ProcessedImage with both ocr_text and caption populated

    The storage_writer then stores:
    - ocr_text as a searchable text chunk (if text was found)
    - caption as an image embedding
    """

    def process(self, raw_doc: RawDocument) -> List[ProcessedImage]:
        """
        Full processing pipeline for all images in a document.
        """
        logger.info("image_processor_start", file=raw_doc.file_name)

        # Step 1: Extract raw images from the document
        if raw_doc.file_type == "pdf":
            images = self._extract_from_pdf(raw_doc)
        elif raw_doc.file_type in ("docx", "doc"):
            images = self._extract_from_word(raw_doc)
        elif raw_doc.file_type in ("png", "jpg", "jpeg", "tiff", "bmp"):
            # Standalone image file (uploaded directly)
            images = self._extract_standalone_image(raw_doc)
        else:
            return []

        if not images:
            return []

        # Step 2: Process each image
        mode      = getattr(settings, "captioning_mode", "context_aware")
        processed = []
        text_bearing_count = 0
        visual_count       = 0

        for img in images:
            try:
                # Always run OCR first — zero cost, catches text-bearing images
                img = self._run_ocr_on_image(img)

                # Classify based on OCR results
                img.image_class = self._classify_image(img)

                if img.image_class == "text_bearing":
                    # Image is mostly/entirely text — OCR text IS the content
                    # Caption is secondary (just for context)
                    img = self._caption_context_aware(img, raw_doc)
                    text_bearing_count += 1

                elif img.image_class == "mixed":
                    # Has both text and visual content
                    # OCR text already extracted; add visual caption on top
                    if mode == "ollama" and self._is_worth_captioning(img):
                        img = self._caption_ollama(img)
                    elif mode == "openai" and self._is_worth_captioning(img):
                        img = self._caption_openai(img)
                    else:
                        img = self._caption_context_aware(img, raw_doc)
                    # Enrich caption with OCR text for mixed images
                    if img.ocr_text:
                        img.caption = (
                            f"{img.caption}\n"
                            f"[Text found in image]: {img.ocr_text[:300]}"
                        )
                    visual_count += 1

                else:
                    # Pure visual image — caption is everything
                    if mode == "ollama" and self._is_worth_captioning(img):
                        img = self._caption_ollama(img)
                    elif mode == "openai" and self._is_worth_captioning(img):
                        img = self._caption_openai(img)
                    else:
                        img = self._caption_context_aware(img, raw_doc)
                    visual_count += 1

            except Exception as e:
                logger.warning("image_processing_failed",
                               index=img.image_index, error=str(e))
                img = self._caption_context_aware(img, raw_doc)

            processed.append(img)

        logger.info(
            "image_processor_complete",
            file=raw_doc.file_name,
            total=len(processed),
            text_bearing=text_bearing_count,
            visual=visual_count,
            mode=mode,
        )
        return processed

    # ── OCR on individual images (the key new feature) ────────────

    def _run_ocr_on_image(self, img: ProcessedImage) -> ProcessedImage:
        """
        Runs Tesseract OCR on an individual image to extract any
        text embedded within the image pixels.

        This is different from page-level OCR (which handles entire
        scanned PDF pages). This runs on each extracted image to catch:
        - Scanned notices/circulars embedded in digital PDFs
        - Screenshots of policy documents
        - Images of filled forms
        - Charts with text annotations and data labels
        - Diagrams with text labels in boxes

        Zero cost — Tesseract runs locally.

        Sets:
            img.ocr_text  — all text found inside the image
            img.ocr_engine — "tesseract" or "none" if unavailable
        """
        if not img.image_bytes or len(img.image_bytes) < 200:
            return img

        try:
            import pytesseract
            from PIL import Image as PILImage

            pil_img = PILImage.open(io.BytesIO(img.image_bytes))

            # Pre-process for better OCR accuracy
            pil_img = self._preprocess_for_ocr(pil_img)

            # Run OCR
            # --psm 3: auto page segmentation (best for unknown layouts)
            # --oem 3: use both legacy and LSTM engines
            text = pytesseract.image_to_string(
                pil_img,
                lang="eng",
                config="--psm 3 --oem 3",
            ).strip()

            # Clean up OCR noise (single chars, excessive whitespace)
            text = self._clean_ocr_text(text)

            if text:
                img.ocr_text   = text
                img.ocr_engine = "tesseract"
                logger.info(
                    "image_ocr_extracted",
                    index=img.image_index,
                    chars=len(text),
                    page=img.page_number,
                )

        except ImportError:
            logger.warning(
                "pytesseract_not_installed",
                hint="pip install pytesseract  AND  install Tesseract binary: "
                     "https://github.com/UB-Mannheim/tesseract/wiki"
            )
            img.ocr_engine = "none"
        except Exception as e:
            logger.warning("image_ocr_failed", index=img.image_index, error=str(e))

        return img

    def _classify_image(self, img: ProcessedImage) -> str:
        """
        Classifies an image based on how much text OCR found inside it.

        text_bearing: > 50% of content is text (scanned docs, screenshots)
                      OCR text is the primary searchable content.

        mixed:        Has significant text AND visual content (annotated charts,
                      labeled diagrams)
                      Both OCR text AND visual caption needed.

        visual:       Little or no text found (pure charts, photos, logos)
                      Only visual caption needed.
        """
        ocr_chars = len(img.ocr_text.strip()) if img.ocr_text else 0
        img_area  = img.width_px * img.height_px

        if ocr_chars == 0:
            return "visual"

        # Estimate text density: chars per 10,000 pixels
        text_density = (ocr_chars / max(img_area, 1)) * 10000

        if ocr_chars > 200 and text_density > 0.5:
            # High text density — this image IS a text document
            return "text_bearing"
        elif ocr_chars > TEXT_BEARING_THRESHOLD:
            # Some text (annotations, labels) but also visual content
            return "mixed"
        else:
            return "visual"

    # ── Context-aware captioning (FREE, default) ──────────────────

    def _caption_context_aware(
        self, img: ProcessedImage, raw_doc: RawDocument
    ) -> ProcessedImage:
        """
        Builds a caption from text surrounding the image in the document.
        Zero API calls. Uses the document author's own words.

        For text-bearing images, the OCR text is already the main content.
        This adds document location and section context on top.
        """
        page_num    = img.page_number or 1
        page_text   = ""
        fig_caption = ""
        section     = ""

        page_texts = raw_doc.extra_metadata.get("page_texts", {})
        if page_num - 1 in page_texts:
            page_text = page_texts[page_num - 1]
        elif page_num - 2 in page_texts:
            page_text = page_texts[page_num - 2]

        if page_text:
            fig_match = re.search(
                r"(Figure|Fig\.?|Chart|Exhibit|Appendix|Circular|Notice)\s*[\d\.]*[:\-–]?\s*[^\n]{5,100}",
                page_text, re.IGNORECASE,
            )
            if fig_match:
                fig_caption = fig_match.group(0).strip()

            heading_match = re.search(
                r"^(\d+[\.\d]*\s+[A-Z][^\n]{5,80}|[A-Z][A-Z\s]{5,50})$",
                page_text, re.MULTILINE,
            )
            if heading_match:
                section = heading_match.group(0).strip()

        parts = [
            f"Image ({img.width_px}x{img.height_px}px) "
            f"on page {page_num} of {img.source_file}."
        ]

        if section:
            parts.append(f"Section: '{section}'.")
        if fig_caption:
            parts.append(f"Figure: '{fig_caption}'.")
        if page_text and not fig_caption:
            parts.append(f"Context: {page_text.strip()[:200]}")

        # For text-bearing images, prepend OCR text to the caption
        # so the caption itself is fully searchable
        if img.image_class == "text_bearing" and img.ocr_text:
            img.caption = (
                f"[Scanned document image] {img.ocr_text.strip()[:500]}\n"
                + " ".join(parts)
            )
        else:
            img.caption = " ".join(parts)

        img.caption_model = "context_aware"
        img.image_type    = self._infer_type_from_context(page_text, fig_caption, img.ocr_text or "")
        return img

    # ── Ollama local VLM (FREE if self-hosted, best for visual) ───

    def _caption_ollama(self, img: ProcessedImage) -> ProcessedImage:
        """
        Generates caption using local LLaVA model via Ollama.
        Best for pure visual images (charts, diagrams) where OCR
        can't describe what the image MEANS visually.
        Falls back to context_aware if Ollama is not running.
        """
        try:
            import requests
            b64    = base64.b64encode(img.image_bytes).decode("utf-8")
            prompt = (
                "You are analysing an image from a banking policy document. "
                "Describe what you see precisely and factually. "
                "If a chart: state type, metric shown, time period, key values. "
                "If a process diagram: describe steps and decision points. "
                "If a table: describe columns and notable data. "
                "3 sentences max. Only describe what is visibly present."
            )
            response = requests.post(
                "http://localhost:11434/api/generate",
                json={"model": "llava", "prompt": prompt,
                      "images": [b64], "stream": False},
                timeout=60,
            )
            response.raise_for_status()
            caption = response.json().get("response", "").strip()

            if caption and len(caption) > 20:
                # For mixed images, append OCR text to the Ollama caption
                if img.image_class == "mixed" and img.ocr_text:
                    caption += f"\n[Text in image]: {img.ocr_text[:300]}"
                img.caption       = caption
                img.caption_model = "ollama/llava"
                img.image_type    = self._infer_type_from_caption(caption)
                return img

        except Exception as e:
            logger.warning("ollama_not_available", error=str(e),
                           fallback="context_aware")

        return self._caption_context_aware(img, RawDocument(
            file_path="", file_type="unknown",
            file_name=img.source_file, extra_metadata={},
        ))

    # ── OpenAI GPT-4o Vision (PAID, demo only) ────────────────────

    def _caption_openai(self, img: ProcessedImage) -> ProcessedImage:
        """
        GPT-4o Vision captioning. Paid. Demo only.
        NOT suitable for production banking (data privacy).
        """
        try:
            from openai import OpenAI
            client = OpenAI(api_key=settings.openai_api_key)
            b64    = base64.b64encode(img.image_bytes).decode("utf-8")

            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": [
                    {"type": "text", "text": (
                        "Describe this banking document image precisely. "
                        "Chart: type, axes, key values, trends. "
                        "Diagram: process flow, decision points. "
                        "3 sentences max. Be factual."
                    )},
                    {"type": "image_url", "image_url": {
                        "url": f"data:image/png;base64,{b64}",
                        "detail": "low",
                    }},
                ]}],
                max_tokens=200, temperature=0,
            )
            caption = (response.choices[0].message.content or "").strip()
            if caption:
                if img.image_class == "mixed" and img.ocr_text:
                    caption += f"\n[Text in image]: {img.ocr_text[:300]}"
                img.caption       = caption
                img.caption_model = "gpt-4o"
                img.image_type    = self._infer_type_from_caption(caption)
                return img
        except Exception as e:
            logger.warning("openai_caption_failed", error=str(e))

        return self._caption_context_aware(img, RawDocument(
            file_path="", file_type="unknown",
            file_name=img.source_file, extra_metadata={},
        ))

    # ── Extraction ────────────────────────────────────────────────

    def _extract_from_pdf(self, raw_doc: RawDocument) -> List[ProcessedImage]:
        from ingestion.extractors.pdf_image_extractor import PDFImageExtractor
        if not raw_doc.raw_bytes:
            return []
        raw_images = PDFImageExtractor().extract(raw_doc.raw_bytes, raw_doc.file_name)
        return [ProcessedImage(
            image_index=img.image_index, image_bytes=img.image_bytes,
            width_px=img.width_px, height_px=img.height_px,
            page_number=img.page_number, source_file=raw_doc.file_name,
        ) for img in raw_images]

    def _extract_from_word(self, raw_doc: RawDocument) -> List[ProcessedImage]:
        images = []
        for i, img_data in enumerate(raw_doc.extra_metadata.get("images", [])):
            img_bytes = img_data.get("bytes", b"")
            if not img_bytes or len(img_bytes) < 500:
                continue
            w, h = self._get_dimensions(img_bytes)
            if w < MIN_WIDTH_PX or h < MIN_HEIGHT_PX:
                continue
            images.append(ProcessedImage(
                image_index=i, image_bytes=img_bytes,
                width_px=w, height_px=h,
                source_file=raw_doc.file_name,
            ))
        return images

    def _extract_standalone_image(self, raw_doc: RawDocument) -> List[ProcessedImage]:
        """
        Handles standalone image files (.png, .jpg) uploaded directly.
        Treats the entire file as a single image.
        """
        if not raw_doc.raw_bytes:
            return []
        w, h = self._get_dimensions(raw_doc.raw_bytes)
        if w < MIN_WIDTH_PX or h < MIN_HEIGHT_PX:
            return []
        return [ProcessedImage(
            image_index=0,
            image_bytes=raw_doc.raw_bytes,
            width_px=w, height_px=h,
            page_number=1,
            source_file=raw_doc.file_name,
        )]

    # ── Helpers ───────────────────────────────────────────────────

    def _preprocess_for_ocr(self, img):
        """
        Pre-processes image before OCR to improve accuracy.
        Tesseract works best on high-contrast black text on white background.
        """
        try:
            from PIL import ImageFilter, ImageEnhance, ImageOps
            # Convert to greyscale
            if img.mode != "L":
                img = img.convert("L")
            # Sharpen
            img = img.filter(ImageFilter.SHARPEN)
            # Increase contrast
            img = ImageEnhance.Contrast(img).enhance(2.0)
            # Auto-level (makes faint text darker)
            img = ImageOps.autocontrast(img)
        except Exception:
            pass
        return img

    def _clean_ocr_text(self, text: str) -> str:
        """
        Cleans raw OCR output.
        Removes single-character noise, excessive whitespace,
        and lines that are clearly OCR errors (no real words).
        """
        if not text:
            return ""
        lines = []
        for line in text.split("\n"):
            line = line.strip()
            # Skip lines that are just punctuation/numbers (OCR noise)
            if len(line) < 3:
                continue
            # Skip lines with no letters at all
            if not re.search(r"[a-zA-Z]", line):
                continue
            lines.append(line)
        cleaned = "\n".join(lines)
        # Normalise excessive whitespace
        cleaned = re.sub(r" {2,}", " ", cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()

    def _is_worth_captioning(self, img: ProcessedImage) -> bool:
        return img.width_px >= VLM_MIN_WIDTH_PX and img.height_px >= VLM_MIN_HEIGHT_PX

    def _infer_type_from_context(self, page_text: str, fig_caption: str, ocr_text: str) -> str:
        combined = (page_text + " " + fig_caption + " " + ocr_text).lower()
        if any(w in combined for w in ["chart", "graph", "bar", "line", "pie", "histogram"]):
            return "chart"
        if any(w in combined for w in ["diagram", "flow", "process", "workflow"]):
            return "diagram"
        if any(w in combined for w in ["circular", "notice", "directive", "policy"]):
            return "text_doc"
        if any(w in combined for w in ["table", "matrix", "schedule"]):
            return "table_screenshot"
        return "unknown"

    def _infer_type_from_caption(self, caption: str) -> str:
        c = caption.lower()
        if any(w in c for w in ["bar chart", "line chart", "pie chart", "graph"]):
            return "chart"
        if any(w in c for w in ["diagram", "flow", "process"]):
            return "diagram"
        if any(w in c for w in ["table", "rows", "columns"]):
            return "table_screenshot"
        return "unknown"

    def _get_dimensions(self, img_bytes: bytes) -> Tuple[int, int]:
        try:
            from PIL import Image
            img = Image.open(io.BytesIO(img_bytes))
            return img.width, img.height
        except Exception:
            return 0, 0