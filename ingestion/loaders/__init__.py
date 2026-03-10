"""ingestion/loaders/__init__.py — exports all loaders."""
from ingestion.loaders.base_loader import BaseLoader, RawDocument
from ingestion.loaders.pdf_loader    import PDFLoader
from ingestion.loaders.image_loader  import ImageLoader
from ingestion.loaders.word_loader  import WordLoader
from ingestion.loaders.excel_loader import ExcelLoader
from ingestion.loaders.html_loader  import HTMLLoader
from ingestion.loaders.email_loader import EmailLoader

__all__ = [
    "BaseLoader", "RawDocument",
    "PDFLoader", "WordLoader", "ExcelLoader",
    "HTMLLoader", "EmailLoader",
]

# File type → Loader class mapping (used by ingestion_pipeline.py)
LOADER_MAP = {
    "pdf":  PDFLoader,
    "docx": WordLoader,
    "doc":  WordLoader,
    "xlsx": ExcelLoader,
    "html": HTMLLoader,
    "htm":  HTMLLoader,
    "eml":  EmailLoader,
    "msg":  EmailLoader,
    # Standalone image files — OCR extracts text, caption for visual search
    "png":  ImageLoader,
    "jpg":  ImageLoader,
    "jpeg": ImageLoader,
    "tiff": ImageLoader,
    "tif":  ImageLoader,
    "bmp":  ImageLoader,
}