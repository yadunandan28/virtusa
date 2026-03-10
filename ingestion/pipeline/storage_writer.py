"""
ingestion/pipeline/storage_writer.py
======================================
PURPOSE:
    Writes all processed content to its correct storage destination:
    - TextChunk records + embeddings → PostgreSQL + ChromaDB
    - TableRecord rows              → PostgreSQL + summary embedding in ChromaDB
    - ImageAsset metadata           → PostgreSQL + caption embedding in ChromaDB
    - EmailMessage                  → PostgreSQL + body chunk embeddings in ChromaDB
    - Image files                   → Object store (local disk / S3)

THIS IS THE ONLY FILE THAT WRITES TO DATABASES.
    Every other module just produces Python objects. This module is
    the single place where objects become database rows and embeddings.
    If there's a DB bug, it's always here.

EMBEDDING STRATEGY:
    Text chunks:    embed content directly
    Table records:  embed the table summary (not the rows)
    Image assets:   embed the VLM-generated caption (not the image)
    Email bodies:   embed each body chunk
"""

import os
import uuid
from pathlib import Path
from typing import List, Optional

from config.logging_config import get_logger
from config.settings import settings
from database.connection import get_db
from models import Document, TextChunk, TableRecord, ImageAsset, EmailMessage
from utils.metadata import build_chunk_metadata

logger = get_logger(__name__)


class StorageWriter:
    """
    Writes all processed ingestion results to storage.

    Usage:
        writer = StorageWriter()
        result = writer.write(ingestion_result)
        print(f"Saved {result.chunks_written} chunks")
    """

    def __init__(self):
        self._embedder    = None   # Lazy-loaded
        self._vector_db   = None   # Lazy-loaded

    # ── Public entry point ────────────────────────────────────────

    def write_document(
        self,
        document:    Document,
        chunks:      list,
        tables:      list,
        images:      list,
        email:       Optional[object] = None,
    ) -> "WriteResult":
        """
        Writes a fully processed document and all its content to storage.

        Args:
            document: Document model instance (not yet in DB)
            chunks:   List of TextChunkData from semantic_chunker
            tables:   List of ProcessedTable from table_processor
            images:   List of ProcessedImage from image_processor
            email:    ProcessedEmail (only for email documents)

        Returns:
            WriteResult with counts of what was written
        """
        # ── RBAC guard: refuse to write a document with invalid access control ──
        # A document stored with empty allowed_roles would be invisible to all users.
        # A document stored without a sensitivity_level could bypass clearance checks.
        # Both are security failures caught here before anything is written.
        self._validate_document_access_control(document)

        result = WriteResult()

        with get_db() as db:
            # 1. Save parent Document record
            db.add(document)
            db.flush()   # Get the document.id without full commit
            doc_id = document.id
            result.document_id = doc_id

            # 2. Save text chunks + embeddings
            chunk_ids = self._write_chunks(db, doc_id, document, chunks)
            result.chunks_written = len(chunk_ids)

            # 3. Save table records + summary embeddings
            table_ids = self._write_tables(db, doc_id, document, tables)
            result.tables_written = len(table_ids)

            # 4. Save image assets + caption embeddings
            image_ids = self._write_images(db, doc_id, document, images)
            result.images_written = len(image_ids)

            # 5. Save email record (if applicable)
            if email:
                self._write_email(db, email, chunk_ids)
                result.email_written = True

        logger.info(
            "storage_writer_complete",
            doc_id=str(doc_id),
            title=document.title[:60],
            chunks=result.chunks_written,
            tables=result.tables_written,
            images=result.images_written,
        )

        return result

    # ── Private writers ───────────────────────────────────────────

    def _write_chunks(self, db, doc_id, document, chunks) -> List[str]:
        """Saves TextChunk records and their embeddings to ChromaDB."""
        from ingestion.chunkers.semantic_chunker import TextChunkData

        if not chunks:
            return []

        # Embed all chunks in one batch (more efficient than one-by-one)
        texts       = [c.content for c in chunks]
        embeddings  = self._embed_texts(texts)
        chunk_ids   = []

        for i, (chunk_data, embedding) in enumerate(zip(chunks, embeddings)):
            chunk_id = str(uuid.uuid4())

            # Build metadata for vector DB
            metadata = build_chunk_metadata(
                chunk_id=chunk_id,
                document_id=str(doc_id),
                source_system=document.source_system,
                document_type=document.document_type,
                sensitivity_level=document.sensitivity_level,
                allowed_roles=document.allowed_roles,
                version=document.version,
                department=document.department,
                page_number=chunk_data.page_number,
                section_heading=chunk_data.section_heading,
                content_type="text",
            )

            # Save embedding to ChromaDB
            embedding_id = None
            if embedding:
                embedding_id = self._save_to_vector_db(
                    embedding_id=chunk_id,
                    embedding=embedding,
                    text=chunk_data.content,
                    metadata=metadata,
                )

            # Save TextChunk to PostgreSQL
            text_chunk = TextChunk(
                id=uuid.UUID(chunk_id),
                document_id=doc_id,
                content=chunk_data.content,
                chunk_index=chunk_data.chunk_index,
                token_count=chunk_data.token_count,
                page_number=chunk_data.page_number,
                section_heading=chunk_data.section_heading,
                sensitivity_level=document.sensitivity_level,
                allowed_roles=document.allowed_roles,
                department=document.department,
                is_active=True,
                embedding_id=embedding_id or chunk_id,
                embedding_model=settings.active_embedding_model,
            )
            db.add(text_chunk)
            chunk_ids.append(chunk_id)

        return chunk_ids

    def _write_tables(self, db, doc_id, document, tables) -> List[str]:
        """Saves TableRecord rows to PostgreSQL and summary embeddings to ChromaDB."""
        if not tables:
            return []

        table_ids = []

        for table_data in tables:
            summary   = table_data.summary or ""
            embedding = self._embed_texts([summary])[0] if summary else None

            metadata = build_chunk_metadata(
                chunk_id=str(uuid.uuid4()),
                document_id=str(doc_id),
                source_system=document.source_system,
                document_type=document.document_type,
                sensitivity_level=document.sensitivity_level,
                allowed_roles=document.allowed_roles,
                version=document.version,
                department=document.department,
                page_number=table_data.page_number,
                section_heading=table_data.table_title,
                content_type="table_summary",
            )

            summary_embedding_id = None
            if embedding:
                eid = str(uuid.uuid4())
                summary_embedding_id = self._save_to_vector_db(
                    embedding_id=eid,
                    embedding=embedding,
                    text=summary,
                    metadata=metadata,
                )

            table_record = TableRecord(
                document_id=doc_id,
                table_index=table_data.table_index,
                page_number=table_data.page_number,
                table_title=table_data.table_title,
                column_headers=table_data.column_headers,
                rows_data=table_data.rows_data,
                row_count=table_data.row_count,
                column_count=table_data.column_count,
                summary=summary,
                summary_embedding_id=summary_embedding_id,
                sensitivity_level=document.sensitivity_level,
                allowed_roles=document.allowed_roles,
                is_active=True,
            )
            db.add(table_record)
            table_ids.append(str(table_record.id) if hasattr(table_record, 'id') else "")

        return table_ids

    def _write_images(self, db, doc_id, document, images) -> List[str]:
        """
        Saves images to object store, PostgreSQL, and ChromaDB.

        THREE THINGS ARE STORED PER IMAGE:

        1. Image file → disk (object store)
               The actual PNG bytes, for future display in the chat UI.

        2. Caption embedding → ChromaDB (content_type="image_caption")
               Enables semantic search: "show me the wire transfer chart"
               The caption is what the LLM uses to answer visual questions.

        3. OCR text chunk → ChromaDB (content_type="image_ocr_text")  ← NEW
               Only written if the image contains extractable text.
               Stored as a full TEXT CHUNK so it is searchable exactly
               like any other text in the document.
               This is what makes scanned notices/screenshots/forms
               fully searchable — without this, all text in images is LOST.

        WHY SEPARATE CHUNKS FOR OCR TEXT:
            The OCR text from an image could be an entire RBI circular,
            a scanned policy table, or a photographed approval form.
            It must be stored as a text chunk — not buried inside a caption —
            so the retriever can find exact phrases from it.

            Example: A scanned image contains:
                "CIRCULAR NO. RBI/2024/115 — All banks must implement
                 two-factor authentication for wires above USD 50,000
                 effective 1 April 2024."

            Without OCR text storage:
                Query "what is the threshold for two-factor auth?" → NO RESULT

            With OCR text storage (this implementation):
                Query "what is the threshold for two-factor auth?" → FOUND ✅
                Query "RBI circular 115" → FOUND ✅
                Query "effective date authentication rule" → FOUND ✅
        """
        if not images:
            return []

        image_ids  = []
        asset_root = Path(settings.object_store_path) / f"doc_{doc_id}"
        asset_root.mkdir(parents=True, exist_ok=True)

        for img_data in images:
            # ── Step 1: Save image file to disk ───────────────────
            file_name = f"img_{img_data.image_index}_{img_data.image_hash}.png"
            file_path = asset_root / file_name

            try:
                file_path.write_bytes(img_data.image_bytes)
            except Exception as e:
                logger.warning("image_file_save_failed", error=str(e))
                continue

            # ── Step 2: Embed and store caption ───────────────────
            caption           = img_data.caption or ""
            caption_embedding = self._embed_texts([caption])[0] if caption else None

            base_metadata = build_chunk_metadata(
                chunk_id=str(uuid.uuid4()),
                document_id=str(doc_id),
                source_system=document.source_system,
                document_type=document.document_type,
                sensitivity_level=document.sensitivity_level,
                allowed_roles=document.allowed_roles,
                version=document.version,
                department=document.department,
                page_number=img_data.page_number,
                content_type="image_caption",
            )

            caption_embedding_id = None
            if caption_embedding:
                eid = str(uuid.uuid4())
                caption_embedding_id = self._save_to_vector_db(
                    embedding_id=eid,
                    embedding=caption_embedding,
                    text=caption,
                    metadata=base_metadata,
                )

            # ── Step 3: Store OCR text as a searchable text chunk ─
            # This is the critical step for text-bearing images.
            # OCR text is stored as content_type="image_ocr_text" so
            # the RAG engine can retrieve it just like any text chunk,
            # AND know that it came from inside an image (for citation).
            ocr_chunk_id = None
            if img_data.has_searchable_text:
                ocr_text = img_data.ocr_text.strip()

                ocr_embedding = self._embed_texts([ocr_text])[0]

                ocr_metadata = build_chunk_metadata(
                    chunk_id=str(uuid.uuid4()),
                    document_id=str(doc_id),
                    source_system=document.source_system,
                    document_type=document.document_type,
                    sensitivity_level=document.sensitivity_level,
                    allowed_roles=document.allowed_roles,
                    version=document.version,
                    department=document.department,
                    page_number=img_data.page_number,
                    content_type="image_ocr_text",   # distinct from regular text
                    extra={
                        "image_index": img_data.image_index,
                        "image_class": getattr(img_data, "image_class", "unknown"),
                        "ocr_engine":  getattr(img_data, "ocr_engine",  "tesseract"),
                        "image_file":  str(file_path),
                    },
                )

                if ocr_embedding:
                    ocr_chunk_id = str(uuid.uuid4())
                    self._save_to_vector_db(
                        embedding_id=ocr_chunk_id,
                        embedding=ocr_embedding,
                        text=ocr_text,
                        metadata=ocr_metadata,
                    )

                    # Also write a TextChunk record to PostgreSQL so the
                    # full OCR text is stored and auditable
                    from models.text_chunk import TextChunk
                    ocr_pg_chunk = TextChunk(
                        document_id=doc_id,
                        content=ocr_text,
                        chunk_index=-(img_data.image_index + 1),  # negative = image-derived
                        token_count=len(ocr_text.split()),
                        page_number=img_data.page_number,
                        section_heading=f"[Image {img_data.image_index} OCR text]",
                        sensitivity_level=document.sensitivity_level,
                        allowed_roles=document.allowed_roles,
                        department=document.department,
                        is_active=True,
                        embedding_id=ocr_chunk_id,
                        embedding_model=settings.active_embedding_model,
                    )
                    db.add(ocr_pg_chunk)

                    logger.info(
                        "image_ocr_text_indexed",
                        image_index=img_data.image_index,
                        page=img_data.page_number,
                        ocr_chars=len(ocr_text),
                        image_class=getattr(img_data, "image_class", "unknown"),
                    )

            # ── Step 4: Write ImageAsset record to PostgreSQL ─────
            image_asset = ImageAsset(
                document_id=doc_id,
                image_index=img_data.image_index,
                page_number=img_data.page_number,
                file_path=str(file_path),
                file_size_bytes=img_data.size_bytes,
                width_px=img_data.width_px,
                height_px=img_data.height_px,
                image_type=img_data.image_type,
                chart_type=img_data.chart_type,
                caption=caption,
                extracted_data=img_data.extracted_data,
                caption_model=img_data.caption_model,
                caption_embedding_id=caption_embedding_id,
                sensitivity_level=document.sensitivity_level,
                allowed_roles=document.allowed_roles,
                is_active=True,
            )
            db.add(image_asset)
            image_ids.append(str(img_data.image_index))

        return image_ids

    def _write_email(self, db, processed_email, chunk_ids: List[str]):
        """Saves EmailMessage record to PostgreSQL."""
        email_record = EmailMessage(
            message_id=       processed_email.message_id,
            thread_id=        processed_email.thread_id,
            sender_email=     processed_email.sender_email,
            sender_name=      processed_email.sender_name,
            recipient_emails= processed_email.recipient_emails,
            cc_emails=        processed_email.cc_emails,
            subject=          processed_email.subject,
            body_plain=       processed_email.body_plain,
            body_html=        processed_email.body_html,
            sent_at=          processed_email.sent_at,
            email_type=       processed_email.email_type,
            is_broadcast=     processed_email.is_broadcast,
            source_system=    processed_email.source_system,
            sensitivity_level=processed_email.sensitivity_level,
            allowed_roles=    processed_email.allowed_roles,
            target_roles=     processed_email.target_roles,
            attachment_names= processed_email.attachment_names,
            chunk_ids=        chunk_ids,
            is_active=True,
        )
        db.add(email_record)

    # ── Embedding helpers ─────────────────────────────────────────

    def _get_embedder(self):
        """Lazy-loads the embedding model."""
        if self._embedder is None:
            if settings.embedding_provider == "openai":
                from openai import OpenAI
                self._embedder = OpenAI(api_key=settings.openai_api_key)
            # Local embedder loaded in _embed_texts for sentence-transformers
        return self._embedder

    def _validate_document_access_control(self, document) -> None:
        """
        Guards the write path. Raises ValueError if the document's access
        control metadata is invalid — stopping ingestion before any data
        is written.

        WHAT IS CHECKED:
            1. allowed_roles must not be empty
               Empty list = document invisible to everyone = ingestion bug
               Fix: metadata_extractor must always assign at least ["Admin"]

            2. sensitivity_level must be a known value
               Unknown level = clearance checks behave unpredictably

            3. Admin must always be in allowed_roles
               Admin must be able to access everything for audit/support

        WHY HERE AND NOT EARLIER:
            Earlier validation (validators.py) checks query inputs.
            This checks the document metadata at the last possible moment
            before it is permanently written to storage.
            Belt-and-braces: even if metadata_extractor has a bug,
            we catch it here and fail loudly rather than silently storing
            inaccessible or over-accessible data.
        """
        from rbac.sensitivity import ALL_SENSITIVITY_LEVELS

        errors = []

        # Check 1: allowed_roles must not be empty
        if not document.allowed_roles:
            errors.append(
                f"Document '{document.title or document.source_doc_id}' has empty "
                f"allowed_roles. At minimum, ['Admin'] must be present. "
                f"Check metadata_extractor.py for this file type."
            )

        # Check 2: sensitivity_level must be a known value
        if document.sensitivity_level not in ALL_SENSITIVITY_LEVELS:
            errors.append(
                f"Document has unknown sensitivity_level='{document.sensitivity_level}'. "
                f"Must be one of: {ALL_SENSITIVITY_LEVELS}"
            )

        # Check 3: Admin must always be present
        if document.allowed_roles and "Admin" not in document.allowed_roles:
            # Don't block — auto-correct and warn. Admin must always have access.
            logger.warning(
                "rbac_admin_missing_from_roles",
                document=document.title or document.source_doc_id,
                allowed_roles=document.allowed_roles,
                action="auto_adding_Admin",
            )
            document.allowed_roles = list(document.allowed_roles) + ["Admin"]

        if errors:
            error_msg = "\n".join(errors)
            logger.error(
                "rbac_document_access_control_invalid",
                errors=errors,
                document=getattr(document, "title", "unknown"),
            )
            raise ValueError(
                f"Document failed RBAC validation — ingestion blocked:\n{error_msg}"
            )

    def _embed_texts(self, texts: List[str]) -> List[Optional[List[float]]]:
        """
        Embeds a list of texts and returns their vectors.
        Returns None for each text if embedding fails.
        """
        if not texts:
            return []

        try:
            if settings.embedding_provider == "openai":
                client   = self._get_embedder()
                response = client.embeddings.create(
                    input=texts,
                    model=settings.embedding_model_openai,
                )
                return [item.embedding for item in response.data]
            else:
                # Local sentence-transformers model
                from sentence_transformers import SentenceTransformer
                if not hasattr(self, "_local_model"):
                    self._local_model = SentenceTransformer(settings.embedding_model_local)
                embeddings = self._local_model.encode(texts, show_progress_bar=False)
                return [emb.tolist() for emb in embeddings]

        except Exception as e:
            logger.error("embedding_failed", error=str(e))
            return [None] * len(texts)

    def _get_vector_db(self):
        """Lazy-loads the vector DB client."""
        if self._vector_db is None:
            if settings.vector_db_type == "chroma":
                import chromadb
                client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
                self._vector_db = client.get_or_create_collection(
                    name="banking_knowledge",
                    metadata={"hnsw:space": "cosine"},
                )
        return self._vector_db

    def _save_to_vector_db(
        self,
        embedding_id: str,
        embedding: List[float],
        text: str,
        metadata: dict,
    ) -> Optional[str]:
        """Saves a single embedding to the vector database."""
        try:
            vdb = self._get_vector_db()

            # ChromaDB metadata values must be str/int/float/bool
            safe_metadata = {
                k: (v if isinstance(v, (str, int, float, bool)) else str(v))
                for k, v in metadata.items()
                if v is not None
            }

            vdb.add(
                ids=[embedding_id],
                embeddings=[embedding],
                documents=[text[:2000]],  # ChromaDB stores a text preview
                metadatas=[safe_metadata],
            )
            return embedding_id

        except Exception as e:
            logger.error("vector_db_save_failed", embedding_id=embedding_id, error=str(e))
            return None


class WriteResult:
    """Summary of what was written during a storage_writer.write_document() call."""
    def __init__(self):
        self.document_id    = None
        self.chunks_written = 0
        self.tables_written = 0
        self.images_written = 0
        self.email_written  = False