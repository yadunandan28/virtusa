"""
utils/metadata.py
=================
PURPOSE:
    Builds the standardised metadata dict that gets attached to every
    chunk stored in the vector database.

WHY A DEDICATED METADATA BUILDER:
    The vector database stores both the embedding vector AND a metadata
    dict alongside it. This metadata is what enables filtering at query
    time (RBAC, domain routing, version control).
    
    If different parts of the codebase build this dict independently,
    field names can drift (allowed_role vs allowed_roles vs roles).
    A single builder function guarantees consistency.

WHAT METADATA IS STORED IN THE VECTOR DB:
    Every embedding in ChromaDB/Milvus/Weaviate carries:
    {
        "chunk_id":         "uuid-of-text-chunk-in-postgres",
        "document_id":      "uuid-of-parent-document",
        "source_system":    "sharepoint",
        "document_type":    "policy",
        "department":       "Compliance",
        "sensitivity_level":"Restricted",
        "allowed_roles":    ["Compliance", "Risk", "Management"],
        "version":          "2.1",
        "is_active":        true,
        "content_type":     "text",   # text | table_summary | image_caption
        "page_number":      7,
        "section_heading":  "3.2 Wire Transfer Limits",
        "ingested_at":      "2024-03-14T09:30:00Z"
    }
    
    At query time, the RAG engine passes:
    filter = {
        "$and": [
            {"allowed_roles": {"$contains": "L1_Operations"}},
            {"sensitivity_level": {"$in": ["Public", "Internal"]}},
            {"is_active": {"$eq": True}}
        ]
    }
    
    Only chunks where ALL conditions match are returned.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


def build_chunk_metadata(
    chunk_id: str,
    document_id: str,
    source_system: str,
    document_type: str,
    sensitivity_level: str,
    allowed_roles: List[str],
    version: str,
    department: Optional[str] = None,
    page_number: Optional[int] = None,
    section_heading: Optional[str] = None,
    content_type: str = "text",          # text | table_summary | image_caption | email_body
    is_active: bool = True,
    ingested_at: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Builds the standardised metadata dict for a vector DB entry.
    
    This dict is stored ALONGSIDE the embedding in ChromaDB/Milvus.
    It enables filtering and is returned with every query result.
    
    Args:
        chunk_id:        UUID of the corresponding TextChunk/TableRecord/ImageAsset in PostgreSQL
        document_id:     UUID of the parent Document
        source_system:   Where it came from (sharepoint | confluence | jira | email | pdf)
        document_type:   What kind of document (policy | sop | regulatory | email | ticket)
        sensitivity_level: Data classification (Public | Internal | Restricted | Confidential)
        allowed_roles:   List of role names that may retrieve this chunk
        version:         Document version string
        department:      Owning department (optional)
        page_number:     Source page number (for citations)
        section_heading: Section title (for citations)
        content_type:    What kind of content this embedding represents
        is_active:       False if superseded by a newer version
        ingested_at:     ISO 8601 timestamp (defaults to now)
        extra:           Any additional fields (do not override required fields)
    
    Returns:
        Dict ready to pass as metadata to vector DB add/upsert calls.
    
    Usage:
        metadata = build_chunk_metadata(
            chunk_id=str(chunk.id),
            document_id=str(document.id),
            source_system="sharepoint",
            document_type="policy",
            sensitivity_level="Restricted",
            allowed_roles=["Compliance", "Risk"],
            version="2.1",
            department="Compliance",
            page_number=7,
            section_heading="3.2 Wire Transfer Limits",
        )
        vector_db.add(embeddings=[vector], metadatas=[metadata], ids=[chunk_id])
    """
    if ingested_at is None:
        ingested_at = datetime.now(timezone.utc).isoformat()

    metadata: Dict[str, Any] = {
        # ── Identity ─────────────────────────────
        "chunk_id":         chunk_id,
        "document_id":      document_id,

        # ── Source ───────────────────────────────
        "source_system":    source_system,
        "document_type":    document_type,
        "version":          version,
        "department":       department or "",

        # ── Content ──────────────────────────────
        "content_type":     content_type,    # Helps route to correct PostgreSQL table for full data
        "page_number":      page_number or 0,
        "section_heading":  section_heading or "",

        # ── Access Control (CRITICAL — used for filtering) ──
        "sensitivity_level": sensitivity_level,
        "allowed_roles":    allowed_roles,   # List; ChromaDB supports $contains on arrays
        "is_active":        is_active,

        # ── Timestamps ───────────────────────────
        "ingested_at":      ingested_at,
    }

    # Merge any extra fields (but protected fields cannot be overridden)
    if extra:
        protected = {"chunk_id", "document_id", "allowed_roles",
                     "sensitivity_level", "is_active"}
        for key, value in extra.items():
            if key not in protected:
                metadata[key] = value

    return metadata


def build_deactivation_metadata(existing_metadata: Dict[str, Any]) -> Dict[str, Any]:
    """
    Creates an updated metadata dict that marks a chunk as inactive.
    
    Used during version control: when a document is re-ingested,
    the old chunks are marked is_active=False in the vector DB.
    
    Usage:
        old_metadata = vector_db.get(chunk_id)["metadatas"][0]
        new_metadata = build_deactivation_metadata(old_metadata)
        vector_db.update(ids=[chunk_id], metadatas=[new_metadata])
    """
    updated = dict(existing_metadata)
    updated["is_active"] = False
    updated["deactivated_at"] = datetime.now(timezone.utc).isoformat()
    return updated


def build_citation(
    chunk_id: str,
    document_title: str,
    source_system: str,
    source_url: Optional[str],
    version: str,
    page_number: Optional[int],
    section_heading: Optional[str],
    effective_date: Optional[str],
    department: Optional[str],
) -> Dict[str, Any]:
    """
    Builds a structured citation dict included in every LLM response.
    
    This is the citation the user sees in the chat interface:
    "Source: Wire Transfer Policy v2.1, Section 3.2, Page 7
     Compliance Department | Effective: 2024-01-01
     SharePoint | <link>"
    
    Usage (in Phase 4 CitationFormatterNode):
        citations = [
            build_citation(
                chunk_id=chunk.id,
                document_title=chunk.document.title,
                source_system=chunk.document.source_system,
                source_url=chunk.document.source_url,
                version=chunk.document.version,
                page_number=chunk.page_number,
                section_heading=chunk.section_heading,
                effective_date=chunk.document.effective_date,
                department=chunk.department,
            )
            for chunk in retrieved_chunks
        ]
    """
    return {
        "chunk_id":         chunk_id,
        "title":            document_title,
        "source_system":    source_system,
        "url":              source_url or "",
        "version":          version,
        "page":             page_number,
        "section":          section_heading or "",
        "effective_date":   effective_date or "",
        "department":       department or "",
    }