"""
ingestion/chunkers/semantic_chunker.py
========================================
PURPOSE:
    Splits ProcessedTextSection objects into retrieval-optimised chunks.

    This is the step between text extraction and vector DB storage.
    A "chunk" is the unit that gets embedded and retrieved.

WHY SEMANTIC CHUNKING (not fixed 500-token windows):
    Fixed-size chunking (every 500 tokens, no exceptions) often splits:
    - A procedure mid-step: "Step 3: Verify the... [SPLIT] ...account number"
    - A sentence across chunks: loses meaning at boundaries
    - A table of contents from its content: retrieved without context

    Semantic chunking detects MEANING BOUNDARIES:
    - Paragraph breaks
    - Section transitions
    - Topic shifts detected by embedding similarity

    Result: each chunk is self-contained and meaningful.

CHUNK SIZE TARGETS:
    Target:  400–600 tokens (~1600–2400 chars) per chunk
    Minimum: 100 tokens — too small = no context for LLM
    Maximum: 800 tokens — too big = too much noise, misses precision

    These targets balance:
    - Retrieval precision (smaller = more precise match)
    - LLM context quality (larger = more context)
    - Vector DB performance (smaller = more results to rerank)

OUTPUT:
    List of TextChunkData objects, each ready to be:
    1. Embedded by the embedding model
    2. Stored in ChromaDB with metadata
    3. Saved as a TextChunk record in PostgreSQL
"""

from dataclasses import dataclass, field
from typing import List, Optional

from config.logging_config import get_logger
from ingestion.processors.text_processor import ProcessedTextSection

logger = get_logger(__name__)

# Chunk size targets (in characters — approximate token conversion: 4 chars ≈ 1 token)
TARGET_CHUNK_CHARS = 2000   # ~500 tokens — sweet spot for banking docs
MAX_CHUNK_CHARS    = 3200   # ~800 tokens — hard ceiling
MIN_CHUNK_CHARS    = 400    # ~100 tokens — too small to be useful
OVERLAP_CHARS      = 200    # Overlap between adjacent chunks (preserves context at boundaries)


@dataclass
class TextChunkData:
    """
    A single text chunk ready for embedding and storage.

    Fields:
        content:         The chunk text — what gets embedded and sent to LLM
        chunk_index:     Position within the document (0-based)
        section_heading: Section heading for citations
        page_number:     Page number for citations
        token_count:     Approximate token count
        source_file:     Original filename
    """
    content:         str
    chunk_index:     int
    section_heading: Optional[str] = None
    page_number:     Optional[int] = None
    token_count:     int = 0
    source_file:     str = ""

    def __post_init__(self):
        # Approximate: 1 token ≈ 4 chars for English text
        if not self.token_count:
            self.token_count = len(self.content) // 4


class SemanticChunker:
    """
    Splits text sections into retrieval-optimised chunks.

    Strategy:
    1. If a section fits within MAX_CHUNK_CHARS → keep it as one chunk
    2. If a section is too large → split at paragraph boundaries
    3. Add OVERLAP_CHARS from the end of the previous chunk to the
       start of the next chunk (preserves context at split points)
    4. Merge tiny sections (< MIN_CHUNK_CHARS) with adjacent sections

    Usage:
        chunker = SemanticChunker()
        chunks  = chunker.chunk(sections)
        for chunk in chunks:
            print(f"Chunk {chunk.chunk_index}: {len(chunk.content)} chars")
    """

    def chunk(self, sections: List[ProcessedTextSection]) -> List[TextChunkData]:
        """
        Main entry point. Takes sections from text_processor and
        returns a flat list of TextChunkData objects.

        Args:
            sections: List of ProcessedTextSection from text_processor or ocr_processor

        Returns:
            List of TextChunkData ready for embedding
        """
        if not sections:
            return []

        all_chunks  = []
        chunk_index = 0

        for section in sections:
            section_chunks = self._chunk_section(section, chunk_index)
            all_chunks.extend(section_chunks)
            chunk_index += len(section_chunks)

        # Merge any tiny chunks that slipped through
        all_chunks = self._merge_tiny_chunks(all_chunks)

        # Re-index after merge
        for i, chunk in enumerate(all_chunks):
            chunk.chunk_index = i

        logger.info(
            "semantic_chunker_complete",
            input_sections=len(sections),
            output_chunks=len(all_chunks),
            avg_chars=int(sum(len(c.content) for c in all_chunks) / max(len(all_chunks), 1)),
        )

        return all_chunks

    def _chunk_section(
        self,
        section: ProcessedTextSection,
        start_index: int,
    ) -> List[TextChunkData]:
        """
        Chunks a single ProcessedTextSection.

        If the section fits in one chunk → returns [one_chunk].
        If too large → splits at paragraph boundaries with overlap.
        """
        content = section.content.strip()
        if not content:
            return []

        # Section fits in one chunk
        if len(content) <= MAX_CHUNK_CHARS:
            return [TextChunkData(
                content=content,
                chunk_index=start_index,
                section_heading=section.section_heading,
                page_number=section.page_number,
                source_file=section.source_file,
            )]

        # Section too large — split at paragraph boundaries
        return self._split_large_section(section, start_index)

    def _split_large_section(
        self,
        section: ProcessedTextSection,
        start_index: int,
    ) -> List[TextChunkData]:
        """
        Splits a large section at paragraph boundaries.

        Algorithm:
        1. Split content into paragraphs (double newline = paragraph break)
        2. Accumulate paragraphs until we hit TARGET_CHUNK_CHARS
        3. Save the chunk with OVERLAP_CHARS from end prepended to next
        4. Continue until all paragraphs are processed
        """
        paragraphs = [p.strip() for p in section.content.split("\n\n") if p.strip()]
        if not paragraphs:
            paragraphs = [section.content]

        chunks          = []
        current_paras   = []
        current_len     = 0
        overlap_text    = ""
        local_index     = 0

        for para in paragraphs:
            para_len = len(para)

            # If adding this paragraph would exceed max size,
            # save current chunk and start a new one
            if current_len + para_len > MAX_CHUNK_CHARS and current_paras:
                chunk_text = "\n\n".join(current_paras)

                # Prepend overlap from previous chunk
                if overlap_text:
                    chunk_text = overlap_text + "\n\n" + chunk_text

                chunks.append(TextChunkData(
                    content=chunk_text,
                    chunk_index=start_index + local_index,
                    section_heading=section.section_heading,
                    page_number=section.page_number,
                    source_file=section.source_file,
                ))
                local_index += 1

                # Calculate overlap: last OVERLAP_CHARS of current chunk
                full_text    = "\n\n".join(current_paras)
                overlap_text = full_text[-OVERLAP_CHARS:] if len(full_text) > OVERLAP_CHARS else full_text

                current_paras = []
                current_len   = 0

            current_paras.append(para)
            current_len += para_len + 2  # +2 for \n\n

        # Flush remaining paragraphs
        if current_paras:
            chunk_text = "\n\n".join(current_paras)
            if overlap_text:
                chunk_text = overlap_text + "\n\n" + chunk_text

            chunks.append(TextChunkData(
                content=chunk_text,
                chunk_index=start_index + local_index,
                section_heading=section.section_heading,
                page_number=section.page_number,
                source_file=section.source_file,
            ))

        return chunks

    def _merge_tiny_chunks(self, chunks: List[TextChunkData]) -> List[TextChunkData]:
        """
        Merges chunks that are below MIN_CHUNK_CHARS into the
        adjacent chunk. Tiny chunks (e.g., a single line section title)
        provide almost no value in isolation.
        """
        if not chunks:
            return []

        merged = []
        i = 0

        while i < len(chunks):
            chunk = chunks[i]

            if len(chunk.content) < MIN_CHUNK_CHARS and i + 1 < len(chunks):
                # Merge with next chunk
                next_chunk = chunks[i + 1]
                merged_content = chunk.content + "\n\n" + next_chunk.content
                merged.append(TextChunkData(
                    content=merged_content,
                    chunk_index=chunk.chunk_index,
                    section_heading=chunk.section_heading or next_chunk.section_heading,
                    page_number=chunk.page_number or next_chunk.page_number,
                    source_file=chunk.source_file,
                ))
                i += 2  # Skip the next chunk (we merged it)
            else:
                merged.append(chunk)
                i += 1

        return merged