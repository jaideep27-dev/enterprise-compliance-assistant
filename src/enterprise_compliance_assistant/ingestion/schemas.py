from typing import Literal

from pydantic import BaseModel, Field

# Restrict block types to the four structural elements our chunker understands.
# Keeping this parser-agnostic lets us swap Docling for another parser without touching chunking.
BlockType = Literal["heading", "paragraph", "table", "list_item"]


class DocumentBlock(BaseModel):
    """A single structural element extracted from a PDF in reading order."""

    # 0-based reading-order position (0, 1, 2, ...); used to preserve adjacency during chunking
    block_index: int
    block_type: BlockType
    
    text: str
    # Active heading breadcrumb (e.g., "4. Security > 4.2 Breach Notification") for contextual prefixing
    section_path: str
    page_num: int = Field(ge=1)


class ParsedDocument(BaseModel):
    """Complete structured representation of a parsed PDF ready for chunking."""

    source_path: str
    # SHA-256 of raw PDF bytes; enables idempotent /ingest checks to prevent duplicate indexing
    sha256: str
    page_count: int = Field(ge=1)
    blocks: list[DocumentBlock]