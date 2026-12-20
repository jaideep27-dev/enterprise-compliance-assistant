from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

# Restrict block types to the four structural elements our chunker understands.
# Keeping this parser-agnostic lets us swap Docling for another parser without touching chunking.
BlockType = Literal["heading", "paragraph", "table", "list_item"]

StatusType = Literal["active", "superseded"]

IngestStatus = Literal["ingested", "replaced", "skipped"]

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


# Matches the CHECK constraint on documents.doc_type in your Alembic schema
DocType = Literal["contract", "amendment", "policy", "sop", "regulation"]

class DocumentMetadata(BaseModel):
    """Metadata attached to a document before chunking and DB insertion."""

    doc_id: str
    title: str
    file_name: str 
    doc_type: DocType
    vendor_name: str | None = None
    valid_from: date | None = None
    valid_till: date | None = None
    supersedes: str | None = None
    status: StatusType = "active" 


class ParentChunk(BaseModel):
    """Large size clean context window returned to LLM
    
    Maps directly to the `parents_chunks` Postgres table.
    """

    parent_id: str
    doc_id: str
    section_title: str 
    page_start: int
    page_end: int
    content: str    # Unprefixed, clean for LLM citation verification
    token_count: int

class ChildChunk(BaseModel):
    """Small size token search unit indexed using BM25 and vector search.
    
    Maps directly to the `child_chunks` Postgres table. """

    child_id: str
    parent_id: str
    doc_id: str
    chunk_index: int  # 0-based sequential order across the entire document
    section_title: str
    page_num: int  # Starting page of the child's first block
    content: str  # Prefixed with [Doc | Vendor | Type | Section | Pages]
    token_count: int

class ChunkingResult(BaseModel):
    """Complete Chunking output for a single Parsed Document"""
    parents: list[ParentChunk] = Field(default_factory=list)
    children: list[ChildChunk] = Field(default_factory=list)

class IngestResult(BaseModel):
    """Structured summary returned to both FastAPI's POST /ingest and batch CLI."""

    doc_id: str
    file_name: str
    file_hash: str
    status: IngestStatus
    parent_chunks_count: int = 0
    child_chunks_count: int = 0
    superseded_doc_id: str | None = None
    elapsed_ms: int
