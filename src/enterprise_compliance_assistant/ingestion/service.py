"""End-to-end ingestion orchestrator shared by FastAPI and batch CLI scripts.

Execution flow (tuned for 2 GB VRAM MX350 + pooled ParadeDB):
1. Validate file & compute streaming SHA-256 (outside GPU lock and DB txn).
2. Pre-flight DB check using a short-lived pooled connection (returned
   immediately): skip unchanged files in milliseconds and reject `doc_id`
   collisions before touching the GPU.
3. Acquire a single `asyncio.Lock` protecting the GPU so concurrent requests
   cannot run Docling and Ollama on the MX350 at the same time:
   a. Defensive `embeddings.unload()` in case a prior query left Ollama resident.
   b. Stage 1 Docling parse via `asyncio.to_thread()` + CUDA cache cleanup.
   c. Stage 2 parent-child chunking via `asyncio.to_thread()` (keeps event loop free).
   d. Stage 3 Ollama embedding + `finally: embeddings.unload()` to leave VRAM clean.
4. Release the GPU lock, then open ONE `async with conn.transaction():` block
   to re-verify state, cascade-delete replacements, apply order-independent
   `supersedes` lineage (inclusive `valid_from - 1 day`), and batch-insert
   documents, parents, children, and vectors atomically.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal, Protocol

from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel

from enterprise_compliance_assistant.db.repositories import DocumentRepository
from enterprise_compliance_assistant.ingestion.embeddings import EmbeddingClient
from enterprise_compliance_assistant.ingestion.schemas import (
    ChunkingResult,
    DocumentMetadata, 
    ParsedDocument
)

logger = logging.getLogger(__name__)

# 1 MB read buffer keeps peak RAM low when hashing large regulatory files
_HASH_CHUNK_BYTES = 1024 * 1024

IngestStatus = Literal["ingested", "replaced", "skipped"]

class IngestionError(RuntimeError):
    """Base error raised by the ingestion orchestration pipeline."""


class InvalidDocumentError(IngestionError):
    """Raised on missing, empty, unreadable, or chunkless PDFs/metadata (HTTP 400)."""


class DocumentConflictError(IngestionError):
    """Raised when `doc_id` already belongs to a different `file_name` (HTTP 409)."""


class PDFParserProtocol(Protocol):
    """Minimal contract expected from Stage 1 `DoclingPDFParser`."""

    def parse(self, pdf_path: Path) -> ParsedDocument: ...


class ChunkerProtocol(Protocol):
    """Minimal contract expected from Stage 2 parent-child chunker."""

    def chunk(
        self,
        parsed_doc: ParsedDocument,
        metadata: DocumentMetadata,
    ) -> ChunkingResult: ...