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

from enterprise_compliance_assistant.api.dependencies import (
    ChunkerDep,
    DocumentRepositoryDep,
    EmbeddingClientDep,
    PDFParserDep,
)
from enterprise_compliance_assistant.db.repositories import DocumentRepository
from enterprise_compliance_assistant.ingestion.embeddings import EmbeddingClient
from enterprise_compliance_assistant.ingestion.schemas import (
    ChunkingResult,
    DocumentMetadata,
    IngestResult,
    IngestStatus,
    ParsedDocument,
)

logger = logging.getLogger(__name__)

# 1 MB read buffer keeps peak RAM low when hashing large regulatory files
_HASH_CHUNK_BYTES = 1024 * 1024


class IngestionError(RuntimeError):
    """Base error raised by the ingestion orchestration pipeline."""


class InvalidDocumentError(IngestionError):
    """Raised on missing, empty, unreadable, or chunkless PDFs/metadata (HTTP 400)."""


class DocumentConflictError(IngestionError):
    """Raised when `doc_id` already belongs to a different `file_name` (HTTP 409)."""


def compute_file_sha256(path: Path, chunk_size: int = _HASH_CHUNK_BYTES) -> str:
    """Compute lowercase hex SHA-256 of a file using constant-memory streaming."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)

    return digest.hexdigest()


def _clear_cuda_cache() -> None:
    """Release cached PyTorch CUDA blocks back to the driver if CUDA is available.

    Imported lazily inside the worker thread so lightweight process (e.g., unit tests or CPU-only tooling)
    do not pay torch's startup import cost.
    """
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        return
    except Exception as exc:
        logger.warning("Failed to clear CUDA cache (continuing): %s", exc)


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


class IngestionService:
    """Coordinates idempotency, VRAM serialization, parsing, embedding, and DB"""

    def __int__(
        self,
        *,
        pool: AsyncConnectionPool[Any],
        repository: DocumentRepositoryDep,
        parser: PDFParserDep,
        chunker: ChunkerDep,
        embeddings: EmbeddingClientDep,
        unload_after_embed: bool = True,
    ):
        self._pool = pool
        self._repo = repository
        self._parser = parser
        self._chunker = chunker
        self._embeddings = embeddings
        self._unload_after_embed = unload_after_embed
        # Single GPU lock prevents Docling + Ollama (or two Docling runs) from
        # colliding inside the MX350's 2 GB VRAM budget.
        self._gpu_lock = asyncio.Lock()

    async def ingest_file(
        self,
        pdf_path: Path,
        metadata: DocumentMetadata,
        *,
        file_hash: str | None = None,
    ) -> IngestResult:
        """Ingest one PDF file and its metadata into ParadeDB.

        Important: always identifies documents by `metadata.file_name` NOT
        `pdf_path.name` because FastAPI writes uploads to random temp filenames
        e.g., `/tmp/tmp8x2k9a.pdf`).

        Pass `file_hash` when the caller already computed SHA-256 (e.g., while
        streaming a FastAPI `UploadFile` to disk) to avoid reading the file twice."""

        started = time.perf_counter()

        self._validate_inputs(pdf_path, metadata)
        resolved_hash = file_hash or await asyncio.to_thread(
            compute_file_sha256, pdf_path
        )

        # Step 1: Fast-path duplicate & conflict check (no GPU lock, no open txn).
        # The connection is returned to the pool immediately after this lookup so
        # slow Docling/Ollama stages never starve GET /health or search queries.
        async with self._pool.connection() as conn:
            preflight_status = await self._check_existing_state(
                conn, metadata=metadata, file_hash=resolved_hash
            )

        if preflight_status == "skipped":
            logger.info(
                "Skipping unchanged document file_name=%s hash=%s",
                metadata.file_name,
                resolved_hash[:12],
            )
            return IngestResult(
                doc_id=metadata.doc_id,
                file_name=metadata.file_name,
                file_hash=resolved_hash,
                status="skipped",
                elapsed_ms=_elapsed_ms(started),
            )

        # Steps 2-4: GPU-serialized pipeline (Docling -> Chunk -> Ollama Embed).
        async with self._gpu_lock:
            # Evict any warm ollama model left over from earlier queries or a
            # failed job so Docling starts with maximum headroom on 2 GB VRAM.
            await self._embeddings.unload()

            parsed_doc = await asyncio.to_thread(self._parse_and_clear_cache, pdf_path)

            chunking_result = await asyncio.to_thread(
                self._chunker.chunk, parsed_doc, metadata
            )

            if not chunking_result.parents or not chunking_result.children:
                raise InvalidDocumentError(
                    f"No retrievable chunks extracted from '{metadata.file_name}' "
                    "(PDF may be scanned-only since OCR is disabled)."
                )

            child_texts = [child.content for child in chunking_result.children]

            try:
                vectors = await self._embeddings.embed_documents(child_texts)
            finally:
                # Always release VRAM even if a mid-batch embedding call fails,
                # so the next PDF does not inherit a partially loaded GPU.
                if self._unload_after_embed:
                    await self._embeddings.unload()

        # Step 5: Single atomic ParadeDB transaction (opened ONLY after all
        # chunks and 1,024-dim vectors are validated in memory).
        async with self._pool.connection() as conn:
            async with conn.transaction():
                # Re-check inside the transaction to close the race window if
                # another request committed the same file while we worked on GPU.
                tx_status = await self._check_existing_state(
                    conn, metadata, resolved_hash
                )

                if tx_status == "skipped":
                    return IngestResult(
                        doc_id=metadata.doc_id,
                        file_name=metadata.file_name,
                        file_hash=resolved_hash,
                        status="skipped",
                        elapsed_ms=_elapsed_ms(started),
                    )

                if tx_status == "replaced":
                    # ON DELETE CASCADE clears old parent_chunks, child_chunks,
                    # pgvector HNSW entries, and pg_search BM25 entries atomically.
                    await self._repo.delete_by_file_name(conn, metadata.file_name)

                # Order-independent lineage check; if a newer full-replacement
                # doc (e.g., RBI 2025) was already ingested earlier, insert this
                # older doc directly as `superseded` with inclusive `valid_till`.
                superseding = await self._repo.find_superseding_replacement(
                    conn, target_doc_id=metadata.doc_id
                )
                status_override: str | None = None
                valid_till_override: date | None = None
                if superseding is not None:
                    status_override = "superseded"
                    if (
                        metadata.valid_till is None
                        and superseding["valid_from"] is not None
                    ):
                        valid_till_override = superseding["valid_from"] - timedelta(
                            days=1
                        )

                await self._repo.insert_document(
                    conn,
                    metadata,
                    file_hash=resolved_hash,
                    status_override=status_override,
                    valid_till_override=valid_till_override,
                )
                await self._repo.insert_parent_chunks(conn, chunking_result.parents)
                await self._repo.insert_child_chunks(
                    conn, chunking_result.children, vectors
                )

                # Forward lineage check: runs even if `status_override` was set
                # above so a 3-version chain (2025 -> 2023 -> 2021) still marks
                # 2021 as superseded when 2023 arrives last.
                superseded_doc_id = await self._repo.apply_forward_supersedes(
                    conn,
                    new_doc_type=str(metadata.doc_type),
                    supersedes_doc_id=metadata.supersedes,
                    new_valid_from=metadata.valid_from,
                )
            elapsed = _elapsed_ms(started)
            logger.info(
                "Ingest %s: doc_id=%s parents=%d children=%d superseded=%s (%d ms)",
                tx_status,
                metadata.doc_id,
                len(chunking_result.parents),
                len(chunking_result.children),
                superseded_doc_id,
                elapsed,
            )
            return IngestResult(
                doc_id=metadata.doc_id,
                file_name=metadata.file_name,
                file_hash=resolved_hash,
                status=tx_status,
                parent_chunks_count=len(chunking_result.parents),
                child_chunks_count=len(chunking_result.children),
                superseded_doc_id=superseded_doc_id,
                elapsed_ms=elapsed,
            )

    async def _check_existing_state(
        self,
        conn: Any,
        *,
        metadata: DocumentMetadata,
        file_hash: str,
    ) -> IngestStatus:
        """Classify whether this ingest is `ingested`, `replaced`, or `skipped`."""
        existing_by_file = await self._repo.get_by_file_name(conn, metadata.file_name)
        if existing_by_file is not None and existing_by_file["file_hash"] == file_hash:
            return "skipped"

        existing_by_id = await self._repo.get_by_doc_id(conn, metadata.doc_id)
        if (
            existing_by_id is not None
            and existing_by_id["file_name"] != metadata.file_name
        ):
            raise DocumentConflictError(
                f"doc_id '{metadata.doc_id}' is already assigned to "
                f"'{existing_by_id['file_name']}', not '{metadata.file_name}'"
            )

        return "replaced" if existing_by_file is not None else "ingested"

    def _validate_inputs(self, pdf_path: Path, metadata: DocumentMetadata) -> None:
        """Fail fast on bad files or self-referential lineage metadata."""
        if not pdf_path.exists() or not pdf_path.is_file():
            raise InvalidDocumentError(f"PDF file not found: {pdf_path}")
        if pdf_path.stat().st_size == 0:
            raise InvalidDocumentError(f"PDF file '{metadata.file_name}' is empty")
        if metadata.supersedes and metadata.supersedes == metadata.doc_id:
            raise InvalidDocumentError(
                f"Document '{metadata.doc_id}' cannot supersede itself"
            )

    def _parse_and_clear_cache(self, pdf_path: Path) -> ParsedDocument:
        """Run Stage 1 Docling parsing and always release PyTorch CUDA cache"""
        try:
            return self._parser.parse(pdf_path)
        finally:
            _clear_cuda_cache()

            i
