"""FastAPI route for single-PDF compliance document ingestion.

Thin HTTP layer only:
- Validates multipart upload (size, PDF magic bytes, safe filename, metadata JSON).
- Streams the upload to a temporary directory while computing SHA-256 once.
- Delegates all VRAM locking, parsing, chunking, embedding, and transactional
  ParadeDB writes to the shared `IngestionService` on `app.state`.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
)
from pydantic import ValidationError

from enterprise_compliance_assistant.api.dependencies import IngestionServiceDep
from enterprise_compliance_assistant.ingestion.embeddings import EmbeddingError
from enterprise_compliance_assistant.ingestion.schemas import (
    DocumentMetadata,
    IngestResult,
)
from enterprise_compliance_assistant.ingestion.service import (
    DocumentConflictError,
    IngestionService,
    InvalidDocumentError,
)

router = APIRouter(tags=["ingestion"])

# 1 MiB streaming buffer keeps RAM flat even for large regulatory PDFs.
_UPLOAD_CHUNK_BYTES = 1024 * 1024

# Comfortably covers RBI 2025, DPDP Act 2023, and PCI-DSS v4.x quick reference.
_MAX_UPLOAD_BYTES = 50 * 1024 * 1024


def _validate_safe_pdf_filename(file_name: str) -> str:
    """Ensure `file_name` is a plain `.pdf` basename with no traversal segments.

    Prevents `Path(tmp_dir) / file_name` from escaping the temp directory and
    keeps Docling checkpoint stems deterministic and human readable."""

    if (
        not file_name
        or "/" in file_name
        or "\\" in file_name
        or "\x00" in file_name
        or file_name in {".", ".."}
        or not file_name.lower().endswith(".pdf")
    ):
        raise HTTPException(
            status_code=400,
            detail=(
                "metadata.file_name must be a plain .pdf filename without "
                "path separators."
            ),
        )
    return file_name


async def _stream_upload_and_hash(
    upload: Annotated[UploadFile, File()], dest_path: Path
) -> str:
    """Stream an UploadFile to `dest_path`, validate PDF bytes, and return SHA-256."""
    digest = hashlib.sha256()
    total_bytes = 0
    checked_magic = False

    try:
        with dest_path.open("wb") as out_file:
            while chunk := await upload.read(_UPLOAD_CHUNK_BYTES):
                if not checked_magic:
                    # Per PDF spec, the %PDF- header appears in the first 1,204 bytes.
                    # Catches renamed HTML/text files that bypass extension checks.
                    if b"%PDF-" not in chunk[:1024]:
                        raise HTTPException(
                            status_code=400,
                            detail="Uploaded file is not a valid PDF (missing %PDF- header).",
                        )
                    checked_magic = True

                total_bytes += len(chunk)
                if total_bytes > _MAX_UPLOAD_BYTES:
                    max_mb = _MAX_UPLOAD_BYTES // (1024 * 1024)
                    raise HTTPException(
                        status_code=413,
                        detail=f"Uploaded PDF exceeds the {max_mb} MB limit.",
                    )
                digest.update(chunk)
                out_file.write(chunk)
    finally:
        # Release the spooled tempfile descriptor immediately even on error.
        await upload.close()

    if total_bytes == 0:
        raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")

    return digest.hexdigest()


@router.post(
    "/ingest",
    response_model=IngestResult,
    responses={
        200: {
            "description": "Document replaced (new hash) or skipped (unchanged hash)"
        },
        201: {"description": "New document ingested"},
        400: {"description": "Invalid PDF, filename, or empty extracted content."},
        409: {"description": "doc_id already belongs to a different file_name"},
        413: {"description": "PDF exceeds maximum upload size"},
        422: {"description": "Invalid metadata JSON payload"},
        503: {"description": "Embedding backend (Ollama) unavailable or failed"},
    },
)
async def ingest_document(
    response: Response,
    file: Annotated[UploadFile, File(description="PDF compliance document to ingest")],
    metadata_json: Annotated[
        str, Form(alias="metadata", description="JSON-encoded DocumentMetadata payload")
    ],
    service: IngestionServiceDep,
) -> IngestResult:
    """Ingest a single PDF + JSON metadata into ParadeDB atomically"""
    try:
        metadata = DocumentMetadata.model_validate_json(metadata_json)
    except ValidationError as exc:
        # Round-trip through exc.json() so custom ValueError objects in ctx
        # stay safely JSON-serializable for FastAPI's error response.
        raise HTTPException(
            status_code=422, detail=json.loads(exc.json(include_url=False))
        ) from exc

    safe_name = _validate_safe_pdf_filename(metadata.file_name)
    if file.filename and not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Uploaded file must have a .pdf extension.",
        )

    # TemporaryDirectory guarentees deletion even if parsing/embedding throws or
    # the client disconnects mid-request.
    with tempfile.TemporaryDirectory(prefix="apexpay_ingest_") as tmp_dir:
        temp_pdf_path = Path(tmp_dir) / safe_name
        file_hash = await _stream_upload_and_hash(file, temp_pdf_path)

        try:
            result = await service.ingest_file(temp_pdf_path, metadata, file_hash)
        except InvalidDocumentError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except DocumentConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except EmbeddingError as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Embedding service error: {exc}",
            ) from exc

    # 201 for brand-new documents; 200 for idempotent skips or cascade replacements.
    response.status_code = 201 if result.status == "ingested" else 200
    return result
