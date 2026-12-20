"""Batch CLI loader for the ApexPay compliance corpus (`metadata_manifest.json`).

Reuses `IngestionService` directly (same hashing, GPU serialization, VRAM
eviction, and order-independent `supersedes` logic as `POST /ingest`).

Usage:
    uv run python scripts/ingest_corpus.py --corpus-dir data/corpus --dry-run
    uv run python scripts/ingest_corpus.py --corpus-dir data/corpus
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from enterprise_compliance_assistant.core.config import chunking_settings, embedding_settings, database_settings
from enterprise_compliance_assistant.db.pool import create_db_pool
from enterprise_compliance_assistant.db.repositories import DocumentRepository
from enterprise_compliance_assistant.ingestion.chunker import ParentChildChunker
from enterprise_compliance_assistant.ingestion.embeddings import EmbeddingClient
from enterprise_compliance_assistant.ingestion.pdf_parser import DoclingPDFParser
from enterprise_compliance_assistant.ingestion.schemas import DocumentMetadata
from enterprise_compliance_assistant.ingestion.service import IngestionService

logger = logging.getLogger("ingest_corpus")

# Manifest helper keys that locate files on disk rather than belonging in Postgres.
_NON_METADATA_KEYS = frozenset({"path", "file_path", "relative_path", "subdir", "notes"})

def _load_manifest_entries(manifest_path: Path) -> list[dict[str, Any]]:
    """Accept either a top-level JSON list `[...]` or `{"documents": [...]}`."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict) and isinstance(raw.get("documents"), list):
        return raw["documents"]
    raise ValueError(
        f"Unsupported manifest structure in {manifest_path}: "
        "expected a JSON list or an object with a 'documents' list."
    )

def _resolve_pdf_path(corpus_dir: Path, entry: dict[str, Any], file_name: str) -> Path:
    """Resolve a PDF path from an explicit manifest path key or recursive lookup."""
    if candidate_val := entry.get("file_path"):
        candidate = Path(candidate_val)
        if not candidate.is_absolute():
            candidate = corpus_dir / candidate
        if candidate.is_file():
            return candidate

        raise FileNotFoundError(
            f"Manifest file_path='{candidate}' does not exist under {corpus_dir}"
        )

    # Fall back to searching subdirectories (contracts/, amendments/, policies/, etc.).
    matches = sorted(corpus_dir.rglob(file_name))
    if not matches:
        raise FileNotFoundError(f"Could not locate '{file_name}' under {corpus_dir}")
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous file_name '{file_name}' matched multiple files: {matches}"
        )
    return matches[0]

def _load_and_validate_items(
    corpus_dir: Path,
    manifest_path: Path,
) -> list[tuple[Path, DocumentMetadata]]:
    """Validate every manifest entry and PDF path BEFORE touching GPU or DB."""
    entries = _load_manifest_entries(manifest_path)
    items: list[tuple[Path, DocumentMetadata]] = []

    for idx, entry in enumerate(entries, start=1):
        meta_payload = {
            k: v for k, v in entry.items() if k not in _NON_METADATA_KEYS
        }
        try:
            metadata = DocumentMetadata.model_validate(meta_payload)
        except ValidationError as exc:
            raise ValueError(f"Manifest entry #{idx} failed validation:\n{exc}") from exc

        pdf_path = _resolve_pdf_path(corpus_dir, entry, metadata.file_name)
        items.append((pdf_path, metadata))

    return items


async def run_batch(
    *,
    corpus_dir: Path,
    manifest_path: Path,
    dry_run: bool,
    fail_fast: bool,
) -> int:
    items = _load_and_validate_items(corpus_dir, manifest_path)
    logger.info("Validated %d manifest entries from %s", len(items), manifest_path)

    if dry_run:
        for pdf_path, meta in items:
            logger.info(
                "  [DRY RUN] %s | type=%s | vendor=%s | supersedes=%s | file=%s",
                meta.doc_id,
                meta.doc_type,
                meta.vendor_name,
                meta.supersedes,
                pdf_path.relative_to(corpus_dir),
            )
        return 0

    pool = create_db_pool()
    await pool.open(wait=True)

    counts: Counter[str] = Counter()
    failures: list[tuple[str, str]] = []
    total_parents = 0
    total_children = 0
    started = time.perf_counter()

    try:
        embeddings = EmbeddingClient(
            model=embedding_settings.EMBEDDING_MODEL,
            base_url=embedding_settings.BASE_URL,
            expected_dimensions=embedding_settings.EMBEDDING_DIMENSIONS,
            num_ctx=embedding_settings.EMBEDDING_NUM_CTX,
            batch_size=embedding_settings.EMBEDDING_BATCH_SIZE,
            keep_alive_s=embedding_settings.EMBEDDING_KEEP_ALIVE_S,
            timeout_s=embedding_settings.EMBEDDING_TIMEOUT_S,
        )
        service = IngestionService(
            pool=pool,
            repository=DocumentRepository(),
            parser=DoclingPDFParser(),
            chunker=ParentChildChunker(config=chunking_settings),
            embeddings=embeddings,
            # Release Ollama VRAM after every PDF before Docling parses the next one.
            unload_after_embed=True,
        )

        # Sequential loop by design (MX350 2 GB VRAM safety).
        for idx, (pdf_path, metadata) in enumerate(items, start=1):
            logger.info("[%d/%d] Processing %s (%s)...", idx, len(items), metadata.doc_id, pdf_path.name)
            try:
                result = await service.ingest_file(pdf_path, metadata)
            except Exception as exc:  # noqa: BLE001
                counts["failed"] += 1
                failures.append((metadata.doc_id, str(exc)))
                logger.exception("Failed to ingest %s", metadata.doc_id)
                if fail_fast:
                    break
                continue

            counts[result.status] += 1
            total_parents += result.parent_chunks_count
            total_children += result.child_chunks_count
            logger.info(
                "  -> %s | parents=%d children=%d superseded=%s (%d ms)",
                result.status,
                result.parent_chunks_count,
                result.child_chunks_count,
                result.superseded_doc_id,
                result.elapsed_ms,
            )
    finally:
        await pool.close()

    elapsed_s = time.perf_counter() - started
    logger.info(
        "Done in %.1fs | ingested=%d replaced=%d skipped=%d failed=%d | "
        "new_parents=%d new_children=%d",
        elapsed_s,
        counts["ingested"],
        counts["replaced"],
        counts["skipped"],
        counts["failed"],
        total_parents,
        total_children,
    )
    if failures:
        for doc_id, err in failures:
            logger.error("  FAILED %s: %s", doc_id, err)
        return 1
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-ingest ApexPay compliance PDFs.")
    parser.add_argument(
        "--corpus-dir",
        type=Path,
        default=Path("data/corpus"),
        help="Root directory containing the extracted PDF folders.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Path to metadata_manifest.json (defaults to <corpus-dir>/metadata_manifest.json).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate manifest schema and PDF file paths without touching GPU or DB.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop immediately on the first document error.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    manifest_path = args.manifest or (args.corpus_dir / "metadata_manifest.json")

    exit_code = asyncio.run(
        run_batch(
            corpus_dir=args.corpus_dir,
            manifest_path=manifest_path,
            dry_run=args.dry_run,
            fail_fast=args.fail_fast,
        )
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()