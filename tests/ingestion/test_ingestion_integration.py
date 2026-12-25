import os
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from pgvector.psycopg import register_vector_async
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

import hashlib
from datetime import date

from enterprise_compliance_assistant.db.repositories import DocumentRepository
from enterprise_compliance_assistant.ingestion.chunker import ParentChildChunker
from enterprise_compliance_assistant.ingestion.schemas import (
    DocumentBlock,
    DocumentMetadata,
    ParsedDocument,
)
from enterprise_compliance_assistant.ingestion.service import (
    DocumentConflictError,
    IngestionService,
)
from enterprise_compliance_assistant.core.config import chunking_settings

TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL",
    "postgresql://apexpay:apexpay_dev_pass@localhost:5432/apexpay_test",
)


@pytest.fixture(scope="session", autouse=True)
def migrate_test_db() -> None:
    """Run Alembic migrations once against apexpay_test before any test executes."""
    if not TEST_DATABASE_URL.endswith("/apexpay_test"):
        raise RuntimeError(f"Refusing to migrate non-test DB URL: {TEST_DATABASE_URL}")

    env = {**os.environ, "DATABASE_URL": TEST_DATABASE_URL}
    # Match env.py if it reads a different env var name for the DB URL
    subprocess.run(["uv", "run", "alembic", "upgrade", "head"], env=env, check=True)


async def _configure_conn(conn) -> None:
    await register_vector_async(conn)


@pytest_asyncio.fixture
async def db_pool():
    """Yield a clean pool against apexpay_test, wiping rows before each test."""
    pool = AsyncConnectionPool(
        conninfo=TEST_DATABASE_URL,
        min_size=1,
        max_size=4,
        open=False,
        configure=_configure_conn,
        kwargs={"row_factory": dict_row},
    )

    await pool.open()
    try:
        async with pool.connection() as conn:
            row = await (
                await conn.execute("SELECT current_database() AS db")
            ).fetchone()
            # Guard on the live connection so TRUNCATE can never touch the real corpus
            assert row["db"] == "apexpay_test", f"Refusing to truncate DB: {row['db']}"
            await conn.execute("TRUNCATE documents CASCADE;")
        yield pool
    finally:
        await pool.close()


def make_fake_embedder() -> AsyncMock:
    """Return one deterministic non-zero 1,024-dim vector per input text."""
    embedder = AsyncMock()
    embedder.embed_documents = AsyncMock(
        side_effect=lambda texts: [[0.01] * 1024 for _ in texts]
    )
    embedder.unload = AsyncMock()
    return embedder


@pytest.mark.asyncio
async def test_successful_ingestion_of_a_document(
    tmp_path, db_pool: AsyncConnectionPool
):
    # Write a minimal fake PDF to tmp_path so SHA-256 reads real bytes from disk
    pdf_bytes = b"%PDF-1.4\n% minimal fake CloudHost MSA payload\n"
    pdf_path = tmp_path / "cloudhost_msa_2024.pdf"
    pdf_path.write_bytes(pdf_bytes)
    file_hash = hashlib.sha256(pdf_bytes).hexdigest()

    metadata = DocumentMetadata(
        doc_id="cloudhost_msa_2024",
        title="CloudHost Master Services Agreement",
        file_name="cloudhost_msa_2024.pdf",
        doc_type="contract",
        vendor_name="CloudHost",
        valid_from=date(2024, 1, 1),
        valid_till=None,
        supersedes=None,
        status="active",
    )

    # Small synthetic section (1 heading + 1 short paragraph -> 1 parent, 1 child)
    parsed_doc = ParsedDocument(
        source_path=str(pdf_path),
        sha256=file_hash,
        page_count=1,
        blocks=[
            DocumentBlock(
                block_index=0,
                block_type="heading",
                text="1.1 Incident Notification",
                section_path="1. Security > 1.1 Incident Notification",
                page_num=1,
            ),
            DocumentBlock(
                block_index=1,
                block_type="paragraph",
                text=(
                    "CloudHost shall notify ApexPay within 72 hours of becoming aware "
                    "of any confirmed security breach affecting customer data."
                ),
                section_path="1. Security > 1.1 Incident Notification",
                page_num=1,
            ),
        ],
    )

    # Mock only GPU boundaries; keep chunker, repository, and ParadeDB real
    fake_parser = MagicMock()
    fake_parser.parse = MagicMock(return_value=parsed_doc)
    fake_embedder = make_fake_embedder()

    repository = DocumentRepository()
    chunker = ParentChildChunker(config=chunking_settings)

    ingestion_service = IngestionService(
        pool=db_pool,
        repository=repository,
        parser=fake_parser,
        chunker=chunker,
        embeddings=fake_embedder,
        unload_after_embed=True,
    )

    # --- 1st ingest: happy path writes document + chunks to ParadeDB ---
    ingestion_result = await ingestion_service.ingest_file(
        pdf_path=pdf_path, metadata=metadata, file_hash=file_hash
    )

    assert ingestion_result.status == "ingested"
    assert ingestion_result.file_hash == file_hash
    assert ingestion_result.doc_id == "cloudhost_msa_2024"
    assert ingestion_result.file_name == "cloudhost_msa_2024.pdf"
    assert ingestion_result.parent_chunks_count == 1
    assert ingestion_result.child_chunks_count == 1
    assert ingestion_result.superseded_doc_id is None

    # Confirm rows actually committed across all 3 tables
    async with db_pool.connection() as conn:
        row = await (
            await conn.execute("SELECT COUNT(*) AS doc_count FROM documents")
        ).fetchone()
        assert row["doc_count"] == 1

        row = await (
            await conn.execute("SELECT COUNT(*) AS parent_count FROM parent_chunks")
        ).fetchone()
        assert row["parent_count"] == 1

        row = await (
            await conn.execute("SELECT COUNT(*) AS child_count FROM child_chunks")
        ).fetchone()
        assert row["child_count"] == 1

    # --- 2nd ingest: identical file_hash must short-circuit as skipped ---
    ingestion_result_2 = await ingestion_service.ingest_file(
        pdf_path=pdf_path, metadata=metadata, file_hash=file_hash
    )

    assert ingestion_result_2.status == "skipped"

    # Row counts must stay identical (no duplicate document or chunks)
    async with db_pool.connection() as conn:
        row = await (
            await conn.execute("SELECT COUNT(*) AS doc_count FROM documents")
        ).fetchone()
        assert row["doc_count"] == 1

        row = await (
            await conn.execute("SELECT COUNT(*) AS parent_count FROM parent_chunks")
        ).fetchone()
        assert row["parent_count"] == 1

        row = await (
            await conn.execute("SELECT COUNT(*) AS child_count FROM child_chunks")
        ).fetchone()
        assert row["child_count"] == 1

    # GPU mocks stay at 1: the skipped preflight check skips parse + embed
    assert fake_embedder.embed_documents.call_count == 1
    assert fake_embedder.embed_documents.await_count == 1
    assert fake_parser.parse.call_count == 1


@pytest.mark.asyncio
async def test_successful_re_ingestion_of_a_document(
    tmp_path, db_pool: AsyncConnectionPool
):
    # Write v1 fake PDF to disk for SHA-256 hashing
    pdf_bytes_old = b"%PDF-1.4\n% minimal fake CloudHost MSA payload\n"
    pdf_path = tmp_path / "cloudhost_msa_2024.pdf"
    pdf_path.write_bytes(pdf_bytes_old)
    file_hash = hashlib.sha256(pdf_bytes_old).hexdigest()

    # Compute v2 bytes/hash in memory (written to disk only before the 2nd ingest)
    pdf_bytes_new = b"%PDF-1.4\n% minimal fake CloudHost MSA payload (updated)\n"
    file_hash_new = hashlib.sha256(pdf_bytes_new).hexdigest()

    metadata = DocumentMetadata(
        doc_id="cloudhost_msa_2024",
        title="CloudHost Master Services Agreement",
        file_name="cloudhost_msa_2024.pdf",
        doc_type="contract",
        vendor_name="CloudHost",
        valid_from=date(2024, 1, 1),
        valid_till=None,
        supersedes=None,
        status="active",
    )

    # v1 parsed output: 72-hour breach SLA
    parsed_doc = ParsedDocument(
        source_path=str(pdf_path),
        sha256=file_hash,
        page_count=1,
        blocks=[
            DocumentBlock(
                block_index=0,
                block_type="heading",
                text="1.1 Incident Notification",
                section_path="1. Security > 1.1 Incident Notification",
                page_num=1,
            ),
            DocumentBlock(
                block_index=1,
                block_type="paragraph",
                text=(
                    "CloudHost shall notify ApexPay within 72 hours of becoming aware "
                    "of any confirmed security breach affecting customer data."
                ),
                section_path="1. Security > 1.1 Incident Notification",
                page_num=1,
            ),
        ],
    )

    # v2 parsed output: updated 48-hour breach SLA
    updated_parsed_doc = ParsedDocument(
        source_path=str(pdf_path),
        sha256=file_hash_new,
        page_count=1,
        blocks=[
            DocumentBlock(
                block_index=0,
                block_type="heading",
                text="1.1 Incident Notification",
                section_path="1. Security > 1.1 Incident Notification",
                page_num=1,
            ),
            DocumentBlock(
                block_index=1,
                block_type="paragraph",
                text=(
                    "CloudHost shall notify ApexPay within 48 hours of becoming aware "
                    "of any confirmed security breach affecting customer data."
                ),
                section_path="1. Security > 1.1 Incident Notification",
                page_num=1,
            ),
        ],
    )

    # Return v1 on the first parse call and v2 on the second
    fake_parser = MagicMock()
    fake_parser.parse = MagicMock(side_effect=[parsed_doc, updated_parsed_doc])
    fake_embedder = make_fake_embedder()

    repository = DocumentRepository()
    chunker = ParentChildChunker(config=chunking_settings)

    ingestion_service = IngestionService(
        pool=db_pool,
        repository=repository,
        parser=fake_parser,
        chunker=chunker,
        embeddings=fake_embedder,
        unload_after_embed=True,
    )

    # --- 1st ingest: seed initial v1 document ---
    ingestion_result = await ingestion_service.ingest_file(
        pdf_path=pdf_path, metadata=metadata, file_hash=file_hash
    )
    assert ingestion_result.status == "ingested"

    # --- 2nd ingest: same file_name with new SHA-256 triggers delete + re-ingest ---
    pdf_path.write_bytes(pdf_bytes_new)

    ingestion_result_2 = await ingestion_service.ingest_file(
        pdf_path=pdf_path,
        metadata=metadata,
        file_hash=file_hash_new,
    )
    assert ingestion_result_2.status == "replaced"

    # Verify ON DELETE CASCADE cleared v1 chunks and only v2 remains
    async with db_pool.connection() as conn:
        parent_rows = await (
            await conn.execute("SELECT content FROM parent_chunks")
        ).fetchall()
        assert len(parent_rows) == 1
        assert "48 hours" in parent_rows[0]["content"]
        assert "72 hours" not in parent_rows[0]["content"]

        child_rows = await (
            await conn.execute("SELECT content FROM child_chunks")
        ).fetchall()
        assert len(child_rows) == 1
        assert "48 hours" in child_rows[0]["content"]
        assert "72 hours" not in child_rows[0]["content"]

    # Both GPU mocks must run twice (once for v1, once for v2 replacement)
    assert fake_embedder.embed_documents.call_count == 2
    assert fake_embedder.embed_documents.await_count == 2
    assert fake_parser.parse.call_count == 2


@pytest.mark.asyncio
async def test_ingestion_of_conflicting_doc_id(tmp_path, db_pool: AsyncConnectionPool):
    # Write initial PDF to disk for SHA-256 hashing
    pdf_bytes_doc1 = b"%PDF-1.4\n% minimal fake CloudHost MSA payload\n"
    pdf_path_doc1 = tmp_path / "cloudhost_msa_2024.pdf"
    pdf_path_doc1.write_bytes(pdf_bytes_doc1)
    file_hash_doc1 = hashlib.sha256(pdf_bytes_doc1).hexdigest()

    metadata_doc1 = DocumentMetadata(
        doc_id="cloudhost_msa_2024",
        title="CloudHost Master Services Agreement",
        file_name="cloudhost_msa_2024.pdf",
        doc_type="contract",
        vendor_name="CloudHost",
        valid_from=date(2024, 1, 1),
        valid_till=None,
        supersedes=None,
        status="active",
    )

    # Doc 1 parsed output: 72-hour breach SLA
    parsed_doc1 = ParsedDocument(
        source_path=str(pdf_path_doc1),
        sha256=file_hash_doc1,
        page_count=1,
        blocks=[
            DocumentBlock(
                block_index=0,
                block_type="heading",
                text="1.1 Incident Notification",
                section_path="1. Security > 1.1 Incident Notification",
                page_num=1,
            ),
            DocumentBlock(
                block_index=1,
                block_type="paragraph",
                text=(
                    "CloudHost shall notify ApexPay within 72 hours of becoming aware "
                    "of any confirmed security breach affecting customer data."
                ),
                section_path="1. Security > 1.1 Incident Notification",
                page_num=1,
            ),
        ],
    )

    # Write a second PDF with a different file_name and hash, but the SAME doc_id
    pdf_bytes_doc2 = b"%PDF-1.4\n% minimal fake CloudHost MSA payload (NEW)\n"
    pdf_path_doc2 = tmp_path / "cloudhost_msa_2024_duplicate.pdf"
    pdf_path_doc2.write_bytes(pdf_bytes_doc2)
    file_hash_doc2 = hashlib.sha256(pdf_bytes_doc2).hexdigest()

    metadata_doc2 = DocumentMetadata(
        doc_id="cloudhost_msa_2024",
        title="CloudHost Master Services Agreement Duplicate",
        file_name="cloudhost_msa_2024_duplicate.pdf",
        doc_type="contract",
        vendor_name="CloudHost",
        valid_from=date(2024, 1, 1),
        valid_till=None,
        supersedes=None,
        status="active",
    )

    # Doc 2 parsed output: should never be used if preflight rejects the conflict
    parsed_doc2 = ParsedDocument(
        source_path=str(pdf_path_doc2),
        sha256=file_hash_doc2,
        page_count=1,
        blocks=[
            DocumentBlock(
                block_index=0,
                block_type="heading",
                text="1.1 Incident Notification",
                section_path="1. Security > 1.1 Incident Notification",
                page_num=1,
            ),
            DocumentBlock(
                block_index=1,
                block_type="paragraph",
                text=(
                    "CloudHost shall notify ApexPay within 48 hours of becoming aware "
                    "of any confirmed security breach affecting customer data."
                ),
                section_path="1. Security > 1.1 Incident Notification",
                page_num=1,
            ),
        ],
    )

    # Mock GPU boundaries; parsed_doc2 is supplied only as a guard against silent overwrite
    fake_parser = MagicMock()
    fake_parser.parse = MagicMock(side_effect=[parsed_doc1, parsed_doc2])
    fake_embedder = make_fake_embedder()

    repository = DocumentRepository()
    chunker = ParentChildChunker(config=chunking_settings)

    ingestion_service = IngestionService(
        pool=db_pool,
        repository=repository,
        parser=fake_parser,
        chunker=chunker,
        embeddings=fake_embedder,
        unload_after_embed=True,
    )

    # --- 1st ingest: seed initial document owning doc_id="cloudhost_msa_2024" ---
    ingestion_result = await ingestion_service.ingest_file(
        pdf_path=pdf_path_doc1, metadata=metadata_doc1, file_hash=file_hash_doc1
    )
    assert ingestion_result.status == "ingested"

    # --- 2nd ingest: different file_name reusing the same doc_id must raise conflict ---
    with pytest.raises(DocumentConflictError, match="already assigned to"):
        await ingestion_service.ingest_file(
            pdf_path=pdf_path_doc2, metadata=metadata_doc2, file_hash=file_hash_doc2
        )

        # Row values must stay identical (cloudhost_msa_2024.pdf)
        async with db_pool.connection() as conn:
            rows = await (
                await conn.execute(
                    "SELECT DISTINCT file_name distinct_doc_id FROM documents"
                )
            ).fetchall()
            assert len(rows) == 1
            assert rows[0]["distinct_doc_id"] == "cloudhost_msa_2024.pdf"

        # GPU mocks stay at 1: the skipped preflight check skips parse + embed
        assert fake_embedder.embed_documents.call_count == 1
        assert fake_embedder.embed_documents.await_count == 1
        assert fake_parser.parse.call_count == 1


@pytest.mark.asyncio
async def test_document_in_order_ingestion(
    tmp_path, db_pool: AsyncConnectionPool
):
    # --- Older regulation: RBI 2023 ---
    pdf_bytes_2023 = b"%PDF-1.4\n% synthetic RBI outsourcing 2023\n"
    pdf_path_2023 = tmp_path / "rbi_outsourcing_2023.pdf"
    pdf_path_2023.write_bytes(pdf_bytes_2023)
    hash_2023 = hashlib.sha256(pdf_bytes_2023).hexdigest()

    meta_2023 = DocumentMetadata(
        doc_id="rbi_outsourcing_2023",
        title="RBI IT Outsourcing Directions 2023",
        file_name="rbi_outsourcing_2023.pdf",
        doc_type="regulation",
        vendor_name=None,
        valid_from=date(2023, 5, 1),
        valid_till=None,
        supersedes=None,
        status="active",
    )

    parsed_2023 = ParsedDocument(
        source_path=str(pdf_path_2023),
        sha256=hash_2023,
        page_count=1,
        blocks=[
            DocumentBlock(
                block_index=0,
                block_type="heading",
                text="1.1 Outsourcing Governance",
                section_path="1. Governance > 1.1 Outsourcing Governance",
                page_num=1,
            ),
            DocumentBlock(
                block_index=1,
                block_type="paragraph",
                text="Regulated entities shall maintain an inventory of material IT outsourcing arrangements.",
                section_path="1. Governance > 1.1 Outsourcing Governance",
                page_num=1,
            ),
        ],
    )

    # --- Newer regulation: RBI 2025 (supersedes RBI 2023) ---
    pdf_bytes_2025 = b"%PDF-1.4\n% synthetic RBI outsourcing 2025\n"
    pdf_path_2025 = tmp_path / "rbi_outsourcing_2025.pdf"
    pdf_path_2025.write_bytes(pdf_bytes_2025)
    hash_2025 = hashlib.sha256(pdf_bytes_2025).hexdigest()

    meta_2025 = DocumentMetadata(
        doc_id="rbi_outsourcing_2025",
        title="RBI IT Outsourcing Directions 2025",
        file_name="rbi_outsourcing_2025.pdf",
        doc_type="regulation",
        vendor_name=None,
        valid_from=date(2025, 4, 1),
        valid_till=None,
        supersedes="rbi_outsourcing_2023",
        status="active",
    )

    parsed_2025 = ParsedDocument(
        source_path=str(pdf_path_2025),
        sha256=hash_2025,
        page_count=1,
        blocks=[
            DocumentBlock(
                block_index=0,
                block_type="heading",
                text="1.1 Outsourcing Governance",
                section_path="1. Governance > 1.1 Outsourcing Governance",
                page_num=1,
            ),
            DocumentBlock(
                block_index=1,
                block_type="paragraph",
                text="Regulated entities shall conduct annual risk reassessments of critical cloud vendors.",
                section_path="1. Governance > 1.1 Outsourcing Governance",
                page_num=1,
            ),
        ],
    )

    fake_embedder = make_fake_embedder()
    fake_parser = MagicMock()
    fake_parser.parse = MagicMock(side_effect=[parsed_2023, parsed_2025])

    repository = DocumentRepository()
    chunker = ParentChildChunker(config=chunking_settings)

    ingestion_service = IngestionService(
        pool=db_pool,
        repository=repository,
        parser=fake_parser,
        chunker=chunker,
        embeddings=fake_embedder,
        unload_after_embed=True,
    )

    # Ingest RBI 2023 doc
    ingestion_result_doc1 = await ingestion_service.ingest_file(
        pdf_path=pdf_path_2023, metadata=meta_2023, file_hash=hash_2023
    )

    assert ingestion_result_doc1.file_name == "rbi_outsourcing_2023.pdf"
    assert ingestion_result_doc1.superseded_doc_id is None

    # Ingest RBI 2025 doc
    ingestion_result_doc2 = await ingestion_service.ingest_file(
        pdf_path=pdf_path_2025, metadata=meta_2025, file_hash=hash_2025
    )

    assert ingestion_result_doc2.superseded_doc_id == "rbi_outsourcing_2023"

    async with db_pool.connection() as conn:
        result = await (
            await conn.execute(
                "SELECT status, valid_till FROM documents WHERE doc_id = 'rbi_outsourcing_2023'"
            )
        ).fetchone()
        assert result['status'] == "superseded"
        assert result['valid_till'] == date(2025, 3, 31)

        result = await (
            await conn.execute(
                "SELECT supersedes FROM documents WHERE doc_id = 'rbi_outsourcing_2025'"
            )
        ).fetchone()
        assert result['supersedes'] == "rbi_outsourcing_2023"


@pytest.mark.asyncio
async def test_document_out_of_order_ingestion(
    tmp_path, db_pool: AsyncConnectionPool
):
    # --- Newer regulation ingested FIRST: RBI 2025 (supersedes RBI 2023) ---
    pdf_bytes_2025 = b"%PDF-1.4\n% synthetic RBI outsourcing 2025\n"
    pdf_path_2025 = tmp_path / "rbi_outsourcing_2025.pdf"
    pdf_path_2025.write_bytes(pdf_bytes_2025)
    hash_2025 = hashlib.sha256(pdf_bytes_2025).hexdigest()

    meta_2025 = DocumentMetadata(
        doc_id="rbi_outsourcing_2025",
        title="RBI IT Outsourcing Directions 2025",
        file_name="rbi_outsourcing_2025.pdf",
        doc_type="regulation",
        vendor_name=None,
        valid_from=date(2025, 4, 1),
        valid_till=None,
        supersedes="rbi_outsourcing_2023",
        status="active",
    )

    parsed_2025 = ParsedDocument(
        source_path=str(pdf_path_2025),
        sha256=hash_2025,
        page_count=1,
        blocks=[
            DocumentBlock(
                block_index=0,
                block_type="heading",
                text="1.1 Outsourcing Governance",
                section_path="1. Governance > 1.1 Outsourcing Governance",
                page_num=1,
            ),
            DocumentBlock(
                block_index=1,
                block_type="paragraph",
                text="Regulated entities shall conduct annual risk reassessments of critical cloud vendors.",
                section_path="1. Governance > 1.1 Outsourcing Governance",
                page_num=1,
            ),
        ],
    )

    # --- Older regulation backfilled SECOND: RBI 2023 ---
    pdf_bytes_2023 = b"%PDF-1.4\n% synthetic RBI outsourcing 2023\n"
    pdf_path_2023 = tmp_path / "rbi_outsourcing_2023.pdf"
    pdf_path_2023.write_bytes(pdf_bytes_2023)
    hash_2023 = hashlib.sha256(pdf_bytes_2023).hexdigest()

    meta_2023 = DocumentMetadata(
        doc_id="rbi_outsourcing_2023",
        title="RBI IT Outsourcing Directions 2023",
        file_name="rbi_outsourcing_2023.pdf",
        doc_type="regulation",
        vendor_name=None,
        valid_from=date(2023, 5, 1),
        valid_till=None,
        supersedes=None,
        status="active",
    )

    parsed_2023 = ParsedDocument(
        source_path=str(pdf_path_2023),
        sha256=hash_2023,
        page_count=1,
        blocks=[
            DocumentBlock(
                block_index=0,
                block_type="heading",
                text="1.1 Outsourcing Governance",
                section_path="1. Governance > 1.1 Outsourcing Governance",
                page_num=1,
            ),
            DocumentBlock(
                block_index=1,
                block_type="paragraph",
                text="Regulated entities shall maintain an inventory of material IT outsourcing arrangements.",
                section_path="1. Governance > 1.1 Outsourcing Governance",
                page_num=1,
            ),
        ],
    )

    fake_embedder = make_fake_embedder()
    fake_parser = MagicMock()
    # Order matches ingestion order: 2025 first, then 2023
    fake_parser.parse = MagicMock(side_effect=[parsed_2025, parsed_2023])

    repository = DocumentRepository()
    chunker = ParentChildChunker(config=chunking_settings)

    ingestion_service = IngestionService(
        pool=db_pool,
        repository=repository,
        parser=fake_parser,
        chunker=chunker,
        embeddings=fake_embedder,
        unload_after_embed=True,
    )

    # 1. Ingest RBI 2025 first (target doc_id does not exist yet)
    ingestion_result_2025 = await ingestion_service.ingest_file(
        pdf_path=pdf_path_2025, metadata=meta_2025, file_hash=hash_2025
    )
    assert ingestion_result_2025.file_name == "rbi_outsourcing_2025.pdf"
    assert ingestion_result_2025.status == "ingested"
    assert ingestion_result_2025.superseded_doc_id is None

    # 2. Backfill RBI 2023 second (must immediately land as superseded)
    ingestion_result_2023 = await ingestion_service.ingest_file(
        pdf_path=pdf_path_2023, metadata=meta_2023, file_hash=hash_2023
    )
    assert ingestion_result_2023.file_name == "rbi_outsourcing_2023.pdf"
    assert ingestion_result_2023.status == "ingested"

    # 3. Verify final DB state matches the forward-order test identically
    async with db_pool.connection() as conn:
        row_2023 = await (
            await conn.execute(
                "SELECT status, valid_till FROM documents WHERE doc_id = 'rbi_outsourcing_2023'"
            )
        ).fetchone()
        assert row_2023["status"] == "superseded"
        assert row_2023["valid_till"] == date(2025, 3, 31)

        row_2025 = await (
            await conn.execute(
                "SELECT status, valid_till, supersedes FROM documents WHERE doc_id = 'rbi_outsourcing_2025'"
            )
        ).fetchone()
        assert row_2025["status"] == "active"
        assert row_2025["valid_till"] is None
        assert row_2025["supersedes"] == "rbi_outsourcing_2023"

        # 4. Inclusive date-boundary check (no overlap on 2025-04-01)
        boundary_sql = (
            "SELECT doc_id FROM documents "
            "WHERE valid_from <= %s AND (valid_till IS NULL OR valid_till >= %s)"
        )
        rows_mar_31 = await (
            await conn.execute(boundary_sql, (date(2025, 3, 31), date(2025, 3, 31)))
        ).fetchall()
        assert [r["doc_id"] for r in rows_mar_31] == ["rbi_outsourcing_2023"]

        rows_apr_01 = await (
            await conn.execute(boundary_sql, (date(2025, 4, 1), date(2025, 4, 1)))
        ).fetchall()
        assert [r["doc_id"] for r in rows_apr_01] == ["rbi_outsourcing_2025"]

@pytest.mark.asyncio
async def test_amendment_keeps_base_msa_active(
    tmp_path, db_pool: AsyncConnectionPool
):
    # --- 1. Base contract: CloudHost MSA 2024 ---
    pdf_bytes_msa = b"%PDF-1.4\n% synthetic CloudHost MSA 2024\n"
    pdf_path_msa = tmp_path / "cloudhost_msa_2024.pdf"
    pdf_path_msa.write_bytes(pdf_bytes_msa)
    hash_msa = hashlib.sha256(pdf_bytes_msa).hexdigest()

    meta_msa = DocumentMetadata(
        doc_id="cloudhost_msa_2024",
        title="CloudHost Master Services Agreement",
        file_name="cloudhost_msa_2024.pdf",
        doc_type="contract",
        vendor_name="CloudHost",
        valid_from=date(2024, 1, 1),
        valid_till=None,
        supersedes=None,
        status="active",
    )

    parsed_msa = ParsedDocument(
        source_path=str(pdf_path_msa),
        sha256=hash_msa,
        page_count=1,
        blocks=[
            DocumentBlock(
                block_index=0,
                block_type="heading",
                text="1.1 Incident Notification",
                section_path="1. Security > 1.1 Incident Notification",
                page_num=1,
            ),
            DocumentBlock(
                block_index=1,
                block_type="paragraph",
                text=(
                    "CloudHost shall notify ApexPay within 72 hours of becoming aware "
                    "of any confirmed security breach affecting customer data."
                ),
                section_path="1. Security > 1.1 Incident Notification",
                page_num=1,
            ),
        ],
    )

    # --- 2. Amendment overriding specific clauses of cloudhost_msa_2024 ---
    pdf_bytes_amend = b"%PDF-1.4\n% synthetic CloudHost Amendment 1 2026\n"
    pdf_path_amend = tmp_path / "cloudhost_amendment_1_2026.pdf"
    pdf_path_amend.write_bytes(pdf_bytes_amend)
    hash_amend = hashlib.sha256(pdf_bytes_amend).hexdigest()

    meta_amend = DocumentMetadata(
        doc_id="cloudhost_amendment_1_2026",
        title="CloudHost Amendment 1 (2026)",
        file_name="cloudhost_amendment_1_2026.pdf",
        doc_type="amendment",
        vendor_name="CloudHost",
        valid_from=date(2026, 1, 1),
        valid_till=None,
        supersedes="cloudhost_msa_2024",
        status="active",
    )

    parsed_amend = ParsedDocument(
        source_path=str(pdf_path_amend),
        sha256=hash_amend,
        page_count=1,
        blocks=[
            DocumentBlock(
                block_index=0,
                block_type="heading",
                text="1. Revised Incident Notification",
                section_path="Amendment 1 > 1. Revised Incident Notification",
                page_num=1,
            ),
            DocumentBlock(
                block_index=1,
                block_type="paragraph",
                text=(
                    "Section 1.1 is amended to require breach notification within "
                    "24 hours instead of 72 hours."
                ),
                section_path="Amendment 1 > 1. Revised Incident Notification",
                page_num=1,
            ),
        ],
    )

    fake_embedder = make_fake_embedder()
    fake_parser = MagicMock()
    # Order matches ingestion order: base MSA first, amendment second
    fake_parser.parse = MagicMock(side_effect=[parsed_msa, parsed_amend])

    repository = DocumentRepository()
    chunker = ParentChildChunker(config=chunking_settings)

    ingestion_service = IngestionService(
        pool=db_pool,
        repository=repository,
        parser=fake_parser,
        chunker=chunker,
        embeddings=fake_embedder,
        unload_after_embed=True,
    )

    # Ingest base MSA
    result_msa = await ingestion_service.ingest_file(
        pdf_path=pdf_path_msa, metadata=meta_msa, file_hash=hash_msa
    )
    assert result_msa.status == "ingested"
    assert result_msa.superseded_doc_id is None

    # Ingest amendment (must NOT supersede the base MSA)
    result_amend = await ingestion_service.ingest_file(
        pdf_path=pdf_path_amend, metadata=meta_amend, file_hash=hash_amend
    )
    assert result_amend.status == "ingested"
    assert result_amend.superseded_doc_id is None

    # Verify both documents stay active and linked via supersedes
    async with db_pool.connection() as conn:
        row_msa = await (
            await conn.execute(
                "SELECT status, valid_till FROM documents WHERE doc_id = 'cloudhost_msa_2024'"
            )
        ).fetchone()
        assert row_msa["status"] == "active"
        assert row_msa["valid_till"] is None

        row_amend = await (
            await conn.execute(
                "SELECT status, valid_till, supersedes FROM documents WHERE doc_id = 'cloudhost_amendment_1_2026'"
            )
        ).fetchone()
        assert row_amend["status"] == "active"
        assert row_amend["valid_till"] is None
        assert row_amend["supersedes"] == "cloudhost_msa_2024"

        # Confirm an active CloudHost query retrieves both docs together
        active_rows = await (
            await conn.execute(
                "SELECT doc_id FROM documents "
                "WHERE vendor_name = 'CloudHost' AND status = 'active' "
                "ORDER BY valid_from"
            )
        ).fetchall()
        assert [r["doc_id"] for r in active_rows] == [
            "cloudhost_msa_2024",
            "cloudhost_amendment_1_2026",
        ]

@pytest.mark.asyncio
async def test_atomic_rollback_on_child_insert_failure(
    tmp_path, db_pool: AsyncConnectionPool, monkeypatch: pytest.MonkeyPatch
):
    # Write a minimal fake PDF to tmp_path so SHA-256 reads real bytes from disk
    pdf_bytes = b"%PDF-1.4\n% minimal fake CloudHost MSA payload\n"
    pdf_path = tmp_path / "cloudhost_msa_2024.pdf"
    pdf_path.write_bytes(pdf_bytes)
    file_hash = hashlib.sha256(pdf_bytes).hexdigest()

    metadata = DocumentMetadata(
        doc_id="cloudhost_msa_2024",
        title="CloudHost Master Services Agreement",
        file_name="cloudhost_msa_2024.pdf",
        doc_type="contract",
        vendor_name="CloudHost",
        valid_from=date(2024, 1, 1),
        valid_till=None,
        supersedes=None,
        status="active",
    )

    # Small synthetic section (1 heading + 1 short paragraph -> 1 parent, 1 child)
    parsed_doc = ParsedDocument(
        source_path=str(pdf_path),
        sha256=file_hash,
        page_count=1,
        blocks=[
            DocumentBlock(
                block_index=0,
                block_type="heading",
                text="1.1 Incident Notification",
                section_path="1. Security > 1.1 Incident Notification",
                page_num=1,
            ),
            DocumentBlock(
                block_index=1,
                block_type="paragraph",
                text=(
                    "CloudHost shall notify ApexPay within 72 hours of becoming aware "
                    "of any confirmed security breach affecting customer data."
                ),
                section_path="1. Security > 1.1 Incident Notification",
                page_num=1,
            ),
        ],
    )

    # Mock only GPU boundaries; keep chunker, repository, and ParadeDB real
    fake_parser = MagicMock()
    fake_parser.parse = MagicMock(return_value=parsed_doc)
    fake_embedder = make_fake_embedder()

    repository = DocumentRepository()
    chunker = ParentChildChunker(config=chunking_settings)

    # Fault injection: let insert_document and insert_parent_chunks execute for real,
    # then crash inside the same transaction when inserting child chunks
    async def fail_insert_children(*args, **kwargs) -> None:
        raise RuntimeError("simulated child insert failure")

    monkeypatch.setattr(repository, "insert_child_chunks", fail_insert_children)

    ingestion_service = IngestionService(
        pool=db_pool,
        repository=repository,
        parser=fake_parser,
        chunker=chunker,
        embeddings=fake_embedder,
        unload_after_embed=True,
    )

    # Ingest must propagate the simulated failure from inside the transaction
    with pytest.raises(RuntimeError, match="simulated child insert failure"):
        await ingestion_service.ingest_file(
            pdf_path=pdf_path, metadata=metadata, file_hash=file_hash
        )

    # Verify PostgreSQL rolled back ALL writes (zero orphan doc or parent rows left behind)
    async with db_pool.connection() as conn:
        row = await (
            await conn.execute("SELECT COUNT(*) AS doc_count FROM documents")
        ).fetchone()
        assert row["doc_count"] == 0

        row = await (
            await conn.execute("SELECT COUNT(*) AS parent_count FROM parent_chunks")
        ).fetchone()
        assert row["parent_count"] == 0

        row = await (
            await conn.execute("SELECT COUNT(*) AS child_count FROM child_chunks")
        ).fetchone()
        assert row["child_count"] == 0
