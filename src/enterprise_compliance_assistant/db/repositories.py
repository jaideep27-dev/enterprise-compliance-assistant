"""ParadeDB data-access repository for documents and parent/child chunks.

Design invariants:
- Pure SQL layer: accepts an active `psycopg.AsyncConnection` (configured with
  `dict_row` and `register_vector_async` from `db/pool.py`) and leaves
  transaction boundaries (`async with conn.transaction():`) to the caller.
- Pipelined batch inserts: uses `cur.executemany()` for `parent_chunks` and
  `child_chunks` so ParadeDB updates HNSW (`pgvector`) and BM25 (`pg_search`)
  indexes in a single pipelined round-trip rather than N network waits.
- Order-independent `supersedes` lineage:
  - Partial overrides (`doc_type == "amendment"`) keep the base contract `active`.
  - Full replacements (`regulation`, `policy`, `sop`, `contract`) flip the
    target doc to `superseded` and backfill `valid_till = valid_from - 1 day`
    (inclusive end date), whether the newer doc arrives second or first.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta
from typing import Any

from psycopg import AsyncConnection

from enterprise_compliance_assistant.ingestion.schemas import (
    ChildChunk,
    ParentChunk,
    DocumentMetadata,
)

# Document types that fully replace an older version referenced by 'supercedes'
# Amendments are intentionally excluded because they only partially override
# specific clauses (e.g., breach SLA or ACV) while leaving base MSA active.

FULL_REPLACEMENT_TYPES: frozenset[str] = frozenset(
    {"regulation", "policy", "sop", "contract"}
)


class DocumentRepository:
    """Repository encapsulating all ParadeDB queries for ingestion"""

    async def get_by_file_name(
        self, conn: AsyncConnection[Any], file_name: str
    ) -> dict[str, Any] | None:
        """Fetch existing document lineage fields by unique `file_name`

        Used by the ingestion fast-path to skip unchanged files (matching `file_hash`)
        or trigger a cascade replacement when a file changes."""

        sql = """
            SELECT doc_id, file_name, file_hash, status, valid_from, valid_till
            FROM documents
            WHERE file_name = %(file_name)s;
        """

        async with conn.cursor() as curr:
            await curr.execute(sql, {"file_name": file_name})
            return await curr.fetchone()

    async def get_by_doc_id(
        self, conn: AsyncConnection[Any], doc_id: str
    ) -> dict[str, Any]:
        """Fetch existing document by primary key `doc_id`.

        Used to detect `doc_id` collisions across different `file_name` values
        so the API can return a clean HTTP 409 instead of a raw UniqueViolation."""

        sql = """
            SELECT doc_id, file_name, file_hash, status
            FROM documents
            WHERE doc_id = %(doc_id)s;
        """
        async with conn.cursor() as curr:
            await curr.execute(sql, {"doc_id": doc_id})
            return await curr.fetchone()

    async def delete_by_file_name(
        self, conn: AsyncConnection[Any], file_name: str
    ) -> bool:
        """Delete a document by `file_name` ahead of re-ingestion.

        Relies on `ON DELETE CASCADE` foreign keys on `parent_chunks` and
        `child_chunks` so Postgres atomically removes all child rows along with
        their `pgvector` HNSW and `pgsearch` BM25 index entries."""

        sql = """
            DELETE FROM documents
            WHERE file_name = %(file_name)s
            RETURNING doc_id;
        """

        async with conn.cursor() as curr:
            await curr.execute(sql, {"file_name": file_name})
            deleted = await curr.fetchone()
            return deleted is not None

    async def insert_document(
        self,
        conn: AsyncConnection[Any],
        metadata: DocumentMetadata,
        *,
        file_hash: str,
        status_override: str | None = None,
        valid_till_override: date | None = None,
    ) -> None:
        """Insert one parent record into `documents`

        `status_override` and `valid_till_override` allow the service layer
        to insert an older document directly as `superseded` when its replacement
        (e.g., RBI 2025) was already ingested earlier."""

        effective_status = status_override or metadata.status
        effective_valid_till = (
            valid_till_override
            if valid_till_override is not None
            else metadata.valid_till
        )

        sql = """
        INSERT INTO documents (
            doc_id,
            title,
            file_name,
            doc_type,
            vendor_name,
            valid_from,
            valid_till,
            status,
            supersedes,
            file_hash
        )
        VALUES (
            %(doc_id)s,
            %(title)s,
            %(file_name)s,
            %(doc_type)s,
            %(vendor_name)s,
            %(valid_from)s,
            %(valid_till)s,
            %(status)s,
            %(supersedes)s,
            %(file_hash)s
        );
        """

        params = {
            "doc_id": metadata.doc_id,
            "title": metadata.title,
            "file_name": metadata.file_name,
            "doc_type": str(metadata.doc_type),
            "vendor_name": metadata.vendor_name,
            "valid_from": metadata.valid_from,
            "valid_till": effective_valid_till,
            "status": str(effective_status),
            "supersedes": metadata.supersedes,
            "file_hash": file_hash,
        }
        async with conn.cursor() as cur:
            await cur.execute(sql, params)

    async def insert_parent_chunks(
        self, conn: AsyncConnection[Any], parents: Sequence[ParentChunk]
    ) -> None:
        """Batch-insert unprefixed parent context chunks via `executemany`."""

        if not parents:
            return
        sql = """
            INSERT INTO parent_chunks (
                parent_id,
                doc_id,
                section_title,
                page_start,
                page_end,
                content,
                token_count
            )
            VALUES (
                %(parent_id)s,
                %(doc_id)s,
                %(section_title)s,
                %(page_start)s,
                %(page_end)s,
                %(content)s,
                %(token_count)s
            );
        """
        rows = [
            {
                "parent_id": p.parent_id,
                "doc_id": p.doc_id,
                "section_title": p.section_title,
                "page_start": p.page_start,
                "page_end": p.page_end,
                "content": p.content,
                "token_count": p.token_count,
            }
            for p in parents
        ]
        async with conn.cursor() as cur:
            await cur.executemany(sql, rows)

    async def insert_child_chunks(
        self,
        conn: AsyncConnection[Any],
        children: Sequence[ChildChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        """Batch-insert prefixed child chunks and 1,024-dim vectors into ParadeDB.

        `register_vector_async` on the connection pool automatically encodes
        each Python `list[float]` into Postgres's binary `vector(1024)` format.
        """
        if len(children) != len(embeddings):
            raise ValueError(
                f"Cannot insert child chunks: got {len(children)} chunks "
                f"but {len(embeddings)} embeddings"
            )
        if not children:
            return

        sql = """
            INSERT INTO child_chunks (
                child_id,
                parent_id,
                doc_id,
                chunk_index,
                section_title,
                page_num,
                content,
                token_count,
                embedding
            )
            VALUES (
                %(child_id)s,
                %(parent_id)s,
                %(doc_id)s,
                %(chunk_index)s,
                %(section_title)s,
                %(page_num)s,
                %(content)s,
                %(token_count)s,
                %(embedding)s
            );
        """
        rows = [
            {
                "child_id": child.child_id,
                "parent_id": child.parent_id,
                "doc_id": child.doc_id,
                "chunk_index": child.chunk_index,
                "section_title": child.section_title,
                "page_num": child.page_num,
                "content": child.content,
                "token_count": child.token_count,
                "embedding": list(vec),
            }
            for child, vec in zip(children, embeddings, strict=True)
        ]
        async with conn.cursor() as cur:
            await cur.executemany(sql, rows)

    async def apply_forward_supersedes(
        self,
        conn: AsyncConnection[Any],
        *,
        new_doc_type: str,
        supersedes_doc_id: str | None,
        new_valid_from: date | None,
    ) -> str | None:
        """Flip an older full-replacement document to `superseded`.

        Example: When `rbi_outsourcing_2025` (`valid_from = 2025-04-01`,
        `supersedes = 'rbi_outsourcing_2023'`) is ingested, this sets
        `rbi_outsourcing_2023.status = 'superseded'` and backfills its blank
        `valid_till` to `2025-03-31` (`new_valid_from - 1 day`).

        Returns the superseded `doc_id` if an active row was updated, or `None`
        when the new doc is an amendment or the target doc is not yet in DB."""

        if not supersedes_doc_id or new_doc_type not in FULL_REPLACEMENT_TYPES:
            return None

        cutoff_date = (
            new_valid_from - timedelta(days=1) if new_valid_from is not None else None
        )

        sql = """
            UPDATE documents
            SET 
                status = 'superseded',
                valid_till = COALESCE(valid_till, %(cutoff_date)s)
            WHERE doc_id = %(supersedes_doc_id)s
                AND status = 'active'
            RETURNING doc_id;
        """
        async with conn.cursor() as cur:
            await cur.execute(
                sql,
                {
                    "supersedes_doc_id": supersedes_doc_id,
                    "cutoff_date": cutoff_date,
                },
            )
            updated = await cur.fetchone()
            return updated["doc_id"] if updated is not None else None

    async def find_superseding_replacement(
        self,
        conn: AsyncConnection[Any],
        *,
        target_doc_id: str,
    ) -> dict[str, Any] | None:
        """Check whether an active full-replacement doc already supersedes `target_doc_id`.

        Handles out-of-order ingestion (e.g., `rbi_outsourcing_2025` ingested
        before `rbi_outsourcing_2023`). If found, returns the newer document's
        `doc_id` and `valid_from` so the caller can insert `target_doc_id` as
        `superseded` with `valid_till = valid_from - 1 day`.
        """
        sql = """
            SELECT doc_id, valid_from
            FROM documents
            WHERE supersedes = %(target_doc_id)s
              AND status = 'active'
              AND doc_type = ANY(%(replacement_types)s)
            ORDER BY valid_from DESC NULLS LAST, ingested_at DESC
            LIMIT 1;
        """
        async with conn.cursor() as cur:
            await cur.execute(
                sql,
                {
                    "target_doc_id": target_doc_id,
                    "replacement_types": list(FULL_REPLACEMENT_TYPES),
                },
            )
            return await cur.fetchone()
