"""initial_compliance_schema

Revision ID: 7919716482bd
Revises:
Create Date: 2026-12-11 23:04:31.289818

"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "7919716482bd"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_search;")

    op.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            doc_id          TEXT PRIMARY KEY,
            title           TEXT NOT NULL,
            file_name       TEXT NOT NULL UNIQUE,
            doc_type        TEXT NOT NULL CHECK (doc_type IN ('contract', 'amendment', 'policy', 'sop', 'regulation')),
            vendor_name     TEXT NOT NULL,
            valid_from      DATE,
            valid_till      DATE,
            status          TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'superseded')),
            supersedes      TEXT,
            file_hash       TEXT NOT NULL,
            ingested_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
    """)

    op.execute("""
        CREATE TABLE IF NOT EXISTS parent_chunks (
            parent_id       TEXT PRIMARY KEY,
            doc_id          TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
            section_title   TEXT NOT NULL,
            page_start      INT NOT NULL,
            page_end        INT NOT NULL,
            content         TEXT NOT NULL,
            token_count     INT NOT NULL
        );
    """)

    op.execute("""
        CREATE TABLE IF NOT EXISTS child_chunks (
            child_id        TEXT PRIMARY KEY,
            parent_id       TEXT NOT NULL REFERENCES parent_chunks(parent_id) ON DELETE CASCADE,
            doc_id          TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
            chunk_index     INT NOT NULL,
            section_title   TEXT NOT NULL,
            page_num        INT NOT NULL,
            content         TEXT NOT NULL,
            token_count     INT NOT NULL,
            embedding       vector(1024) Not NULL        
        );
    """)

    op.execute("""
        CREATE INDEX IF NOT EXISTS idx_documents_vendor ON documents (vendor_name);
        CREATE INDEX IF NOT EXISTS idx_documents_type   ON documents (doc_type);
        CREATE INDEX IF NOT EXISTS idx_documents_status ON documents (status);
        CREATE INDEX IF NOT EXISTS idx_child_doc_id     ON child_chunks (doc_id);
        CREATE INDEX IF NOT EXISTS idx_child_parent_id  ON child_chunks (parent_id);
        CREATE INDEX IF NOT EXISTS idx_documents_validity ON documents (valid_from, valid_till);
        CREATE INDEX IF NOT EXISTS idx_child_bm25
            ON child_chunks USING bm25 (
                child_id,
                section_title,
                content,
                doc_id
            )
            WITH (key_field = 'child_id');
        CREATE INDEX IF NOT EXISTS idx_child_embedding_hnsw
            ON child_chunks USING hnsw (embedding vector_cosine_ops)
            WITH (m = 16, ef_construction = 64);
    """)


def downgrade() -> None:
    """Downgrade schema."""

    op.drop_table("child_chunks", if_exists=True)
    op.drop_table("parent_chunks", if_exists=True)
    op.drop_table("documents", if_exists=True)

