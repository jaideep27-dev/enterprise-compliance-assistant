CREATE EXTENSION IF NOT EXISTS pg_search;
CREATE EXTENSION IF NOT EXISTS vector;

-- 1. Document-level metadata & lineage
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

-- 2. Parent chunks (~1,200 tokens): full clauses returned to the LLM
CREATE TABLE IF NOT EXISTS parent_chunks (
    parent_id       TEXT PRIMARY KEY,
    doc_id          TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    section_title   TEXT NOT NULL,
    page_start      INT NOT NULL,
    page_end        INT NOT NULL,
    content         TEXT NOT NULL,
    token_count     INT NOT NULL
);

-- 3. Child chunks (~350 tokens): indexed for BM25 + vector search)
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

-- Metadata pre-filter indexes
CREATE INDEX IF NOT EXISTS idx_documents_vendor ON documents (vendor_name);
CREATE INDEX IF NOT EXISTS idx_documents_type   ON documents (doc_type);
CREATE INDEX IF NOT EXISTS idx_documents_status ON documents (status);
CREATE INDEX IF NOT EXISTS idx_child_doc_id     ON child_chunks (doc_id);
CREATE INDEX IF NOT EXISTS idx_child_parent_id  ON child_chunks (parent_id);
-- Indexing for temporal queries (filtering by metadata)
CREATE INDEX IF NOT EXISTS idx_documents_validity ON documents (valid_from, valid_till);

-- True BM25 index (replaces tsvector + GIN)
CREATE INDEX IF NOT EXISTS idx_child_bm25
    ON child_chunks USING bm25 (
        child_id,
        section_title,
        content,
        doc_id
    )
    WITH (key_field = 'child_id');

-- For hybrid search (RRF with BM25)
CREATE INDEX IF NOT EXISTS idx_child_embedding_hnsw
    ON child_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);