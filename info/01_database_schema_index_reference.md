# Database Schema & Index Reference (`enterprise_compliance_assistant`)

This document explains the PostgreSQL + ParadeDB (`pg_search`) + `pgvector` schema designed for hybrid search (BM25 + dense vector similarity merged via Reciprocal Rank Fusion) with parent-child chunking.

---

## 1. Extensions

```sql
CREATE EXTENSION IF NOT EXISTS pg_search;
CREATE EXTENSION IF NOT EXISTS vector;
```

* **`pg_search` (ParadeDB):** Adds native BM25 full-text search (powered by Tantivy) directly inside PostgreSQL with IDF weighting, TF saturation, and length normalization.
* **`vector` (`pgvector`):** Adds the `vector(N)` data type, cosine distance operators (`<=>`), and HNSW approximate nearest-neighbor indexing.

---

## 2. Table 1: `documents` (Metadata, Lineage & Idempotency)

Stores **one row per PDF** (16 rows for the ApexPay corpus) to support metadata pre-filtering before chunk retrieval.

* **`CHECK` constraints (`doc_type`, `status`):** Database-level guardrails that reject invalid values or typos before bad data pollutes filters.
* **`valid_from` / `valid_till`:** Models exact contract/policy validity windows (`valid_till IS NULL` for active policies without an expiry date).
* **`supersedes`:** Tracks lineage back to overridden documents/clauses (e.g., `DOC-MSA-001 (Sections 2.1, 4.2, 6.1)`).
* **`file_hash`:** Stores the SHA-256 hash of the PDF file for idempotent ingestion (skip unchanged files; cleanly replace modified ones).

---

## 3. Table 2: `parent_chunks` (LLM Context Layer)

Stores large, complete legal clauses or sections (~1,200 tokens) so the LLM receives full legal context without truncated exceptions.

* **`REFERENCES documents(doc_id) ON DELETE CASCADE`:** Deleting or re-ingesting a document automatically cleans up its parent and child chunks, preventing orphaned rows.
* **`page_start` / `page_end`:** Tracks multi-page clauses for accurate citations (e.g., `Pages 1–2`).

---

## 4. Table 3: `child_chunks` (Search & Retrieval Layer)

Stores granular slices (~350 tokens) of each parent clause for sharper embeddings and tighter BM25 scoring.

* **Parent-Child Flow at Query Time:** Hybrid RRF search matches against **`child_chunks`**, joins on **`parent_id`**, deduplicates parents if multiple children match the same clause, and sends **`parent_chunks.content`** to the LLM.
* **`chunk_index`:** Preserves sequential order of child slices within a parent.
* **`embedding vector(1024)`:** Stores the dense embedding vector (1024-dim for `qwen3-embedding:0.6b`; adjust to `768` for `nomic-embed-text` or `1536` for OpenAI).

---

## 5. Index Groups

* **B-Tree Indexes (`idx_documents_*`, `idx_child_*`):** Accelerates metadata pre-filtering (`vendor_name`, `doc_type`, `status`) and foreign-key `JOIN` / `CASCADE` operations.
* **ParadeDB BM25 Index (`idx_child_bm25`):**
  * `USING bm25 (...)`: Builds a disk-backed Tantivy inverted index over `section_title`, `content`, and `doc_id`.
  * `WITH (key_field = 'child_id')`: Maps `pdb.score(child_id)` back to Postgres rows.
* **`pgvector` HNSW Index (`idx_child_embedding_hnsw`):**
  * **HNSW:** Multi-layer proximity graph for fast approximate nearest-neighbor search; works on empty tables without a training step.
  * **`vector_cosine_ops`:** Optimizes for cosine distance (`<=>`).
  * **`m = 16`:** Max bi-directional edges per node per layer.
  * **`ef_construction = 64`:** Candidate list size during graph construction (balances recall vs. insert speed).

---

## 6. Recommended Tweaks Before Applying

1. **Enforce `NOT NULL` on `embedding`:** Since you are running hybrid search with RRF, use `embedding vector(1024) NOT NULL` so unembedded chunks cannot be inserted silently.
2. **Optional Temporal Index:** Add `CREATE INDEX IF NOT EXISTS idx_documents_validity ON documents (valid_from, valid_till);` if you plan to run active-date range queries.