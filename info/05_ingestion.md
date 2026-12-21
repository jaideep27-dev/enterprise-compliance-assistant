# Session Revision Notes: Embeddings, ParadeDB Writes & `/ingest` Pipeline

> **Scope:** Everything designed, built, and debugged in Week 1, Part 3 (`ingestion/embeddings.py`, `db/repositories.py`, `ingestion/service.py`, `api/ingest.py`, and `scripts/ingest_corpus.py`). **Hardware Constraint:** NVIDIA MX350 (**2 GB VRAM**), 16 GB RAM, ParadeDB (`pg_search` BM25 + `pgvector` HNSW).

---

## 1. Component 2 — Embedding Client (`ingestion/embeddings.py`)

### Architecture Decision: Thin Wrapper Around `langchain-ollama`

We used LangChain's `OllamaEmbeddings` so the app stays provider-agnostic (swapping to OpenAI/Bedrock later is a config change), **wrapped** in our own `EmbeddingClient` to enforce hardware and database invariants that LangChain does not handle.

### Key Concepts & Edge Cases

1. **2 GB VRAM Traps & Fixes:**

   * **KV-Cache Bloat (`num_ctx`):** `qwen3-embedding:0.6b` supports `32,768` tokens, which pre-allocates too much VRAM if left uncapped. We pinned `num_ctx=2048` (plenty of room for \~350-token child chunks and \~750-token Tier-1 table soft-overflows).
   * **Unbounded Batching:** LangChain's `aembed_documents(texts)` sends the entire list in one request—dangerous for 200+ chunk PDFs like RBI 2025 or PCI-DSS. We slice into **sequential** batches of `8` (never `asyncio.gather`, which queues batches on GPU, spikes VRAM, and causes timeouts).
   * **The Docling ↔ Ollama VRAM Handoff (`keep_alive` + `unload()`):**
     * `keep_alive=0` on every call would reload the 640 MB model 20+ times per PDF (very slow).
     * `keep_alive=300` (5 min) keeps Ollama warm *within* a PDF, but would leave \~1.1 GB occupied when Docling starts the *next* PDF → CUDA OOM.
     * **Solution:** Keep `keep_alive=300` during a PDF, and call an explicit `await client.unload()` (`keep_alive=0` with empty input) once embedding finishes.
2. **Fail-Fast Pre-DB Vector Validation:** Before opening a Postgres transaction, `EmbeddingClient` verifies:

   * Output count == input count.
   * Exact dimensionality == `1024` (catches `.env` model mismatches early).
   * Every float is `math.isfinite` (no `NaN`/`Inf`) and non-zero norm (all-zero vectors cause `NaN` cosine distance in `pgvector` HNSW).
   * **Retry Policy:** Exponential backoff (`1s -> 2s -> 4s`) on transient network errors and HTTP `5xx` only; fail fast on `4xx` (e.g., `404` model not pulled).

---

## 2. Component 3A — ParadeDB Repository (`db/repositories.py`)

### Architecture Decision: Pure SQL Layer

`DocumentRepository` accepts an active `psycopg.AsyncConnection` and has zero knowledge of Docling, Ollama, or FastAPI. The **caller** (`IngestionService`) owns `async with conn.transaction():`.

### Key Concepts & Invariants

1. **Pipelined Batch Inserts (`cur.executemany()`):**

   * In `psycopg` 3, `executemany()` uses PostgreSQL pipeline mode internally—avoiding 200+ sequential network round-trips for large PDFs.
   * Because `db/pool.py` runs `register_vector_async`, Python `list[float]` converts directly to Postgres `vector(1024)`.
   * ParadeDB's `pg_search` BM25 index participates in standard Postgres transactions alongside `pgvector` HNSW, giving **all-or-nothing atomicity**.
2. **Re-Ingestion via `ON DELETE CASCADE`:**

   * When an updated PDF arrives (same `file_name`, new `file_hash`), `DELETE FROM documents WHERE file_name = %s` inside the transaction automatically wipes old `parent_chunks`, `child_chunks`, HNSW entries, and BM25 entries before inserting the new version.
3. **Order-Independent `supersedes` Lineage & Inclusive Dates:**

   * **Partial Override (`doc_type == "amendment"`):** `cloudhost_amendment_1_2026.pdf` sets `supersedes = "cloudhost_msa_2024"`, but leaves the base MSA **`active`** (only specific clauses like breach SLA and ACV are overridden).
   * **Full Replacement (`regulation`, `policy`, `sop`, `contract`):** `rbi_outsourcing_2025` (`valid_from = 2025-04-01`) flips `rbi_outsourcing_2023` to **`superseded`** and backfills its blank `valid_till`.
   * **Why `valid_from - 1 day` (Inclusive End Date):**
     * `rbi_outsourcing_2023` gets `valid_till = 2025-03-31`; `rbi_outsourcing_2025` starts `valid_from = 2025-04-01`.
     * Matches legal contract conventions (inclusive expiry dates) and prevents `BETWEEN` / point-in-time queries on `2025-04-01` from accidentally returning *both* versions.
   * **Out-of-Order Safety:** If RBI 2025 is ingested *before* RBI 2023, `find_superseding_replacement()` detects that an active replacement already exists and inserts RBI 2023 directly as `superseded` with `valid_till = 2025-03-31`.

---

## 3. Component 3B — Ingestion Orchestrator (`ingestion/service.py`)

### The 6-Step Execution Flow

Shared by both FastAPI (`POST /ingest`) and the batch CLI script:

1. **Validate & Stream SHA-256:** Constant-memory 1 MiB chunked hashing.
2. **Preflight DB Check (Short-Lived Connection):**
   * Same `file_name` + same `file_hash` → return `status="skipped"` in milliseconds (zero GPU usage).
   * Same `doc_id` on a *different* `file_name` → raise `DocumentConflictError` (`HTTP 409`).
   * Connection is returned to the pool immediately so slow GPU work never starves `GET /health` or search queries.
3. **Acquire Single `asyncio.Lock` (GPU Guard):**
   * Prevents concurrent requests from running Docling + Ollama simultaneously on 2 GB VRAM.
   * Defensive `await embeddings.unload()` before Docling starts.
   * **Stage 1 (Docling)** and **Stage 2 (Chunker)** run inside `asyncio.to_thread()` so FastAPI's event loop stays responsive; PyTorch CUDA cache is cleared in a `finally:` block.
   * **Stage 3 (Ollama)** embeds child chunks, with `finally: await embeddings.unload()` so even a failed job leaves VRAM clean.
4. **Release GPU Lock → Single Atomic ParadeDB Transaction:**
   * Never open a DB transaction during GPU work.
   * Re-checks existing state inside the transaction (closes race windows), cascade-deletes replacements, applies order-independent `supersedes`, and batch-inserts everything atomically.

---

## 4. Component 3C — FastAPI Route & Batch Loader (`api/ingest.py`, `scripts/ingest_corpus.py`)

### FastAPI `POST /ingest` Safeguards

* **Streaming Upload + Magic Bytes:** Reads `UploadFile` in 1 MiB chunks, verifies `%PDF-` in the first 1,024 bytes (catches renamed non-PDFs), enforces a 50 MB cap (`HTTP 413`), and computes SHA-256 in the same pass.
* **Path-Traversal Guard + Readable Checkpoints:** Rejects `/` or `\` in `metadata.file_name`, then saves to `Path(tmp_dir) / safe_name` inside `tempfile.TemporaryDirectory()`. Guarantees cleanup on crash *and* keeps Docling checkpoint filenames readable (`cloudhost_msa_2024_<hash>_v1.json`).
* **Single-Worker Uvicorn Rule:** Always run with 1 worker (`uvicorn ...` default). Multiple workers create separate `asyncio.Lock` instances per process, breaking the 2 GB VRAM guard.

### Batch CLI (`scripts/ingest_corpus.py`)

* Validates all `metadata_manifest.json` entries and PDF paths upfront via `--dry-run` (zero GPU/DB usage).
* Processes all 16 PDFs sequentially through the exact same `IngestionService`.

---

## 5. Debugging Lessons From Live Testing

| Error Seen                                                                   | Root Cause                                                                                                     | Fix                                                                                         |
| ---------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| `curl: (26) Failed to open/read local data...`                             | Client-side error: `curl` couldn't find the PDF at the given relative path (request never reached FastAPI).  | Locate exact file with `find . -iname "*cloudhost_amendment*"` and run from project root. |
| `422` `"type": "model_type"` `"Input should be a valid dictionary..."` | Calling `DocumentMetadata.model_validate(metadata_json)` on a raw JSON `str` from multipart `Form(...)`. | Use **`DocumentMetadata.model_validate_json(metadata_json)`**.                      |
| Trailing comma in JSON (`"supersedes": "DOC-MSA-001", }`)                  | Strict JSON forbids trailing commas (causes `json_invalid` `422`).                                         | Remove the trailing comma after the last key-value pair.                                    |

---

## 6. Quick FDE Interview Revision Questions

1. **Why not call Ollama inside `async with conn.transaction():`?** *Holding a Postgres transaction open for 10–30s of GPU work ties up connection pool slots (`max_size=10`), holds locks, and increases failure blast radius. Validate all chunks/vectors in memory first, then commit in milliseconds.*
2. **Why wrap `OllamaEmbeddings` instead of using it directly?** *To enforce sequential small batching (`8`), `num_ctx=2048` KV-cache capping, explicit `unload()` VRAM handoff with Docling, Qwen3 asymmetric query prefixing, and pre-DB `1024`-dim / finite / non-zero vector checks.*
3. **How does your ingestion pipeline handle out-of-order regulatory updates (e.g., RBI 2025 ingested before RBI 2023)?** *Both forward and reverse lineage checks run inside the transaction: `apply_forward_supersedes` flips older active docs when a newer full replacement arrives, and `find_superseding_replacement` inserts an older doc directly as `superseded` with `valid_till = valid_from - 1 day` if its replacement is already active.*
4. **Why do amendments keep the base MSA `active` while regulations flip older versions to `superseded`?** *Amendments only override specific clauses (e.g., breach SLA or ACV), so the base MSA's remaining clauses (governing law, termination) are still legally binding and must stay retrievable.*
