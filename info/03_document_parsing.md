# Database Pool, ParadeDB & Stage 1 PDF Parsing

This document summarizes the architecture decisions, troubleshooting fixes, and production engineering lessons from wiring the ParadeDB connection layer and building Stage 1 (Structure-Aware PDF Parsing) for the **ApexPay Enterprise Compliance Assistant**.

---

## 1. Alembic & ParadeDB Migration Fixes

- **Docker vs. Host DNS:** Service hostnames like `postgres` only resolve inside the Docker network. When running `uv run alembic upgrade head` from the host machine, set `POSTGRES_HOST=localhost`.
- **Extension dependency order:** ParadeDB's `pg_search` depends on `pgvector`. Always create `vector` before `pg_search` in migrations (or use `CREATE EXTENSION IF NOT EXISTS pg_search CASCADE;`).

---

## 2. Database Connection Layer (`psycopg_pool` + `pgvector`)

### Why Direct `psycopg` Over LangChain `PGVector`

In production RAG, teams typically drop `VectorStore` wrappers in favor of direct SQL/drivers (`psycopg` + `pgvector`) while keeping LangChain/LangGraph for LLM orchestration and embeddings:

- **Full ParadeDB power:** Run `pg_search` BM25, `pgvector` cosine similarity, RRF fusion, metadata pre-filtering (`vendor_name`, `status`, `valid_from`/`valid_till`), and `parent_chunks` joins in a single SQL round-trip.
- **Schema ownership:** Alembic remains the single source of truth for `documents`, `parent_chunks`, and `child_chunks`.
- **Debuggability:** Direct access to `EXPLAIN ANALYZE` and HNSW tuning (`hnsw.ef_search`, iterative scans).

### Production Pool Configuration (`db/pool.py` & `main.py`)

- **Deferred opening (`open=False`):** Prevents opening sockets at import time (avoids deprecation warnings and keeps unit tests isolated). Open explicitly in FastAPI `lifespan` with `await pool.open(wait=True, timeout=10.0)` so the app fails fast if ParadeDB is down.
- **Automatic `pgvector` registration:** Pass `configure=_configure_connection` calling `await register_vector_async(conn)` so every new physical connection natively handles `vector` columns.
- **Resilience & ergonomics:** Use `check=AsyncConnectionPool.check_connection` to transparently replace dead sockets after container restarts, and `kwargs={"row_factory": dict_row}` for clean Pydantic mapping.
- **Lifespan & `app.state`:** Attach the pool to `app.state.db_pool` instead of a module global for easy mocking in `pytest`, and expose a reusable `DBConn = Annotated[AsyncConnection[DictRow], Depends(get_db_conn)]` dependency.
- **Verification:** `GET /health` queries `pg_extension` to confirm both `vector` and `pg_search` are active.

### Key DB Gotchas

- **Never pass `DBConn` into FastAPI `BackgroundTasks`:** The request dependency returns the connection to the pool as soon as the HTTP response is sent. Pass `request.app.state.db_pool` instead.
- **Atomic multi-table writes:** Wrap `/ingest` inserts across `documents`, `parent_chunks`, and `child_chunks` inside `async with conn.transaction():`.

---

## 3. Stage 1: Structure-Aware PDF Parsing (Docling)

### Why Docling Over `pdfplumber`

- Synthetic contracts are clean for both, but real-world regulatory PDFs (RBI, DPDP Act, PCI-DSS) contain multi-column layouts and borderless tables where rule-based parsers silently corrupt reading order.
- Configuring Docling with `do_ocr=False` and `TableFormerMode.FAST` gives reliable Markdown tables and layout classification for born-digital PDFs without OCR overhead.

### Decoupled Canonical Schema (`ingestion/schemas.py`)

Stage 1 outputs parser-agnostic Pydantic models so Stage 2 (Chunker) has zero dependency on Docling:

- **`DocumentBlock`:** `block_index` (0-based reading-order position), `block_type` (`heading | paragraph | table | list_item`), `text`, `section_path` (heading breadcrumb), and `page_num` (1-indexed).
- **`ParsedDocument`:** `source_path`, `sha256` (raw file hash for idempotent `/ingest`), `page_count`, and `blocks`.

### Production Parsing Patterns (`ingestion/pdf_parser.py`)

- **Walk `doc.iterate_items()`, not `export_to_markdown()`:** Flattening to Markdown discards per-element page numbers (`item.prov[0].page_no`), which breaks page-level citations.
- **Heading stack (`section_path`):** Maintain a `(level, text)` stack to build breadcrumbs (e.g., `4. Security > 4.2 Breach Notification`) attached to every paragraph, list item, and table.
- **Noise filtering:** Drop `PAGE_HEADER`, `PAGE_FOOTER`, `FOOTNOTE`, and `PICTURE` labels so boilerplate never pollutes BM25 term frequencies.
- **Scanned-PDF guardrail:** Raise `EmptyOrScannedPDFError` (maps to HTTP `422`) if average extracted characters per page falls below `_MIN_CHARS_PER_PAGE`.
- **Async safety:** Instantiate `DoclingPDFParser` once at app startup (`app.state.pdf_parser`) and run `await asyncio.to_thread(parser.parse, path)` in FastAPI routes so CPU/GPU work doesn't block the event loop.

### Semantic Heading-Level Resolution (Regulatory PDFs)

- **The problem:** PDFs lack native HTML heading tags (`<h1>`/`<h2>`), so Docling defaults most `SectionHeaderItem` elements to `level = 1`—especially when chapters and sections share the same font size/style (as in the RBI Master Directions). This causes sections to pop `CHAPTER II` off `heading_stack` instead of nesting inside it.
- **The fix (`_infer_heading_level`):** Infer semantic depth from legal/regulatory numbering before updating `heading_stack`:
  - **Level 1 (Containers):** `Chapter`, `Part`, `Annex` / `Annexure`, `Appendix`, `Schedule`.
  - **Level 2 (Top-level sections):** `4. Governance`, `Section 4`, `Clause 4`, `Article 4`, `Para 4` (plus unnumbered subheadings when already inside a Level 1 container).
  - **Level 3 (Sub-sections):** `4.2 Risk Management`.
  - **Level 4 (Sub-clauses):** `4.2.1 Board Approval`.
- **Resulting breadcrumbs:** `CHAPTER II > 4. Governance Framework > 4.2 Outsourcing Policy > 4.2.1 Board Approval`, with `CHAPTER III` cleanly resetting the stack.
- **Cache invalidation:** Whenever parser logic changes (like adding `_infer_heading_level`), bump `PARSER_VERSION` (e.g., `"v1"` $\rightarrow$ `"v2"`) so stale flat checkpoints are never silently reused.

### Content-Addressed Checkpointing

- Cache `ParsedDocument` JSON to `data/parsed/{stem}_{sha256[:12]}_{PARSER_VERSION}.json` (gitignored).
- **Lazy-load `DocumentConverter`:** Cache hits return in ~5 ms and allocate **0 MB of VRAM**.
- **Atomic writes:** Write to a `.json.tmp` file and `.replace()` it so crashes never leave corrupted checkpoints.

---

## 4. Design Prep for Stage 2: Oversized Tables

For large tables (e.g., 100 rows / 3,000–5,000 tokens), naive text splitting creates headless rows and blurry embeddings. Stage 2 will handle `block_type == "table"` with **row-boundary splitting + header repetition**:

- **Small ($\le$ ~450 tokens):** Keep intact in one child chunk.
- **Medium (~450–1,200 tokens):** Keep intact in one parent chunk; split into ~350-token children along row boundaries, repeating the 2 Markdown header lines on every child.
- **Large ($>$ 1,200 tokens):** Split into ~1,200-token parents and ~350-token children along whole-row boundaries, repeating the 2 header lines on every split.