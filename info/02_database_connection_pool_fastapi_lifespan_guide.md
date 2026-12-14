# Database Connection Pool & FastAPI Lifespan Guide

This document explains how `enterprise_compliance_assistant` manages PostgreSQL/ParadeDB connections using `psycopg_pool`, registers `pgvector` adapters automatically, and ties the pool lifecycle to FastAPI.

---

## 1. Why Direct `psycopg_pool` + `pgvector`?

In production RAG systems, querying PostgreSQL directly through a connection pool (rather than a high-level vectorstore wrapper) gives you:
* **Full ParadeDB support:** Run `pg_search` BM25, `pgvector` cosine similarity, RRF fusion, metadata pre-filtering, and `parent_chunks` joins in a single SQL round-trip.
* **Schema ownership:** Alembic remains the single source of truth for `documents`, `parent_chunks`, and `child_chunks`.
* **Debuggability:** Easy `EXPLAIN ANALYZE` profiling and HNSW parameter tuning (`hnsw.ef_search`, iterative scans).

---

## 2. Installation

`psycopg[binary]` does not bundle the connection pool. Install it separately:

```bash
uv add psycopg-pool
```

---

## 3. Connection Pool & Dependency (`src/enterprise_compliance_assistant/db/pool.py`)

```python
from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import Depends, Request
from pgvector.psycopg import register_vector_async
from psycopg import AsyncConnection
from psycopg.rows import DictRow, dict_row
from psycopg_pool import AsyncConnectionPool

from enterprise_compliance_assistant.config import settings


async def _configure_connection(conn: AsyncConnection[Any]) -> None:
    """Register pgvector adapters on every new physical DB connection."""
    await register_vector_async(conn)


def create_db_pool() -> AsyncConnectionPool[AsyncConnection[DictRow]]:
    """Create the async connection pool without opening connections yet."""
    return AsyncConnectionPool(
        conninfo=settings.db_url,
        min_size=2,
        max_size=10,
        timeout=10.0,
        open=False,
        configure=_configure_connection,
        check=AsyncConnectionPool.check_connection,
        kwargs={"row_factory": dict_row},
    )


async def get_db_conn(
    request: Request,
) -> AsyncIterator[AsyncConnection[DictRow]]:
    """FastAPI dependency that borrows a connection for one request."""
    pool: AsyncConnectionPool[AsyncConnection[DictRow]] = request.app.state.db_pool
    async with pool.connection() as conn:
        yield conn


DBConn = Annotated[AsyncConnection[DictRow], Depends(get_db_conn)]
```

### Line-by-Line Breakdown

* **`_configure_connection` / `configure=`:** Runs once whenever the pool creates a *new* physical TCP connection to ParadeDB. Calling `register_vector_async(conn)` teaches `psycopg` how to serialize Python lists / NumPy arrays into Postgres `vector` columns and decode them back—eliminating the need to register adapters per query.
* **`conninfo=settings.db_url`:** Uses the standard `postgresql://` connection string (unlike Alembic/SQLAlchemy, `psycopg` does not use the `+psycopg` dialect prefix).
* **`min_size=2, max_size=10`:** Keeps 2 warm connections ready to avoid cold-start handshake latency while capping concurrent connections at 10 so traffic spikes cannot exhaust Postgres `max_connections`.
* **`timeout=10.0`:** If all 10 connections are in use, a waiting request times out after 10 seconds with `PoolTimeout` rather than hanging indefinitely.
* **`open=False`:** Prevents the pool from opening sockets or spawning background tasks at module import time. This avoids deprecation warnings in `psycopg_pool` 3.2+ and prevents unit tests from failing when importing the app without a live database.
* **`check=AsyncConnectionPool.check_connection`:** Performs a lightweight liveness check before handing a connection to a route. If the `apexpay_postgres` container restarts, stale sockets are transparently discarded and replaced.
* **`kwargs={"row_factory": dict_row}`:** Configures every connection in the pool to return query rows as dictionaries (`{"id": ..., "content": ...}`) instead of positional tuples, making Pydantic model mapping clean.
* **`async with pool.connection() as conn:`:** Checks out a connection for the request, yields it to the route, and automatically **commits** on success, **rolls back** on an unhandled exception, and returns the connection to the pool when the request completes.
* **`DBConn = Annotated[...]`:** A reusable dependency alias so route handlers can simply declare `conn: DBConn` instead of repeating `Depends(get_db_conn)`.

---

## 4. FastAPI Lifespan & Health Check (`src/enterprise_compliance_assistant/main.py`)

```python
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel

from enterprise_compliance_assistant.db.pool import DBConn, create_db_pool


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    pool = create_db_pool()
    await pool.open(wait=True, timeout=10.0)
    app.state.db_pool = pool
    try:
        yield
    finally:
        await pool.close()


app = FastAPI(
    title="Enterprise Compliance Assistant",
    lifespan=lifespan,
)


class HealthResponse(BaseModel):
    status: str
    database: str
    extensions: list[str]


@app.get("/health", response_model=HealthResponse)
async def health_check(conn: DBConn) -> HealthResponse:
    async with conn.cursor() as cur:
        await cur.execute(
            """
            SELECT extname
            FROM pg_extension
            WHERE extname IN ('vector', 'pg_search')
            ORDER BY extname;
            """
        )
        rows = await cur.fetchall()

    extensions = [row["extname"] for row in rows]
    if set(extensions) != {"vector", "pg_search"}:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Missing required extensions. Found: {extensions}",
        )

    return HealthResponse(
        status="ok",
        database="connected",
        extensions=extensions,
    )
```

### Line-by-Line Breakdown

* **`lifespan(app)`:** FastAPI's context manager for startup and shutdown logic. Code before `yield` runs once at server boot; code inside `finally` runs on graceful shutdown to close all pooled connections cleanly.
* **`await pool.open(wait=True, timeout=10.0)`:** Opens the pool and blocks startup until `min_size` connections are established. If ParadeDB is unreachable or `.env` credentials are wrong, the app fails fast on startup.
* **`app.state.db_pool = pool`:** Stores the pool on the FastAPI app instance instead of a module-level global, making it easy to swap in a test pool during `pytest` runs.
* **`GET /health`:** Verifies three things in one request: the pool is active, `dict_row` is working (`row["extname"]`), and both `pg_search` and `vector` extensions are installed in ParadeDB.

---

## 5. Production Gotchas

* **Do not pass `conn: DBConn` into `BackgroundTasks`:** FastAPI tears down request dependencies (returning `conn` to the pool) as soon as the HTTP response is sent. If a background task needs database access, pass `request.app.state.db_pool` and acquire a fresh connection with `async with pool.connection() as conn:` inside the task.
* **Explicit transactions for multi-table writes:** For endpoints like `/ingest` that insert into `documents`, `parent_chunks`, and `child_chunks`, wrap the inserts in `async with conn.transaction():` so any failure rolls back the entire document atomically.

---

## 6. Verification

Start the server:
```bash
uv run uvicorn enterprise_compliance_assistant.main:app --reload
```

Check the health endpoint:
```bash
curl http://127.0.0.1:8000/health
```

Expected output:
```json
{"status":"ok","database":"connected","extensions":["pg_search","vector"]}
```