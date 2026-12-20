from fastapi import FastAPI, HTTPException, status
from contextlib import asynccontextmanager

from enterprise_compliance_assistant.api.models.health import HealthResponse
from enterprise_compliance_assistant.db.pool import create_db_pool
from enterprise_compliance_assistant.api.dependencies import DBConn
from enterprise_compliance_assistant.ingestion.chunker import ParentChildChunker
from enterprise_compliance_assistant.ingestion.embeddings import EmbeddingClient
from enterprise_compliance_assistant.ingestion.pdf_parser import DoclingPDFParser
from enterprise_compliance_assistant.ingestion.service import IngestionService
from enterprise_compliance_assistant.db.repositories import DocumentRepository
from enterprise_compliance_assistant.core.config import (
    chunking_settings,
    embedding_settings,
)
from enterprise_compliance_assistant.api.v1.ingest import router as ingest_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    pool = create_db_pool()
    await pool.open(wait=True, timeout=10.0)
    app.state.db_pool = pool

    embedding_client = EmbeddingClient(
        model=embedding_settings.EMBEDDING_MODEL,
        base_url=embedding_settings.BASE_URL,
        num_ctx=embedding_settings.EMBEDDING_NUM_CTX,
        batch_size=embedding_settings.EMBEDDING_BATCH_SIZE,
        keep_alive_s=embedding_settings.EMBEDDING_KEEP_ALIVE_S,
        timeout_s=embedding_settings.EMBEDDING_TIMEOUT_S,
    )
    app.state.embedding_client = embedding_client

    app.state.ingestion_service = IngestionService(
        pool=app.state.db_pool,
        repository=DocumentRepository(),
        parser=DoclingPDFParser(),
        chunker=ParentChildChunker(config=chunking_settings),
        embeddings=app.state.embedding_client,
        unload_after_embed=True,
    )
    try:
        yield
    finally:
        await pool.close()


app = FastAPI(title="Enterprise Compliance Assistant", lifespan=lifespan)

app.include_router(ingest_router)


@app.get("/health", response_model=HealthResponse)
async def health_check(conn: DBConn) -> HealthResponse:
    async with conn.cursor() as cur:
        await cur.execute("""
            SELECT extname
            FROM pg_extension
            WHERE extname IN ('vector', 'pg_search')
            ORDER BY extname;
            """)

        rows = await cur.fetchall()

    extensions = [row["extname"] for row in rows]
    extensions = set(extensions)
    if "vector" not in extensions or "pg_search" not in extensions:
        raise HTTPException(
            detail=f"Missing required extensions. Found {extensions}",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )

    return HealthResponse(status="ok", database="connected", extensions=extensions)
