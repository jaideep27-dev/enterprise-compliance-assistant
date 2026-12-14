from fastapi import FastAPI, HTTPException, status
from contextlib import asynccontextmanager

from enterprise_compliance_assistant.api.models.health import HealthResponse
from enterprise_compliance_assistant.db.pool import create_db_pool
from enterprise_compliance_assistant.api.dependencies import DBConn


@asynccontextmanager
async def lifespan(app: FastAPI):
    pool = create_db_pool()
    await pool.open(wait=True, timeout=10.0)
    app.state.db_pool = pool
    try:
        yield
    finally:
        await pool.close()


app = FastAPI(title="Enterprise Compliance Assistant", lifespan=lifespan)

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

    extensions = [row['extname'] for row in rows]
    extensions = set(extensions)
    if "vector" not in extensions or "pg_search" not in extensions:
        raise HTTPException(
            detail=f"Missing required extensions. Found {extensions}",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE
        )

    return HealthResponse(
        status="ok",
        database="connected",
        extensions=extensions
    )