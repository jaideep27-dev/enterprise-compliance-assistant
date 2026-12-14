from typing import Any
from pgvector.psycopg import register_vector_async
from psycopg.rows import DictRow, dict_row
from psycopg import AsyncConnection
from psycopg_pool import AsyncConnectionPool

from enterprise_compliance_assistant.core.config import database_settings

async def _configure_connection(conn: AsyncConnectionPool[Any]) -> None:
    """Register pgvector adapters on every new physical DB connection"""
    await register_vector_async(conn)

def create_db_pool() -> AsyncConnectionPool[AsyncConnection[DictRow]]:
    """Create the async connection pool without opening connections yet."""
    return AsyncConnectionPool(
        conninfo=database_settings.POSTGRES_URL.replace("postgresql+psycopg://", "postgresql://"),
        min_size=2,
        max_size=10,
        timeout=10.0,
        open=False,
        configure=_configure_connection,
        check=AsyncConnectionPool.check_connection,
        kwargs={"row_factory": dict_row}
    )


