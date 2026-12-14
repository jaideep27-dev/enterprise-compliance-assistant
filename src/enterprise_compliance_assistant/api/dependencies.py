from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Request
from psycopg import AsyncConnection
from psycopg.rows import DictRow
from psycopg_pool import AsyncConnectionPool


async def get_db_conn(request: Request) -> AsyncIterator[AsyncConnection[DictRow]]:
    """FastAPI dependency that borrows a connection for one request"""
    pool: AsyncConnectionPool[AsyncConnection[DictRow]] = request.app.state.db_pool
    async with pool.connection() as conn:
        yield conn


DBConn = Annotated[AsyncConnection[DictRow], Depends(get_db_conn)]
