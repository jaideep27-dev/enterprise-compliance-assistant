from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Request
from langchain_ollama import OllamaEmbeddings
from psycopg import AsyncConnection
from psycopg.rows import DictRow
from psycopg_pool import AsyncConnectionPool

from langchain_core.embeddings import Embeddings

from enterprise_compliance_assistant.db.repositories import DocumentRepository
from enterprise_compliance_assistant.ingestion.chunker import ParentChildChunker
from enterprise_compliance_assistant.ingestion.embeddings import EmbeddingClient
from enterprise_compliance_assistant.ingestion.pdf_parser import DoclingPDFParser
from enterprise_compliance_assistant.ingestion.service import IngestionService
from enterprise_compliance_assistant.core.config import (
    chunking_settings,
    embedding_settings,
)


async def get_db_conn(request: Request) -> AsyncIterator[AsyncConnection[DictRow]]:
    """FastAPI dependency that borrows a connection for one request"""
    pool: AsyncConnectionPool[AsyncConnection[DictRow]] = request.app.state.db_pool
    async with pool.connection() as conn:
        yield conn


def get_document_repository() -> DocumentRepository:
    return DocumentRepository()


def get_pdf_parser() -> DoclingPDFParser:
    return DoclingPDFParser(num_threads=4, cache_dir="")


def get_chunker_service() -> ParentChildChunker:
    return ParentChildChunker(config=chunking_settings)


def get_embedding_model() -> Embeddings:
    return OllamaEmbeddings(
        model=embedding_settings.EMBEDDING_MODEL,
        dimensions=embedding_settings.EMBEDDING_DIMENSIONS,
    )


EmbeddingModelDep = Annotated[Embeddings, Depends(get_embedding_model)]
DBConn = Annotated[AsyncConnection[DictRow], Depends(get_db_conn)]
DocumentRepositoryDep = Annotated[DocumentRepository, Depends(get_document_repository)]
PDFParserDep = Annotated[DoclingPDFParser, Depends(get_pdf_parser)]
ChunkerDep = Annotated[ParentChildChunker, Depends(get_chunker_service)]


def get_embedding_client(embedding_model: EmbeddingModelDep) -> EmbeddingClient:
    return EmbeddingClient(
        backend=embedding_model,
        model=embedding_settings.EMBEDDING_MODEL,
        base_url=embedding_settings.BASE_URL,
        num_ctx=embedding_settings.EMBEDDING_NUM_CTX,
        batch_size=embedding_settings.EMBEDDING_BATCH_SIZE,
        keep_alive_s=embedding_settings.EMBEDDING_KEEP_ALIVE_S,
        timeout_s=embedding_settings.EMBEDDING_TIMEOUT_S,
    )

EmbeddingClientDep = Annotated[EmbeddingClient, Depends(get_embedding_client)]

def get_ingestion_service(request: Request) -> IngestionService:
    return request.app.state.ingestion_service

IngestionServiceDep = Annotated[IngestionService, Depends(get_ingestion_service)]