"""Provider-agnostic embedding client wrapping LangChain's Embeddings interface.

Default backend is local Ollama (`qwen3-embedding:0.6b`, 1,024 dims) tuned for
2 GB VRAM hardware (NVIDIA MX350):
- Caps `num_ctx` (default 2,048) to prevent 32K KV-cache VRAM bloat.
- Processes document chunks in small sequential batches (never concurrent) so
  large regulatory PDFs (e.g., RBI 2025, PCI-DSS) do not spike VRAM or time out.
- Applies Qwen3's asymmetric `Instruct: ... / Query: ...` format to search
  queries while keeping ingested document chunks unprefixed.
- Validates vector count, dimensionality, finiteness, and non-zero norm BEFORE
  any ParadeDB transaction is opened.
- Exposes `unload()` so Component 3 can evict the embedding model from VRAM
  before Docling starts parsing the next PDF.
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Sequence

import httpx
import ollama
from langchain_ollama.embeddings import OllamaEmbeddings
from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)

# Default Qwen3 retrieval instruction used at query time.
# Documents are embedded WITHOUT this prefix; queries are embedded WITH it.

DEFAULT_QUERY_INSTRUCTION = (
    "Given a regulatory compliance or vendor contract query, retrieve relevant "
    "contract clauses, amendments, policies, SOPs, or regulatory passages."
)


class EmbeddingError(RuntimeError):
    """Base error for embedding generation or validation failures."""


class EmbeddingDimensionError(EmbeddingError):
    """Raised when the backend returns vectors whose length != expected_dimensions."""


class EmbeddingClient:
    """Thin wrapper around any Langchain `Embeddings` backend.

    Accepts an injected `backend` for provider swaps and offline unit tests.
    Otherwise constructs Ollama Embeddings with MX350-safe defaults"""

    def __init__(
        self,
        *,
        model: str = "qwen3-embedding:0.6b",
        base_url: str = "http://localhost:11434",
        expected_dimensions: int = 1024,
        num_ctx: int = 2048,
        batch_size: int = 8,
        keep_alive_s: int = 300,
        timeout_s: float = 60.0,
        max_retries: int = 3,
        query_instruction: str = DEFAULT_QUERY_INSTRUCTION,
        backend: Embeddings | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        if expected_dimensions < 1:
            raise ValueError(
                f"expected_dimensions must be >= 1, got {expected_dimensions}"
            )

        self._model = model
        self._base_url = base_url
        self._expected_dimensions = expected_dimensions
        self._batch_size = batch_size
        self._max_retries = max_retries
        self._query_instruction = query_instruction

        if backend is not None:
            # Injected backend (unit test double or non-Ollama cloud provider).
            self._backend = backend
            self._is_ollama_backend = isinstance(backend, OllamaEmbeddings)

        else:
            # Timeout is passed through to the underlying httpx client;
            # cold-loading a 640 MB model into a 2GB GPU can take 5-15s on first call.
            self._backend = OllamaEmbeddings(
                model=self._model,
                base_url=self._base_url,
                num_ctx=num_ctx,
                keep_alive=keep_alive_s,
                client_kwargs={"timeout": timeout_s},
            )
            self._is_ollama_backend = True

    @property
    def expected_dimensions(self) -> int:
        return self._expected_dimensions

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed prefixed ChildChunk texts in sequential, VRAM-safe batches.

        Returns one validated float vector per input text, preserving order."""

        # Reject blank inputs early-embedding empty text produces noisy vectors
        # and usually signals an upstream chunking bug.
        for idx, text in enumerate(texts):
            if not text or not text.strip():
                raise ValueError(
                    f"Document text at index {idx} is empty or whitespace."
                )

        all_vectors: list[list[float]] = []
        total_batches = math.ceil(len(texts) / self._batch_size)

        # Intentionally sequential (NOT asyncio.gather): concurrent batches on
        # a 2 GB queue inside ollama, spike VRAM, and cause read timeouts.
        for batch_idx, start in enumerate(
            range(0, len(texts), self._batch_size), start=1
        ):
            batch = list(texts[start : start + self._batch_size])
            logger.info(
                "Embedding batch %d (total %d) (%d chunks) with model=%s",
                batch_idx,
                total_batches,
                len(batch),
                self._model,
            )
            vectors = await self._embed_batch_with_retry(batch)
            await self._validate_vectors(vectors, expected_count=len(batch))
            all_vectors.extend(vectors)

        return all_vectors

    async def embed_query(
        self,
        query: str,
    ) -> list[float]:
        """Embed a user search query"""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Query text must not be empty or whitespace")

        embedded_query = await self._embed_batch_with_retry(["Query: " + cleaned])
        await self._validate_vectors(embedded_query, expected_count=1)
        return embedded_query[0]

    async def unload(self) -> None:
        """Evict the Ollama embedding model from VRAM immediately (`keep_alive=0`).

        Call this between PDFs during Week 1 batch ingestion so Ollama releases
        VRAM before Docling loads its CUDA layout/table models on the MX350.
        No-op for non-Ollama backends (e.g., OpenAI or test doubles).
        """
        if not self._is_ollama_backend:
            return

        try:
            # Ollama treats `keep_alive=0` with empty input as an explicit unload
            # command without computing an embedding.
            client = ollama.AsyncClient(host=self._base_url)
            await client.embed(model=self._model, input="", keep_alive=0)
            logger.info("Unloaded Ollama model '%s' from VRAM", self._model)
        except Exception as exc:  # noqa: BLE001
            # Unload is best-effort; log loudly so VRAM issues stay diagnosable
            # without crashing an otherwise successful ingestion run.
            logger.warning(
                "Failed to unload Ollama model '%s' (continuing): %s",
                self._model,
                exc,
            )

    async def _embed_batch_with_retry(self, batch: list[str]) -> list[list[float]]:
        """Call underlying Langchain backend with backoff on transient errors.

        Retries ONLY transient transport errors and HTTP 5xx responses.
        4xx errors fail fast."""

        last_exc: Exception | None = None

        for attempt in range(1, self._max_retries + 1):
            try:
                return await self._backend.aembed_documents(batch)
            except ollama.ResponseError as exc:
                # 4xx is a permanent client/config error (e.g., missing model)
                if exc.status_code < 500:
                    raise EmbeddingError(
                        f"Ollama rejected embedding request (HTTP {exc.status_code}): f{exc.error}"
                    ) from exc
                last_exc = exc
            except (
                httpx.ConnectError,
                httpx.TimeoutException,
                httpx.RemoteProtocolError,
            ) as exc:
                last_exc = exc
            except Exception as exc:
                raise EmbeddingError(
                    f"Unexpected embedding backend error: {exc}"
                ) from exc

            if attempt < self._max_retries:
                backoff_s = 2 ** (attempt - 1)  # 1s -> 2s -> 4s
                logger.warning(
                    "Transient embedding error (attempt %d%d), retrying in %d: %s",
                    attempt,
                    self._max_retries,
                    backoff_s,
                    last_exc,
                )
                await asyncio.sleep(backoff_s)

            raise EmbeddingError(
                f"Embedding failed after {self._max_retries} attempts: {last_exc}"
            ) from last_exc

    async def _validate_vectors(
        self,
        vectors: list[list[float]],
        *,
        expected_count: int,
    ) -> None:
        """Enforce ParadeDB `vector(1024)` + HNSW cosine invariants before DB write."""
        if len(vectors) != expected_count:
            raise EmbeddingError(
                f"Embedding count mismatch: sent {expected_count} texts. "
                f"recieved {len(vectors)} vectors"
            )

        for idx, vec in enumerate(vectors):
            if len(vec) != self._expected_dimensions:
                raise EmbeddingDimensionError(
                    f"Vector at index {idx} has {len(vec)} dimensions; "
                    f"expected {self._expected_dimensions} for Postgres vector({self._expected_dimensions})"
                )

            # A single NaN/Inf or all-zero vector corrupts cosine distance in pgvector HNSW.
            norm_sq = 0.0
            for val in vec:
                if not math.isfinite(val):
                    raise EmbeddingError(
                        f"Vector at index {idx} contains non-finite value: {val}"
                    )
                norm_sq += val * val

            if norm_sq == 0.0:
                raise EmbeddingError(
                    f"Vector at index {idx} is all zeros (undefined cosine distance)"
                )

    async def unload(self) -> None:
        """Evict the Ollama embedding model from VRAM immediately (`keep_alive=0`).

        Call this between PDFs during Week 1 batch ingestion so Ollama releases
        VRAM before Docling loads its CUDA layout/table models on the MX350.
        No-op for non-Ollama backends (e.g., OpenAI or test doubles).
        """
        if not self._is_ollama_backend:
            return

        try:
            # Ollama treats `keep_alive=0` with empty input as an explicit unload
            # command without computing an embedding.
            client = ollama.AsyncClient(host=self._base_url)
            await client.embed(model=self._model, input="", keep_alive=0)
            logger.info("Unloaded Ollama model '%s' from VRAM", self._model)
        except Exception as exc:  # noqa: BLE001
            # Unload is best-effort; log loudly so VRAM issues stay diagnosable
            # without crashing an otherwise successful ingestion run.
            logger.warning(
                "Failed to unload Ollama model '%s' (continuing): %s",
                self._model,
                exc,
            )
