import httpx
import ollama
import pytest
from unittest.mock import AsyncMock

from enterprise_compliance_assistant.ingestion.embeddings import (
    EmbeddingClient,
    EmbeddingError,
)
from enterprise_compliance_assistant.core.config import embedding_settings


@pytest.fixture
def embedding_client():
    return EmbeddingClient(
        model=embedding_settings.EMBEDDING_MODEL,
        base_url=embedding_settings.BASE_URL,
        expected_dimensions=embedding_settings.EMBEDDING_DIMENSIONS,
        num_ctx=embedding_settings.EMBEDDING_NUM_CTX,
        batch_size=embedding_settings.EMBEDDING_BATCH_SIZE,
        timeout_s=embedding_settings.EMBEDDING_TIMEOUT_S,
        keep_alive_s=embedding_settings.EMBEDDING_KEEP_ALIVE_S,
    )


@pytest.mark.asyncio
async def test_validate_vectors_accepts_valid_batch(
    embedding_client: EmbeddingClient,
):
    # Happy path: matching count, 1024 dims, finite values, non-zero norm
    valid_vectors = [[0.01] * 1024, [0.02] * 1024]
    await embedding_client._validate_vectors(vectors=valid_vectors, expected_count=2)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("vectors", "expected_count", "error_pattern"),
    [
        # Count mismatch: sent 2 chunks, Ollama returned only 1 vector
        pytest.param(
            [[0.01] * 1024],
            2,
            "Embedding count mismatch",
            id="count_mismatch",
        ),
        # Dimension mismatch: e.g., wrong model (768-dim) instead of qwen3 (1024-dim)
        pytest.param(
            [[0.01] * 768],
            1,
            r"Vector at index .*dimensions",
            id="wrong_dimensions",
        ),
        # Non-finite values (NaN / Inf) corrupt pgvector HNSW indexes
        pytest.param(
            [[float("nan")] + [0.01] * 1023],
            1,
            "non-finite value",
            id="nan_value",
        ),
        pytest.param(
            [[float("inf")] + [0.01] * 1023],
            1,
            "non-finite value",
            id="inf_value",
        ),
        # All-zero vector causes division-by-zero (NaN) in cosine distance
        pytest.param(
            [[0.0] * 1024],
            1,
            r"all zeros \(undefined cosine distance\)",
            id="all_zero_vector",
        ),
    ],
)
async def test_validate_vectors_rejects_invalid_batches(
    embedding_client: EmbeddingClient,
    vectors: list[list[float]],
    expected_count: int,
    error_pattern: str,
):
    with pytest.raises(EmbeddingError, match=error_pattern):
        await embedding_client._validate_vectors(
            vectors=vectors,
            expected_count=expected_count,
        )


@pytest.mark.asyncio
async def test_embed_documents_retries_on_transient_errors(
    monkeypatch: pytest.MonkeyPatch,
):

    # Sample input chunk
    sample_texts = [
        "CloudHost shall notify ApexPay within 24 hours of a security breach."
    ]
    expected_vectors = [[0.01] * 1024]

    sample_texts = [
        "CloudHost shall notify ApexPay within 24 hours of a security breach."
    ]
    expected_vectors = [[0.01] * 1024]

    # 1. Build a fake backend whose aembed_documents() fails twice, then succeeds
    mock_backend = AsyncMock()
    mock_backend.aembed_documents = AsyncMock(
        side_effect=[
            httpx.ConnectError("Connection refused"),
            ollama.ResponseError("Ollama overloaded", status_code=503),
            expected_vectors,
        ]
    )

    # 2. Replace asyncio.sleep with an instant AsyncMock so backoff doesn't stall pytest
    mock_sleep = AsyncMock()
    monkeypatch.setattr(
        "enterprise_compliance_assistant.ingestion.embeddings.asyncio.sleep",
        mock_sleep,
    )

    # 3. Inject mock_backend directly via __init__ (no real Ollama connection created)
    client = EmbeddingClient(backend=mock_backend, max_retries=3)

    # 4. Run the public method (this exercises retry loop + _validate_vectors together)
    result = await client.embed_documents(sample_texts)

    # Final output matches the vectors returned on the successful 3rd attempt
    assert result == expected_vectors

    # Backend was called 3 times total (2 transient failures + 1 success)
    assert mock_backend.aembed_documents.await_count == 3

    # Backoff sleep only runs BETWEEN failed attempts (after attempt 1 and 2, not after success)
    assert mock_sleep.await_count == 2

@pytest.mark.asyncio
async def test_embed_documents_fail_fast_mode_on_permanent_errors(
    monkeypatch: pytest.MonkeyPatch
):
    # Sample input chunk
    sample_texts = [
        "CloudHost shall notify ApexPay within 24 hours of a security breach."
    ]

    mock_backend = AsyncMock()
    mock_backend.aembed_documents = AsyncMock(
        side_effect = [
            ollama.ResponseError("Model not found!", status_code=404),
            ollama.ResponseError("Undefined vector type", status_code=400)
        ]
    )

    mock_sleep = AsyncMock()
    monkeypatch.setattr(
        "enterprise_compliance_assistant.ingestion.embeddings.asyncio.sleep",
        mock_sleep
    )

    client = EmbeddingClient(max_retries=3, backend=mock_backend)

    with pytest.raises(EmbeddingError, match=r"HTTP 404"):
        await client.embed_documents(sample_texts)

    # Permanent 4xx error must fail immediately without retrying
    assert mock_backend.aembed_documents.await_count == 1