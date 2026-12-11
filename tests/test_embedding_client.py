import asyncio
from types import SimpleNamespace
from contextlib import asynccontextmanager

import pytest

from app.services.embedding_client import (
    EmbeddingClient,
    EmbeddingTextTooLargeError,
    GeminiRateLimitError,
    _GeminiRequestLimiter,
    _estimate_gemini_tokens,
    GEMINI_REQUEST_TOKEN_BUDGET,
)


class DummyEmb:
    def __init__(self, dim=4):
        self.dim = dim

    def embed_documents(self, texts):
        # deterministic embedding for tests
        return [[float(len(t) + i % 4) for _ in range(self.dim)] for i, t in enumerate(texts)]


def test_embed_batch_with_cache_and_provider(monkeypatch):
    async def _run():
        client = EmbeddingClient()

        # patch internal embeddings to our dummy
        client._embeddings = DummyEmb(dim=3)
        client.settings.vector_dimension = 3
        cache_namespace = (
            f"{client.settings.embedding_provider.value}:"
            f"{client.settings.embedding_model}:"
            f"{client.settings.vector_dimension}"
        )

        # patch cache_service to simulate cache hit for first item and miss for others
        called_get = {}

        import hashlib

        cached_key = f"emb:{cache_namespace}:{hashlib.sha256('cached-abc'.encode()).hexdigest()}"

        async def fake_get(key):
            if key == cached_key:
                return [1.0, 2.0, 3.0]
            return None

        async def fake_set(key, value):
            called_get[key] = value

        provider_calls = []
        original_call_provider = client._call_provider

        async def tracked_call_provider(texts):
            provider_calls.extend(texts)
            return await original_call_provider(texts)

        monkeypatch.setattr(client, "_call_provider", tracked_call_provider)

        from app.services.cache import cache_service as _cache
        monkeypatch.setattr(_cache, "get_embedding_cache", fake_get)
        monkeypatch.setattr(_cache, "set_embedding_cache", fake_set)
        # Also ensure the embedding_client module reference is patched
        monkeypatch.setattr("app.services.embedding_client.cache_service.get_embedding_cache", fake_get)
        monkeypatch.setattr("app.services.embedding_client.cache_service.set_embedding_cache", fake_set)

        texts = ["cached-abc", "one", "two"]

        embeddings = await client.embed_batch(texts)

        assert len(embeddings) == 3
        assert all(len(vector) == 3 for vector in embeddings)
        # first one came from cache
        assert embeddings[0] == [1.0, 2.0, 3.0]
        # others come from provider and subsequently cached
        assert provider_calls == ["one", "two"]
        expected_cached_keys = {
            f"emb:{cache_namespace}:{hashlib.sha256(text.encode()).hexdigest()}"
            for text in ("one", "two")
        }
        assert set(called_get) == expected_cached_keys

    asyncio.run(_run())


@pytest.mark.asyncio
async def test_embedding_provider_failure_raises_without_zero_vectors(monkeypatch):
    client = EmbeddingClient()
    client.settings.vector_dimension = 4
    client.settings.embedding_max_retries = 0
    client._embeddings = DummyEmb(dim=4)

    async def cache_miss(_key):
        return None

    async def cache_set(_key, _value):
        return None

    async def provider_failure(_texts):
        raise OSError("provider unavailable")

    monkeypatch.setattr("app.services.embedding_client.cache_service.get_embedding_cache", cache_miss)
    monkeypatch.setattr("app.services.embedding_client.cache_service.set_embedding_cache", cache_set)
    monkeypatch.setattr(client, "_call_provider", provider_failure)

    with pytest.raises(RuntimeError, match="Embedding provider failed after retries"):
        await client.embed_batch(["source text"])


@pytest.mark.asyncio
async def test_embedding_dimension_mismatch_is_not_cached_or_returned(monkeypatch):
    client = EmbeddingClient()
    client.settings.vector_dimension = 4
    client.settings.embedding_max_retries = 0
    cached = []

    async def cache_miss(_key):
        return None

    async def cache_set(_key, _value):
        cached.append(_value)

    async def wrong_dimension(_texts):
        return [[0.0, 0.0, 0.0]]

    monkeypatch.setattr("app.services.embedding_client.cache_service.get_embedding_cache", cache_miss)
    monkeypatch.setattr("app.services.embedding_client.cache_service.set_embedding_cache", cache_set)
    monkeypatch.setattr(client, "_call_provider", wrong_dimension)

    with pytest.raises(RuntimeError, match="Embedding provider failed after retries") as exc_info:
        await client.embed_batch(["source text"])

    assert isinstance(exc_info.value.__cause__, ValueError)
    assert cached == []


def _mock_embedding_cache(monkeypatch):
    async def cache_miss(_key):
        return None

    async def cache_set(_key, _value):
        return None

    monkeypatch.setattr("app.services.embedding_client.cache_service.get_embedding_cache", cache_miss)
    monkeypatch.setattr("app.services.embedding_client.cache_service.set_embedding_cache", cache_set)


class RecordingGeminiLimiter:
    def __init__(self):
        self.token_reservations = []

    @asynccontextmanager
    async def request(self, estimated_tokens):
        self.token_reservations.append(estimated_tokens)
        yield


@pytest.mark.asyncio
async def test_gemini_429_honors_google_retry_delay(monkeypatch):
    client = EmbeddingClient()
    client.settings.vector_dimension = 4
    client.settings.embedding_max_retries = 1
    client._embeddings = DummyEmb(dim=4)
    _mock_embedding_cache(monkeypatch)
    limiter = RecordingGeminiLimiter()
    monkeypatch.setattr("app.services.embedding_client._gemini_request_limiter", limiter)
    delays = []

    async def fake_sleep(delay):
        delays.append(delay)

    monkeypatch.setattr("app.services.embedding_client.asyncio.sleep", fake_sleep)
    calls = 0

    async def rate_limit_once(_texts):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("RESOURCE_EXHAUSTED retry_delay { seconds: 52 nanos: 1000000 }")
        return [[1.0] * 4]

    monkeypatch.setattr(client, "_call_provider", rate_limit_once)
    assert await client.embed_batch(["text"]) == [[1.0] * 4]
    assert calls == 2
    assert 52.001 in delays
    assert limiter.token_reservations == [
        _estimate_gemini_tokens("text"),
        _estimate_gemini_tokens("text"),
    ]


@pytest.mark.asyncio
async def test_gemini_429_honors_retry_after_header(monkeypatch):
    client = EmbeddingClient()
    client.settings.vector_dimension = 4
    client.settings.embedding_max_retries = 1
    _mock_embedding_cache(monkeypatch)
    monkeypatch.setattr("app.services.embedding_client._gemini_request_limiter", _GeminiRequestLimiter())
    delays = []

    async def fake_sleep(delay):
        delays.append(delay)

    monkeypatch.setattr("app.services.embedding_client.asyncio.sleep", fake_sleep)
    calls = 0

    async def rate_limit_once(_texts):
        nonlocal calls
        calls += 1
        if calls == 1:
            error = RuntimeError("HTTP 429")
            error.response = SimpleNamespace(status_code=429, headers={"Retry-After": "17"})
            raise error
        return [[1.0] * 4]

    monkeypatch.setattr(client, "_call_provider", rate_limit_once)
    assert await client.embed_batch(["text"]) == [[1.0] * 4]
    assert 17.0 in delays


@pytest.mark.asyncio
async def test_gemini_429_uses_bounded_exponential_backoff_without_server_delay(monkeypatch):
    client = EmbeddingClient()
    client.settings.vector_dimension = 4
    client.settings.embedding_max_retries = 1
    client.settings.embedding_backoff_base = 0.5
    _mock_embedding_cache(monkeypatch)
    monkeypatch.setattr("app.services.embedding_client._gemini_request_limiter", _GeminiRequestLimiter())
    monkeypatch.setattr("app.services.embedding_client.random.random", lambda: 0)
    delays = []

    async def fake_sleep(delay):
        delays.append(delay)

    monkeypatch.setattr("app.services.embedding_client.asyncio.sleep", fake_sleep)
    calls = 0

    async def rate_limit_once(_texts):
        nonlocal calls
        calls += 1
        if calls == 1:
            error = RuntimeError("RESOURCE_EXHAUSTED")
            error.status_code = 429
            raise error
        return [[1.0] * 4]

    monkeypatch.setattr(client, "_call_provider", rate_limit_once)
    assert await client.embed_batch(["text"]) == [[1.0] * 4]
    assert calls == 2
    assert 0.5 in delays


@pytest.mark.asyncio
async def test_gemini_429_retry_exhaustion_is_clear_and_bounded(monkeypatch):
    client = EmbeddingClient()
    client.settings.vector_dimension = 4
    client.settings.embedding_max_retries = 1
    _mock_embedding_cache(monkeypatch)
    monkeypatch.setattr("app.services.embedding_client._gemini_request_limiter", _GeminiRequestLimiter())

    async def fake_sleep(_delay):
        return None

    monkeypatch.setattr("app.services.embedding_client.asyncio.sleep", fake_sleep)
    calls = 0

    async def always_rate_limited(_texts):
        nonlocal calls
        calls += 1
        error = RuntimeError("RESOURCE_EXHAUSTED")
        error.status_code = 429
        raise error

    monkeypatch.setattr(client, "_call_provider", always_rate_limited)
    with pytest.raises(GeminiRateLimitError, match="rate limit persisted after 2 attempts"):
        await client.embed_batch(["text"])
    assert calls == 2


@pytest.mark.asyncio
async def test_gemini_batch_size_and_concurrent_request_limit(monkeypatch):
    client = EmbeddingClient()
    client.settings.vector_dimension = 4
    client.settings.embedding_batch_size = 8
    limiter = _GeminiRequestLimiter()
    monkeypatch.setattr("app.services.embedding_client._gemini_request_limiter", limiter)
    _mock_embedding_cache(monkeypatch)
    batch_sizes = []
    active = 0
    max_active = 0

    async def fake_provider(texts):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        batch_sizes.append(len(texts))
        await asyncio.sleep(0.001)
        active -= 1
        return [[1.0] * 4 for _ in texts]

    monkeypatch.setattr(client, "_call_provider", fake_provider)
    result, second = await asyncio.gather(
        client.embed_batch([f"text-{index}" for index in range(17)]),
        client.embed_batch(["parallel request"]),
    )
    assert len(result) == 17
    assert len(second) == 1
    assert max(batch_sizes) <= 8
    assert sorted(batch_sizes).count(8) == 2
    assert max_active == 1


@pytest.mark.asyncio
async def test_gemini_splits_several_large_texts_to_fit_request_token_budget(monkeypatch):
    client = EmbeddingClient()
    client.settings.embedding_batch_size = 8
    client.settings.vector_dimension = 4
    _mock_embedding_cache(monkeypatch)
    limiter = RecordingGeminiLimiter()
    monkeypatch.setattr("app.services.embedding_client._gemini_request_limiter", limiter)
    provider_batches = []

    async def provider(texts):
        provider_batches.append(texts)
        return [[1.0] * 4 for _ in texts]

    monkeypatch.setattr(client, "_call_provider", provider)
    texts = ["x" * 10_000 for _ in range(4)]

    vectors = await client.embed_batch(texts)

    assert len(vectors) == len(texts)
    assert [len(batch) for batch in provider_batches] == [1, 1, 1, 1]
    assert all(
        sum(_estimate_gemini_tokens(text) for text in batch) <= GEMINI_REQUEST_TOKEN_BUDGET
        for batch in provider_batches
    )
    assert limiter.token_reservations == [
        sum(_estimate_gemini_tokens(text) for text in batch) for batch in provider_batches
    ]


@pytest.mark.asyncio
async def test_gemini_rejects_single_text_over_request_budget_before_provider_call(monkeypatch):
    client = EmbeddingClient()
    client.settings.vector_dimension = 4
    _mock_embedding_cache(monkeypatch)
    limiter = RecordingGeminiLimiter()
    monkeypatch.setattr("app.services.embedding_client._gemini_request_limiter", limiter)
    provider_calls = []

    async def provider(texts):
        provider_calls.append(texts)
        return [[1.0] * 4 for _ in texts]

    monkeypatch.setattr(client, "_call_provider", provider)
    oversized = "x" * (GEMINI_REQUEST_TOKEN_BUDGET * 2 + 1)

    with pytest.raises(EmbeddingTextTooLargeError, match="split the input into smaller chunks"):
        await client.embed_batch([oversized])

    assert provider_calls == []
    assert limiter.token_reservations == []


@pytest.mark.asyncio
async def test_gemini_batches_never_exceed_combined_estimated_token_budget(monkeypatch):
    client = EmbeddingClient()
    client.settings.embedding_batch_size = 8
    client.settings.vector_dimension = 4
    _mock_embedding_cache(monkeypatch)
    limiter = RecordingGeminiLimiter()
    monkeypatch.setattr("app.services.embedding_client._gemini_request_limiter", limiter)
    provider_batches = []

    async def provider(texts):
        provider_batches.append(texts)
        return [[1.0] * 4 for _ in texts]

    monkeypatch.setattr(client, "_call_provider", provider)
    texts = ["x" * 6_000 for _ in range(6)]
    await client.embed_batch(texts)

    assert [len(batch) for batch in provider_batches] == [2, 2, 2]
    for batch, reserved_tokens in zip(provider_batches, limiter.token_reservations):
        estimated_tokens = sum(_estimate_gemini_tokens(text) for text in batch)
        assert estimated_tokens == reserved_tokens
        assert estimated_tokens <= GEMINI_REQUEST_TOKEN_BUDGET


def test_gemini_embedding_factory_disables_nested_sdk_retries(monkeypatch):
    from app.services import embedding_factory

    monkeypatch.setattr(
        embedding_factory,
        "get_settings",
        lambda: SimpleNamespace(
            google_api_key="test-key",
            embedding_model="gemini-embedding-001",
        ),
    )

    embeddings = embedding_factory.get_embeddings()

    assert embeddings.client._api_client._http_options.retry_options.attempts == 1


@pytest.mark.asyncio
async def test_non_gemini_retry_behavior_does_not_use_gemini_retry_after(monkeypatch):
    from app.config import EmbeddingProvider

    client = EmbeddingClient()
    client.settings.embedding_provider = EmbeddingProvider.OPENAI
    client.settings.vector_dimension = 4
    client.settings.embedding_max_retries = 1
    _mock_embedding_cache(monkeypatch)
    sleeps = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr("app.services.embedding_client.asyncio.sleep", fake_sleep)
    calls = 0

    async def transient_failure(_texts):
        nonlocal calls
        calls += 1
        if calls == 1:
            error = RuntimeError("HTTP 429")
            error.response = SimpleNamespace(status_code=429, headers={"Retry-After": "19"})
            raise error
        return [[1.0] * 4]

    monkeypatch.setattr(client, "_call_provider", transient_failure)
    assert await client.embed_batch(["small text"]) == [[1.0] * 4]
    assert calls == 2
    assert sleeps and sleeps[0] < 19
