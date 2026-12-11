"""Embedding client with provider abstraction, batching, Redis caching, retries and metrics.

This module wraps configured embedding providers (OpenAI, BGE) and provides an async
batching interface suitable for production. It leverages the existing embedding_factory
for provider initialization, uses the cache_service for per-content caching, and
implements exponential-backoff retry for provider calls.
"""

import asyncio
import hashlib
import logging
import math
import time
import random
import re
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import List, Tuple

from app.config import get_settings
from app.services.cache import cache_service
from app.services.observability import record_cache, record_embedding, trace_span

logger = logging.getLogger(__name__)
GEMINI_REQUEST_TOKEN_BUDGET = 8_000


class GeminiRateLimitError(RuntimeError):
    """A Gemini quota failure that has exhausted the embedding retry budget."""


class EmbeddingTextTooLargeError(ValueError):
    """An input text exceeds the safe estimated token budget for one request."""


def _estimate_gemini_tokens(text: str) -> int:
    """Conservatively estimate tokens from UTF-8 bytes for source-code text."""
    return max(1, math.ceil(len(text.encode("utf-8")) / 2))


def _build_gemini_batches(
    items: list[Tuple[int, str]], max_batch_count: int
) -> list[tuple[list[Tuple[int, str]], int]]:
    """Build Gemini requests within both text-count and estimated-token limits."""
    batches: list[tuple[list[Tuple[int, str]], int]] = []
    batch: list[Tuple[int, str]] = []
    batch_tokens = 0

    for index, text in items:
        estimated_tokens = _estimate_gemini_tokens(text)
        if estimated_tokens > GEMINI_REQUEST_TOKEN_BUDGET:
            raise EmbeddingTextTooLargeError(
                "Embedding input at batch index "
                f"{index} is estimated at {estimated_tokens} tokens, exceeding "
                f"the Gemini per-request budget of {GEMINI_REQUEST_TOKEN_BUDGET}; "
                "split the input into smaller chunks before embedding"
            )
        if batch and (
            len(batch) >= max_batch_count
            or batch_tokens + estimated_tokens > GEMINI_REQUEST_TOKEN_BUDGET
        ):
            batches.append((batch, batch_tokens))
            batch = []
            batch_tokens = 0
        batch.append((index, text))
        batch_tokens += estimated_tokens

    if batch:
        batches.append((batch, batch_tokens))
    return batches


class _GeminiRequestLimiter:
    """Serialize Gemini calls and pace them against a conservative local token budget."""

    tokens_per_minute = 24_000  # 20% headroom under the reported 30,000 TPM quota.

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._next_start = 0.0

    @asynccontextmanager
    async def request(self, estimated_tokens: int):
        async with self._lock:
            now = time.monotonic()
            if self._next_start > now:
                await asyncio.sleep(self._next_start - now)
            started = time.monotonic()
            self._next_start = started + estimated_tokens * 60 / self.tokens_per_minute
            yield


_gemini_request_limiter = _GeminiRequestLimiter()


def _exception_chain(exc: BaseException):
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _is_gemini_rate_limit(exc: BaseException) -> bool:
    for item in _exception_chain(exc):
        status = getattr(item, "status_code", None) or getattr(item, "status", None)
        code = getattr(item, "code", None)
        response = getattr(item, "response", None)
        status = status or getattr(response, "status_code", None)
        code = code or getattr(response, "status_code", None)
        text = str(item).casefold()
        if str(status) == "429" or str(code) == "429" or "resource_exhausted" in text:
            return True
        if re.search(r"\b429\b", text):
            return True
    return False


def _retry_delay_from_exception(exc: BaseException) -> float | None:
    for item in _exception_chain(exc):
        response = getattr(item, "response", None)
        headers = getattr(response, "headers", None) or getattr(item, "headers", None)
        if headers:
            retry_after = headers.get("Retry-After") or headers.get("retry-after")
            if retry_after:
                try:
                    return max(0.0, float(retry_after))
                except (TypeError, ValueError):
                    try:
                        date = parsedate_to_datetime(str(retry_after))
                        if date.tzinfo is None:
                            date = date.replace(tzinfo=timezone.utc)
                        return max(0.0, (date - datetime.now(timezone.utc)).total_seconds())
                    except (TypeError, ValueError, OverflowError):
                        pass

        text = str(item)
        # Covers Google's protobuf-style retry_delay { seconds: 52 nanos: ... }
        # and JSON/serialized forms such as retryDelay: "52s".
        match = re.search(
            r"retry[_ ]?delay\s*[:{]\s*(?:seconds\s*[:=]\s*)?(\d+(?:\.\d+)?)",
            text,
            re.IGNORECASE,
        )
        if match:
            delay = float(match.group(1))
            nanos = re.search(r"nanos\s*[:=]\s*(\d+)", text, re.IGNORECASE)
            if nanos:
                delay += int(nanos.group(1)) / 1_000_000_000
            return max(0.0, delay)
        match = re.search(r"retryDelay\s*[:=]\s*[\"']?(\d+(?:\.\d+)?)s", text)
        if match:
            return max(0.0, float(match.group(1)))
        match = re.search(r"retry in\s+(\d+(?:\.\d+)?)\s*s", text, re.IGNORECASE)
        if match:
            return max(0.0, float(match.group(1)))
    return None


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class EmbeddingClient:
    def __init__(self) -> None:
        self.settings = get_settings()
        # Provider initialization errors must surface; a missing model cannot be
        # represented as a valid embedding without corrupting retrieval data.
        from app.services.embedding_factory import get_embeddings

        self._embeddings = get_embeddings()

    def _validate_vectors(self, vectors: list[list[float]], expected_count: int) -> None:
        if len(vectors) != expected_count:
            raise ValueError(
                f"Embedding provider returned {len(vectors)} vectors for {expected_count} inputs"
            )
        expected_dimension = self.settings.vector_dimension
        if any(len(vector) != expected_dimension for vector in vectors):
            actual_dimensions = sorted({len(vector) for vector in vectors})
            raise ValueError(
                f"Embedding dimension mismatch: configured {expected_dimension}, provider returned {actual_dimensions}"
            )

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of texts, using cache for existing items and batching provider calls.

        Returns embeddings in the same order as texts.
        """
        if not texts:
            return []

        # First, compute hashes and consult cache
        hashes = [_content_hash(t) for t in texts]
        cache_namespace = (
            f"{self.settings.embedding_provider.value}:"
            f"{self.settings.embedding_model}:"
            f"{self.settings.vector_dimension}"
        )
        cache_keys = [f"emb:{cache_namespace}:{h}" for h in hashes]
        with trace_span("embedding.cache_lookup", count=len(texts)):
            cached_tasks = [cache_service.get_embedding_cache(key) for key in cache_keys]
            cached_results = await asyncio.gather(*cached_tasks)

        results: List[List[float] | None] = [None] * len(texts)
        to_request: List[Tuple[int, str]] = []  # (index, text)
        for i, cached in enumerate(cached_results):
            if cached:
                self._validate_vectors([cached], 1)
                record_cache("embedding", True)
                results[i] = cached
            else:
                record_cache("embedding", False)
                to_request.append((i, texts[i]))

        if not to_request:
            logger.debug("All embeddings found in cache, returning %d items", len(results))
            return [r for r in results if r is not None]

        # Batch provider calls
        batch_size = max(1, getattr(self.settings, "embedding_batch_size", 8))
        max_retries = getattr(self.settings, "embedding_max_retries", 3)
        backoff_base = getattr(self.settings, "embedding_backoff_base", 0.5)
        is_gemini = str(self.settings.embedding_provider.value).casefold() == "gemini"

        # Build batches of (indices, texts)
        if is_gemini:
            batches = _build_gemini_batches(to_request, batch_size)
        else:
            batches = [
                (to_request[i : i + batch_size], 0)
                for i in range(0, len(to_request), batch_size)
            ]

        # For each batch, call provider with retries
        for batch, estimated_tokens in batches:
            indices, strs = zip(*batch)
            attempt = 0
            while True:
                attempt += 1
                start = time.perf_counter()
                try:
                    with trace_span("embedding.provider", provider=str(self.settings.embedding_provider.value), count=len(strs)):
                        if is_gemini:
                            async with _gemini_request_limiter.request(estimated_tokens):
                                provider_embeddings = await self._call_provider(list(strs))
                        else:
                            provider_embeddings = await self._call_provider(list(strs))
                    self._validate_vectors(provider_embeddings, len(strs))
                    latency = time.perf_counter() - start
                    record_embedding(str(self.settings.embedding_provider.value), "embed_batch", latency * 1000)
                    logger.info(
                        "embedding_batch: provider=%s batch_size=%d latency=%.3fs provider_model=%s",
                        self.settings.embedding_provider.value if getattr(self.settings, "embedding_provider", None) else None,
                        len(provider_embeddings),
                        latency,
                        getattr(self.settings, "embedding_model", None),
                    )

                    # store in cache and fill results
                    for idx, emb in zip(indices, provider_embeddings):
                        results[idx] = emb
                        await cache_service.set_embedding_cache(cache_keys[idx], emb)
                    break
                except Exception as exc:  # pragma: no cover - network/provider errors
                    if is_gemini and _is_gemini_rate_limit(exc):
                        if attempt > max_retries:
                            logger.error(
                                "embedding_batch: Gemini rate limit persisted after %d attempts",
                                attempt,
                            )
                            raise GeminiRateLimitError(
                                f"Gemini embedding rate limit persisted after {attempt} attempts"
                            ) from exc
                        server_delay = _retry_delay_from_exception(exc)
                        if server_delay is None:
                            backoff = backoff_base * (2 ** (attempt - 1))
                            backoff += random.random() * min(1.0, max(0.1, backoff))
                            delay_source = "exponential_backoff"
                        else:
                            backoff = server_delay
                            delay_source = "server_retry_delay"
                        logger.warning(
                            "embedding_batch: Gemini rate limit on attempt %d; retrying in %.2fs (%s)",
                            attempt,
                            backoff,
                            delay_source,
                        )
                        await asyncio.sleep(backoff)
                        continue
                    if attempt > max_retries:
                        logger.error(
                            "embedding_batch: provider failed after %d attempts",
                            attempt,
                        )
                        raise RuntimeError(
                            "Embedding provider failed after retries"
                        ) from exc
                    backoff = backoff_base * (2 ** (attempt - 1)) + (random.random() * 0.1)
                    logger.warning(
                        "embedding_batch: provider attempt %d failed; retrying in %.2fs",
                        attempt,
                        backoff,
                    )
                    await asyncio.sleep(backoff)

        if any(result is None for result in results):
            raise RuntimeError("Embedding batch completed without a result for every input")
        return [result for result in results if result is not None]

    async def _call_provider(self, texts: List[str]) -> List[List[float]]:
        """Call the underlying embeddings provider. Runs sync providers in a threadpool.

        Returns list of embedding vectors matching texts order.
        """
        if not self._embeddings:
            raise RuntimeError("Configured embedding provider is unavailable")

        # Many LangChain embedding classes expose async methods, but to be safe
        # call sync embed_documents in a threadpool.
        if hasattr(self._embeddings, "aembed_documents"):
            return await self._embeddings.aembed_documents(texts)

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, lambda: self._embeddings.embed_documents(list(texts)))
