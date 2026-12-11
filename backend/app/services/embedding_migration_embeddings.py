"""Embedding clients scoped to an explicit migration generation profile."""

import asyncio
from dataclasses import dataclass
import random
from typing import Any

from app.config import get_settings


@dataclass(frozen=True)
class EmbeddingProfile:
    provider: str
    model: str
    dimension: int
    collection_name: str


class MigrationEmbeddingClient:
    def __init__(
        self,
        embeddings: Any,
        dimension: int,
        batch_size: int = 64,
        max_retries: int = 3,
        backoff_base: float = 0.5,
    ) -> None:
        self.embeddings = embeddings
        self.dimension = dimension
        self.batch_size = max(1, batch_size)
        self.max_retries = max(0, max_retries)
        self.backoff_base = max(0.0, backoff_base)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        all_vectors: list[list[float]] = []
        for offset in range(0, len(texts), self.batch_size):
            batch = texts[offset : offset + self.batch_size]
            for attempt in range(self.max_retries + 1):
                try:
                    if hasattr(self.embeddings, "aembed_documents"):
                        vectors = await self.embeddings.aembed_documents(batch)
                    else:
                        loop = asyncio.get_running_loop()
                        vectors = await loop.run_in_executor(
                            None, lambda: self.embeddings.embed_documents(batch)
                        )
                    break
                except Exception:
                    if attempt >= self.max_retries:
                        raise
                    delay = self.backoff_base * (2**attempt) + random.random() * 0.1
                    await asyncio.sleep(delay)
            if len(vectors) != len(batch) or any(
                len(vector) != self.dimension for vector in vectors
            ):
                dimensions = sorted({len(vector) for vector in vectors})
                raise ValueError(
                    f"Migration embedding dimension mismatch: expected {self.dimension}, got {dimensions}"
                )
            all_vectors.extend(vectors)
        return all_vectors


def create_migration_embeddings(
    profile: EmbeddingProfile,
    *,
    legacy_profile_confirmed: bool = False,
) -> MigrationEmbeddingClient:
    """Create the Phase 1 Gemini encoder; legacy profile flags are not authority."""
    if profile.dimension < 1 or not profile.model or not profile.collection_name:
        raise ValueError("A complete positive-dimension embedding profile is required")

    settings = get_settings()
    if profile.provider == "gemini":
        if profile.model != "gemini-embedding-001" or profile.dimension != 3072:
            raise ValueError("Gemini migration requires gemini-embedding-001 at dimension 3072")
        if not settings.google_api_key:
            raise ValueError("GOOGLE_API_KEY is required for the Gemini migration")
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        embeddings = GoogleGenerativeAIEmbeddings(
            model=profile.model,
            google_api_key=settings.google_api_key,
        )
        return MigrationEmbeddingClient(
            embeddings,
            profile.dimension,
            settings.embedding_batch_size,
            settings.embedding_max_retries,
            settings.embedding_backoff_base,
        )

    raise RuntimeError(
        "Legacy embedding is disabled pending independent confirmation of the deployed profile"
    )

