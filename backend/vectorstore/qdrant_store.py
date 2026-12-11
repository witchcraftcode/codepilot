"""Qdrant vector store integration for code chunk retrieval."""

import asyncio
import hashlib
import uuid
import time
import logging
from collections.abc import Callable
from typing import Any

from app.config import get_settings
from app.services.observability import record_qdrant, trace_span
from parsers.chunker import CodeChunk

logger = logging.getLogger(__name__)


async def _drain_blocking_call(function, **kwargs):
    """Drain a started Qdrant thread before allowing its caller to release a lease."""
    task = asyncio.create_task(asyncio.to_thread(function, **kwargs))
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
            current = asyncio.current_task()
            if current is not None:
                current.uncancel()
        except Exception:
            break
    if cancelled:
        try:
            task.result()
        except BaseException:
            pass
        raise asyncio.CancelledError
    return task.result()

class VectorStore:
    def __init__(
        self,
        collection_name: str | None = None,
        embedding_client=None,
        vector_dimension: int | None = None,
        create_collection_if_missing: bool = True,
        create_payload_indexes: bool = True,
    ) -> None:
        from qdrant_client import QdrantClient
        self.settings = get_settings()
        self.collection_name = collection_name or self.settings.qdrant_collection
        self.vector_dimension = vector_dimension or self.settings.vector_dimension
        self.create_collection_if_missing = create_collection_if_missing
        self.create_payload_indexes = create_payload_indexes
        self.client = QdrantClient(
            url=self.settings.qdrant_url,
            api_key=self.settings.qdrant_api_key,
        )
        if embedding_client is None:
            from app.services.embedding_client import EmbeddingClient

            embedding_client = EmbeddingClient()
        self.embedding_client = embedding_client


    def ensure_collection(self) -> None:
        if not self.client:
            raise RuntimeError("Qdrant client is unavailable")

        from qdrant_client.http import models as qmodels
        from qdrant_client.http.exceptions import ResponseHandlingException

        collection_name = self.collection_name

        try:
            collections = [
                c.name for c in self.client.get_collections().collections
            ]
        except ResponseHandlingException as exc:
            logger.warning("Qdrant collection check failed")
            raise RuntimeError("Could not inspect Qdrant collections") from exc

        if collection_name not in collections:
            if not self.create_collection_if_missing:
                raise RuntimeError("Configured migration collection does not exist")
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=qmodels.VectorParams(
                    size=self.vector_dimension,
                    distance=qmodels.Distance.COSINE,
                ),
            )

        # Create any payload indexes required by repository filtering.
        collection_info = self.client.get_collection(collection_name)
        vector_config = collection_info.config.params.vectors
        configured_dimension = getattr(vector_config, "size", None)
        if configured_dimension is None and isinstance(vector_config, dict):
            configured_dimension = vector_config.get("size")
        if configured_dimension is None:
            raise RuntimeError("Qdrant collection uses an unsupported named-vector configuration")
        if configured_dimension != self.vector_dimension:
            raise RuntimeError(
                f"Qdrant collection dimension {configured_dimension} does not match configured dimension {self.vector_dimension}"
            )
        payload_schema = collection_info.payload_schema or {}
        if not self.create_payload_indexes:
            return

        required_indexes = {
            "repository_id": qmodels.PayloadSchemaType.KEYWORD,
            "file_path": qmodels.PayloadSchemaType.KEYWORD,
            "language": qmodels.PayloadSchemaType.KEYWORD,
            "chunk_type": qmodels.PayloadSchemaType.KEYWORD,
        }

        for field_name, field_schema in required_indexes.items():
            if field_name not in payload_schema:
                self.client.create_payload_index(
                    collection_name=collection_name,
                    field_name=field_name,
                    field_schema=field_schema,
                    wait=True,
                )


    def _content_hash(self, content: str) -> str:
        return hashlib.sha256(content.encode()).hexdigest()

    async def index_chunks(
        self,
        repository_id: str,
        chunks: list[CodeChunk],
        point_ids: list[str] | None = None,
        payload_metadata: list[dict[str, Any]] | None = None,
        wait: bool | None = None,
        mutation_guard: Callable[[], Any] | None = None,
    ) -> int:
        """Index multiple code chunks in Qdrant using batched embeddings.

        This implementation batches embeddings across chunks, uses Redis cache for
        embeddings, logs latency and vector counts, and upserts points in Qdrant in
        batches to reduce overhead.
        """
        self.ensure_collection()
        if self.client is None:
            raise RuntimeError("Qdrant client is unavailable")

        # Filter out very small chunks and prepare payloads
        items = []  # tuples of (chunk, content)
        for chunk in chunks:
            content = chunk.content.strip()
            if not content or (len(content) < 10 and content.startswith("#")):
                continue
            items.append((chunk, content))

        if not items:
            return 0

        if point_ids is not None and len(point_ids) != len(items):
            raise ValueError("Point ID count must match the number of indexable chunks")
        if payload_metadata is not None and len(payload_metadata) != len(items):
            raise ValueError("Point metadata count must match the number of indexable chunks")

        contents = [c for (_, c) in items]

        # Obtain embeddings in batches via the EmbeddingClient
        start_ts = time.time()
        embeddings = await self.embedding_client.embed_batch(contents)
        if len(embeddings) != len(items) or any(
            len(embedding) != self.vector_dimension
            for embedding in embeddings
        ):
            raise RuntimeError("Embedding provider returned vectors incompatible with Qdrant")
        elapsed = time.time() - start_ts
        logger.info("embeddings_obtained: provider=%s count=%d latency=%.3fs",
                    getattr(self.settings, "embedding_provider", None),
                    len(embeddings),
                    elapsed)

        from qdrant_client.http import models as qmodels

        points: list[qmodels.PointStruct] = []
        indexed = 0

        for index, ((chunk, content), emb) in enumerate(zip(items, embeddings)):
            point_id = point_ids[index] if point_ids is not None else str(uuid.uuid4())
            payload = {
                "repository_id": repository_id,
                "file_path": chunk.file_path,
                "language": chunk.language,
                "symbol_name": chunk.symbol_name,
                "chunk_type": chunk.chunk_type,
                "start_line": chunk.start_line,
                "end_line": chunk.end_line,
                "sha256": self._content_hash(content),
                "content_preview": content[:2000],
            }
            if payload_metadata is not None:
                payload.update(payload_metadata[index])
            points.append(qmodels.PointStruct(id=point_id, vector=emb, payload=payload))
            indexed += 1

            # Flush to Qdrant in moderate sized batches
            if len(points) >= 256:
                if self.client:
                    start = time.perf_counter()
                    with trace_span("qdrant.upsert", operation="upsert", points=len(points)):
                        kwargs = {"collection_name": self.collection_name, "points": points}
                        if wait is not None:
                            kwargs["wait"] = wait
                        if wait is True:
                            if mutation_guard is None:
                                await _drain_blocking_call(self.client.upsert, **kwargs)
                            else:
                                async with mutation_guard():
                                    await _drain_blocking_call(self.client.upsert, **kwargs)
                        else:
                            self.client.upsert(**kwargs)
                    record_qdrant("upsert", int((time.perf_counter() - start) * 1000))
                points = []

        if points and self.client:
            start = time.perf_counter()
            with trace_span("qdrant.upsert", operation="upsert", points=len(points)):
                kwargs = {"collection_name": self.collection_name, "points": points}
                if wait is not None:
                    kwargs["wait"] = wait
                if wait is True:
                    if mutation_guard is None:
                        await _drain_blocking_call(self.client.upsert, **kwargs)
                    else:
                        async with mutation_guard():
                            await _drain_blocking_call(self.client.upsert, **kwargs)
                else:
                    self.client.upsert(**kwargs)
            record_qdrant("upsert", int((time.perf_counter() - start) * 1000))

        logger.info("vectors_indexed: provider=%s vectors=%d",
                    getattr(self.settings, "embedding_provider", None),
                    indexed)

        return indexed

    async def search(
        self,
        query: str,
        repository_id: str,
        limit: int = 10,
        chunk_types: list[str] | None = None,
        language: str | None = None,
    ) -> list[dict[str, Any]]:
        self.ensure_collection()
        # Reuse embedding client to get query embedding
        if self.client is None:
            raise RuntimeError("Qdrant client is unavailable")
        embeddings = await self.embedding_client.embed_batch([query])
        query_embedding = embeddings[0]

        from qdrant_client.http import models as qmodels

        must_conditions = [
            qmodels.FieldCondition(
                key="repository_id",
                match=qmodels.MatchValue(value=repository_id),
            )
        ]
        if chunk_types:
            must_conditions.append(
                qmodels.FieldCondition(
                    key="chunk_type",
                    match=qmodels.MatchAny(any=chunk_types),
                )
            )
        if language:
            must_conditions.append(
                qmodels.FieldCondition(
                    key="language",
                    match=qmodels.MatchValue(value=language),
                )
            )

        start = time.perf_counter()
        with trace_span("qdrant.search", operation="search", repository_id=repository_id, limit=limit):
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=query_embedding,
                query_filter=qmodels.Filter(must=must_conditions),
                limit=limit,
                with_payload=True,
            )
            results = response.points
        record_qdrant("search", int((time.perf_counter() - start) * 1000))

        return [
            {
                "score": hit.score,
                "file_path": hit.payload.get("file_path"),
                "chunk_type": hit.payload.get("chunk_type"),
                "language": hit.payload.get("language"),
                "symbol_name": hit.payload.get("symbol_name"),
                "content": hit.payload.get("content_preview") or hit.payload.get("content"),
                "start_line": hit.payload.get("start_line"),
                "end_line": hit.payload.get("end_line"),
            }
            for hit in results
        ]

    def delete_repository(self, repository_id: str) -> None:
        if not self.client:
           return
        from qdrant_client.http import models as qmodels
        self.client.delete(
           collection_name=self.collection_name,
           points_selector=qmodels.FilterSelector(
               filter=qmodels.Filter(
                   must=[
                       qmodels.FieldCondition(
                           key="repository_id",
                           match=qmodels.MatchValue(value=repository_id),
                       )
                   ]
               )
           ),
        )

    def delete_repository_file(self, repository_id: str, file_path: str) -> None:
        if not self.client:
            return

        self.ensure_collection()

        if not self.client:
            return

        from qdrant_client.http import models as qmodels

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=qmodels.FilterSelector(
                filter=qmodels.Filter(
                    must=[
                        qmodels.FieldCondition(
                            key="repository_id",
                            match=qmodels.MatchValue(value=repository_id),
                        ),
                        qmodels.FieldCondition(
                            key="file_path",
                            match=qmodels.MatchValue(value=file_path),
                        ),
                    ]
                )
            ),
        )

    def _migration_filter(
        self,
        repository_id: str,
        generation_id: str,
        file_path: str | None = None,
        source_hash: str | None = None,
        exclude_source_hash: str | None = None,
    ):
        from qdrant_client.http import models as qmodels

        must = [
            qmodels.FieldCondition(key="repository_id", match=qmodels.MatchValue(value=repository_id)),
            qmodels.FieldCondition(key="migration_generation_id", match=qmodels.MatchValue(value=generation_id)),
        ]
        if file_path is not None:
            must.append(qmodels.FieldCondition(key="file_path", match=qmodels.MatchValue(value=file_path)))
        if source_hash is not None:
            must.append(qmodels.FieldCondition(key="source_file_sha256", match=qmodels.MatchValue(value=source_hash)))
        must_not = []
        if exclude_source_hash is not None:
            must_not.append(
                qmodels.FieldCondition(
                    key="source_file_sha256",
                    match=qmodels.MatchValue(value=exclude_source_hash),
                )
            )
        return qmodels.Filter(must=must, must_not=must_not or None)

    def count_migration_points(
        self,
        repository_id: str,
        generation_id: str,
        file_path: str | None = None,
        source_hash: str | None = None,
        exclude_source_hash: str | None = None,
    ) -> int:
        self.ensure_collection()
        result = self.client.count(
            collection_name=self.collection_name,
            count_filter=self._migration_filter(
                repository_id,
                generation_id,
                file_path=file_path,
                source_hash=source_hash,
                exclude_source_hash=exclude_source_hash,
            ),
            exact=True,
        )
        return int(result.count)

    def count_repository_file(self, repository_id: str, file_path: str) -> int:
        from qdrant_client.http import models as qmodels

        result = self.client.count(
            collection_name=self.collection_name,
            count_filter=qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="repository_id", match=qmodels.MatchValue(value=repository_id)
                    ),
                    qmodels.FieldCondition(
                        key="file_path", match=qmodels.MatchValue(value=file_path)
                    ),
                ]
            ),
            exact=True,
        )
        return int(result.count)

    def list_repository_file_paths(self, repository_id: str) -> set[str]:
        from qdrant_client.http import models as qmodels

        paths: set[str] = set()
        offset = None
        point_filter = qmodels.Filter(
            must=[
                qmodels.FieldCondition(
                    key="repository_id", match=qmodels.MatchValue(value=repository_id)
                )
            ]
        )
        while True:
            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=point_filter,
                limit=256,
                offset=offset,
                with_payload=["file_path"],
                with_vectors=False,
            )
            for point in points:
                path = (point.payload or {}).get("file_path")
                if path:
                    paths.add(path)
            if next_offset is None:
                break
            offset = next_offset
        return paths

    def list_repository_file_point_ids(self, repository_id: str, file_path: str) -> list[str]:
        from qdrant_client.http import models as qmodels

        point_ids: list[str] = []
        offset = None
        point_filter = qmodels.Filter(
            must=[
                qmodels.FieldCondition(key="repository_id", match=qmodels.MatchValue(value=repository_id)),
                qmodels.FieldCondition(key="file_path", match=qmodels.MatchValue(value=file_path)),
            ]
        )
        while True:
            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=point_filter,
                limit=256,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )
            point_ids.extend(str(point.id) for point in points)
            if next_offset is None:
                return point_ids
            offset = next_offset

    def delete_point_ids(self, point_ids: list[str]) -> None:
        if not point_ids:
            return
        from qdrant_client.http import models as qmodels

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=qmodels.PointIdsList(points=point_ids),
            wait=True,
        )

    def count_existing_point_ids(self, point_ids: list[str]) -> int:
        if not point_ids:
            return 0
        return len(
            self.client.retrieve(
                collection_name=self.collection_name,
                ids=point_ids,
                with_payload=False,
                with_vectors=False,
            )
        )

    def inspect_migration_points(
        self, expected_payloads: dict[str, dict[str, Any]]
    ) -> set[str]:
        """Return verified existing IDs; reject mismatched points instead of overwriting them."""
        if not expected_payloads:
            return set()
        self.ensure_collection()
        points = self.client.retrieve(
            collection_name=self.collection_name,
            ids=list(expected_payloads),
            with_payload=True,
            with_vectors=True,
        )
        found: set[str] = set()
        for point in points:
            point_id = str(point.id)
            expected = expected_payloads.get(point_id)
            if expected is None:
                raise RuntimeError("Qdrant returned an unexpected migration point")
            payload = point.payload or {}
            if any(payload.get(key) != value for key, value in expected.items()):
                raise RuntimeError("Qdrant migration point payload is inconsistent")
            vector = point.vector
            if isinstance(vector, dict):
                if len(vector) != 1:
                    raise RuntimeError("Qdrant point uses unsupported named vectors")
                vector = next(iter(vector.values()))
            if vector is None or len(vector) != self.vector_dimension:
                raise RuntimeError("Qdrant migration point dimension is inconsistent")
            found.add(point_id)
        return found

    def list_migration_file_point_ids(
        self,
        repository_id: str,
        generation_id: str,
        file_path: str,
        source_hash: str,
    ) -> list[str]:
        """List point IDs for exactly one repository/generation/file version."""
        self.ensure_collection()
        point_ids: list[str] = []
        offset = None
        while True:
            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=self._migration_filter(
                    repository_id,
                    generation_id,
                    file_path=file_path,
                    source_hash=source_hash,
                ),
                limit=256,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )
            point_ids.extend(str(point.id) for point in points)
            if next_offset is None:
                return point_ids
            offset = next_offset

    def count_collection_points(self) -> int:
        self.ensure_collection()
        return int(
            self.client.count(
                collection_name=self.collection_name,
                exact=True,
            ).count
        )

    def count_repository_points(self, repository_id: str) -> int:
        self.ensure_collection()
        from qdrant_client.http import models as qmodels

        return int(
            self.client.count(
                collection_name=self.collection_name,
                count_filter=qmodels.Filter(
                    must=[
                        qmodels.FieldCondition(
                            key="repository_id", match=qmodels.MatchValue(value=repository_id)
                        )
                    ]
                ),
                exact=True,
            ).count
        )

    def delete_migration_file(
        self, repository_id: str, generation_id: str, file_path: str
    ) -> None:
        self.ensure_collection()
        from qdrant_client.http import models as qmodels

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=qmodels.FilterSelector(
                filter=self._migration_filter(repository_id, generation_id, file_path=file_path)
            ),
            wait=True,
        )

    def delete_migration_file_version(
        self, repository_id: str, generation_id: str, file_path: str, source_hash: str
    ) -> None:
        self.ensure_collection()
        from qdrant_client.http import models as qmodels

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=qmodels.FilterSelector(
                filter=self._migration_filter(
                    repository_id,
                    generation_id,
                    file_path=file_path,
                    source_hash=source_hash,
                )
            ),
            wait=True,
        )

    def delete_stale_migration_file_versions(
        self, repository_id: str, generation_id: str, file_path: str, source_hash: str
    ) -> None:
        self.ensure_collection()
        from qdrant_client.http import models as qmodels

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=qmodels.FilterSelector(
                filter=self._migration_filter(
                    repository_id,
                    generation_id,
                    file_path=file_path,
                    exclude_source_hash=source_hash,
                )
            ),
            wait=True,
        )

    def verify_migration_points(
        self,
        point_ids: list[str],
        expected_payload: dict[str, str],
    ) -> int:
        self.ensure_collection()
        points = self.client.retrieve(
            collection_name=self.collection_name,
            ids=point_ids,
            with_payload=True,
            with_vectors=True,
        )
        if len(points) != len(point_ids):
            raise RuntimeError("Qdrant point verification count mismatch")
        for point in points:
            payload = point.payload or {}
            if any(payload.get(key) != value for key, value in expected_payload.items()):
                raise RuntimeError("Qdrant point verification payload mismatch")
            vector = point.vector
            if isinstance(vector, dict):
                if len(vector) != 1:
                    raise RuntimeError("Qdrant point uses unsupported named vectors")
                vector = next(iter(vector.values()))
            if vector is None or len(vector) != self.vector_dimension:
                raise RuntimeError("Qdrant point dimension verification failed")
        return len(points)

    def list_migration_file_versions(
        self, repository_id: str, generation_id: str
    ) -> set[tuple[str, str]]:
        self.ensure_collection()
        versions: set[tuple[str, str]] = set()
        offset = None
        while True:
            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=self._migration_filter(repository_id, generation_id),
                limit=256,
                offset=offset,
                with_payload=["file_path", "source_file_sha256"],
                with_vectors=False,
            )
            for point in points:
                payload = point.payload or {}
                path = payload.get("file_path")
                source_hash = payload.get("source_file_sha256")
                if path and source_hash:
                    versions.add((path, source_hash))
            if next_offset is None:
                break
            offset = next_offset
        return versions
