"""Resumable, generation-scoped repository embedding migration."""

import asyncio
import hashlib
import logging
import uuid
import shutil
import tempfile
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from git import Repo
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import update

from app.config import get_settings
from app.models.embedding_index_file_state import EmbeddingIndexFileState
from app.models.embedding_index_generation import EmbeddingIndexGeneration
from app.models.repository import Repository
from app.services.embedding_migration_embeddings import (
    EmbeddingProfile,
    create_migration_embeddings,
)
from parsers.chunker import CodeChunk, CodeChunker
from parsers.language_utils import detect_language, should_ignore_path
from vectorstore.qdrant_store import VectorStore

logger = logging.getLogger("codepilot.embedding_migration")

GEMINI_MIGRATION_PROFILE = EmbeddingProfile(
    provider="gemini",
    model="gemini-embedding-001",
    dimension=3072,
    collection_name="codepilot_gemini_3072",
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _aware_utc(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def _indexable_chunks(chunks: list[CodeChunk]) -> list[CodeChunk]:
    return [
        chunk
        for chunk in chunks
        if chunk.content.strip()
        and not (len(chunk.content.strip()) < 10 and chunk.content.strip().startswith("#"))
    ]


def deterministic_point_id(
    generation_id: str,
    repository_id: str,
    file_path: str,
    source_hash: str,
    chunk_identity: str,
) -> str:
    """Stable UUID for the same generation, source file version, and chunk."""
    material = "\0".join(
        (generation_id, repository_id, file_path, source_hash, chunk_identity)
    )
    return str(uuid.uuid5(uuid.NAMESPACE_URL, material))


class GeminiEmbeddingMigrationService:
    def __init__(
        self,
        db: AsyncSession,
        repository_id: uuid.UUID,
        *,
        profile: EmbeddingProfile = GEMINI_MIGRATION_PROFILE,
        legacy_profile_confirmed: bool = False,
        indexing_paused: bool = False,
        writes_drained: bool = False,
        legacy_profile_review: dict[str, str] | None = None,
        lease_session_factory: Any | None = None,
        embedding_client: Any | None = None,
        vector_store: Any | None = None,
        chunker: CodeChunker | None = None,
        lease_seconds: int = 300,
    ) -> None:
        self.db = db
        self.repository_id = repository_id
        self.profile = profile
        self.legacy_mode = profile != GEMINI_MIGRATION_PROFILE
        # Legacy profile data is not sufficient evidence of the deployed profile.
        # Keep this path closed until a separately reviewed implementation exists.
        if self.legacy_mode:
            raise RuntimeError(
                "Legacy catch-up is disabled pending independent confirmation of the deployed profile"
            )
        if profile.provider == "gemini" and self.legacy_mode:
            raise ValueError("Gemini migration operations are fixed to codepilot_gemini_3072")
        if self.legacy_mode and not legacy_profile_confirmed:
            raise RuntimeError(
                "Legacy catch-up is disabled until the deployed provider, model, dimension, and collection are confirmed"
            )
        if self.legacy_mode and not indexing_paused:
            raise RuntimeError("Legacy catch-up requires indexing to be paused")
        if self.legacy_mode and not writes_drained:
            raise RuntimeError("Legacy catch-up requires in-flight indexing writes to be drained")
        if self.legacy_mode:
            self._validate_legacy_review(profile, legacy_profile_review)
        if not self.legacy_mode and profile != GEMINI_MIGRATION_PROFILE:
            raise ValueError("Gemini migration profile is fixed and cannot be redirected")

        self.settings = get_settings()
        if not self.legacy_mode and profile.collection_name == self.settings.qdrant_collection:
            raise RuntimeError(
                "Gemini migration collection matches the runtime production Qdrant collection"
            )
        self.lease_seconds = lease_seconds
        self.worker_id = str(uuid.uuid4())
        self.chunker = chunker or CodeChunker()
        self.embedding_client = embedding_client or create_migration_embeddings(
            profile,
            legacy_profile_confirmed=legacy_profile_confirmed,
        )
        self.vector_store = vector_store or VectorStore(
            collection_name=profile.collection_name,
            embedding_client=self.embedding_client,
            vector_dimension=profile.dimension,
            create_collection_if_missing=not self.legacy_mode,
            create_payload_indexes=not self.legacy_mode,
        )

        if getattr(self.vector_store, "collection_name", None) != profile.collection_name:
            raise ValueError("Migration vector store is not bound to the selected generation collection")
        self.lease_session_factory = lease_session_factory
        if self.lease_session_factory is None and getattr(db, "bind", None) is not None:
            from sqlalchemy.ext.asyncio import async_sessionmaker

            self.lease_session_factory = async_sessionmaker(db.bind, expire_on_commit=False)

    @staticmethod
    def _validate_legacy_review(
        profile: EmbeddingProfile, review: dict[str, str] | None
    ) -> None:
        if not isinstance(review, dict):
            raise RuntimeError("Legacy catch-up requires a reviewed legacy profile configuration")
        if any(not review.get(field, "").strip() for field in ("reviewed_by", "reviewed_at", "evidence_reference")):
            raise RuntimeError("Legacy profile review must include reviewer, time, and evidence reference")
        configured = (
            review.get("provider"),
            review.get("model"),
            str(review.get("dimension")),
            review.get("collection_name"),
        )
        expected = (profile.provider, profile.model, str(profile.dimension), profile.collection_name)
        if configured != expected:
            raise RuntimeError("Legacy profile does not match the reviewed deployed profile")

    async def _commit(self) -> None:
        await self.db.flush()
        await self.db.commit()

    async def get_or_create_generation(self, source_revision: str | None) -> EmbeddingIndexGeneration:
        # Serialize generation creation per repository/profile.
        await self.db.execute(
            select(Repository.id)
            .where(Repository.id == self.repository_id)
            .with_for_update()
        )
        result = await self.db.execute(
            select(EmbeddingIndexGeneration)
            .where(
                EmbeddingIndexGeneration.repository_id == self.repository_id,
                EmbeddingIndexGeneration.provider == self.profile.provider,
                EmbeddingIndexGeneration.model == self.profile.model,
                EmbeddingIndexGeneration.dimension == self.profile.dimension,
                EmbeddingIndexGeneration.collection_name == self.profile.collection_name,
            )
            .order_by(EmbeddingIndexGeneration.created_at.desc())
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        generation = result.scalars().first()
        if generation is not None and generation.status == "rolled_back":
            if not self.legacy_mode:
                raise RuntimeError("Rolled-back target generations require a separately reviewed rebuild")
            generation = None
        if generation is not None and generation.status in {"validated", "cutover"} and self.legacy_mode:
            generation = None
        if generation is None:
            generation = EmbeddingIndexGeneration(
                repository_id=self.repository_id,
                provider=self.profile.provider,
                model=self.profile.model,
                dimension=self.profile.dimension,
                collection_name=self.profile.collection_name,
                source_revision=source_revision,
                status="planned",
            )
            self.db.add(generation)
            await self._commit()
        elif generation.status in {"validated", "cutover"}:
            if source_revision is not None and generation.source_revision != source_revision:
                raise RuntimeError(
                    "Validated generations are immutable; a different source revision requires a separately reviewed generation"
                )
        elif source_revision and generation.source_revision != source_revision:
            current_status = generation.status
            current_revision = generation.source_revision
            changed = await self.db.execute(
                update(EmbeddingIndexGeneration)
                .where(
                    EmbeddingIndexGeneration.id == generation.id,
                    EmbeddingIndexGeneration.repository_id == self.repository_id,
                    EmbeddingIndexGeneration.status == current_status,
                    EmbeddingIndexGeneration.source_revision == current_revision
                    if current_revision is not None
                    else EmbeddingIndexGeneration.source_revision.is_(None),
                )
                .values(source_revision=source_revision, status="reconciling")
            )
            if changed.rowcount != 1:
                await self.db.rollback()
                raise RuntimeError("Generation revision transition lost a concurrent state change")
            await self._commit()
            generation.source_revision = source_revision
            generation.status = "reconciling"
        return generation

    async def _transition_generation(
        self,
        generation: EmbeddingIndexGeneration,
        *,
        expected_statuses: set[str],
        **values: Any,
    ) -> None:
        result = await self.db.execute(
            update(EmbeddingIndexGeneration)
            .where(
                EmbeddingIndexGeneration.id == generation.id,
                EmbeddingIndexGeneration.repository_id == self.repository_id,
                EmbeddingIndexGeneration.status.in_(expected_statuses),
            )
            .values(**values)
        )
        if result.rowcount != 1:
            await self.db.rollback()
            raise RuntimeError("Fenced generation state transition rejected")
        for name, value in values.items():
            setattr(generation, name, value)
        await self._commit()

    @staticmethod
    def hash_manifest(repo_path: Path) -> dict[str, str]:
        hashes: dict[str, str] = {}
        for file_path in sorted(repo_path.rglob("*")):
            if not file_path.is_file():
                continue
            relative_path = file_path.relative_to(repo_path)
            if should_ignore_path(relative_path) or not detect_language(str(file_path)):
                continue
            hashes[str(relative_path)] = hashlib.sha256(file_path.read_bytes()).hexdigest()
        return hashes

    @staticmethod
    def _revision(repo_path: Path) -> str | None:
        try:
            return Repo(repo_path).head.commit.hexsha
        except Exception:
            return None

    @staticmethod
    def _is_frozen_revision(repo_path: Path, expected_revision: str) -> bool:
        try:
            repo = Repo(repo_path)
            return repo.head.commit.hexsha == expected_revision and not repo.is_dirty(untracked_files=True)
        except Exception:
            return False

    @staticmethod
    def _snapshot_revision(repo_path: Path, expected_revision: str) -> Path:
        """Materialize committed blobs from an exact Git revision into a private tree."""
        repo = Repo(repo_path)
        commit = repo.commit(expected_revision)
        if commit.hexsha != expected_revision:
            raise RuntimeError("Source snapshot does not match the requested commit")
        snapshot = Path(tempfile.mkdtemp(prefix="codepilot-gemini-snapshot-"))
        try:
            for item in commit.tree.traverse():
                if item.type != "blob":
                    continue
                relative = Path(item.path)
                if should_ignore_path(relative) or not detect_language(item.path):
                    continue
                target = snapshot / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(item.data_stream.read())
                target.chmod(0o444)
            for directory in sorted(snapshot.rglob("*"), reverse=True):
                if directory.is_dir():
                    directory.chmod(0o555)
            snapshot.chmod(0o555)
            return snapshot
        except BaseException:
            GeminiEmbeddingMigrationService._remove_snapshot(snapshot)
            raise

    @staticmethod
    def _remove_snapshot(snapshot: Path) -> None:
        for item in snapshot.rglob("*"):
            try:
                item.chmod(0o700 if item.is_dir() else 0o600)
            except OSError:
                pass
        try:
            snapshot.chmod(0o700)
        except OSError:
            pass
        shutil.rmtree(snapshot, ignore_errors=True)

    @asynccontextmanager
    async def _mutation_guard(self, state_id: uuid.UUID, lease_token: str, lost: asyncio.Event):
        """Hold the PostgreSQL state row lock through a drained Qdrant request."""
        if self.lease_session_factory is None:
            result = await self.db.execute(
                select(EmbeddingIndexFileState)
                .where(
                    EmbeddingIndexFileState.id == state_id,
                    EmbeddingIndexFileState.status == "processing",
                    EmbeddingIndexFileState.lease_token == lease_token,
                    EmbeddingIndexFileState.lease_expires_at > _utcnow(),
                )
                .with_for_update()
            )
            if result.scalar_one_or_none() is None or lost.is_set():
                lost.set()
                raise RuntimeError("Migration file lease was lost before Qdrant mutation")
            yield
            return
        async with self.lease_session_factory() as session:
            pending = await session.execute(
                update(EmbeddingIndexFileState)
                .where(
                    EmbeddingIndexFileState.id == state_id,
                    EmbeddingIndexFileState.status == "processing",
                    EmbeddingIndexFileState.lease_token == lease_token,
                    EmbeddingIndexFileState.lease_expires_at > _utcnow(),
                )
                .values(qdrant_mutation_pending=True)
            )
            if pending.rowcount != 1:
                await session.rollback()
                lost.set()
                raise RuntimeError("Could not fence Qdrant mutation intent")
            await session.commit()
        async with self.lease_session_factory() as session:
            async with session.begin():
                generation_id = await session.scalar(
                    select(EmbeddingIndexFileState.generation_id).where(
                        EmbeddingIndexFileState.id == state_id
                    )
                )
                if generation_id is None:
                    raise RuntimeError("Migration file state disappeared before Qdrant mutation")
                # A generation lock serializes mutations for distinct source versions
                # of the same path as well as workers holding different state rows.
                await session.execute(
                    select(EmbeddingIndexGeneration.id)
                    .where(EmbeddingIndexGeneration.id == generation_id)
                    .with_for_update()
                )
                result = await session.execute(
                    select(EmbeddingIndexFileState)
                    .where(
                        EmbeddingIndexFileState.id == state_id,
                        EmbeddingIndexFileState.status == "processing",
                        EmbeddingIndexFileState.lease_token == lease_token,
                        EmbeddingIndexFileState.lease_expires_at > _utcnow(),
                    )
                    .with_for_update()
                )
                if result.scalar_one_or_none() is None or lost.is_set():
                    lost.set()
                    raise RuntimeError("Migration file lease was lost before Qdrant mutation")
                yield
                cleared = await session.execute(
                    update(EmbeddingIndexFileState)
                    .where(
                        EmbeddingIndexFileState.id == state_id,
                        EmbeddingIndexFileState.status == "processing",
                        EmbeddingIndexFileState.lease_token == lease_token,
                        EmbeddingIndexFileState.qdrant_mutation_pending.is_(True),
                    )
                    .values(qdrant_mutation_pending=False)
                )
                if cleared.rowcount != 1:
                    lost.set()
                    raise RuntimeError("Could not clear completed Qdrant mutation fence")

    async def _assert_lease_owned_by_id(
        self, state_id: uuid.UUID, lease_token: str, lost: asyncio.Event
    ) -> None:
        if lost.is_set():
            raise RuntimeError("Migration file lease was lost")
        if self.lease_session_factory is None:
            return
        async with self.lease_session_factory() as session:
            result = await session.execute(
                select(EmbeddingIndexFileState.id).where(
                    EmbeddingIndexFileState.id == state_id,
                    EmbeddingIndexFileState.status == "processing",
                    EmbeddingIndexFileState.lease_token == lease_token,
                    EmbeddingIndexFileState.lease_expires_at > _utcnow(),
                )
            )
            if result.scalar_one_or_none() is None:
                lost.set()
                raise RuntimeError("Migration file lease was lost")

    async def _fenced_transition(
        self, state_id: uuid.UUID, current_lease_token: str, lost: asyncio.Event, **values: Any
    ) -> None:
        if lost.is_set():
            raise RuntimeError("Migration file lease was lost before state transition")
        predicates = [
                EmbeddingIndexFileState.id == state_id,
                EmbeddingIndexFileState.status == "processing",
                EmbeddingIndexFileState.lease_token == current_lease_token,
                EmbeddingIndexFileState.lease_expires_at > _utcnow(),
        ]
        if values.get("status") != "failed":
            predicates.append(EmbeddingIndexFileState.qdrant_mutation_pending.is_(False))
        result = await self.db.execute(
            update(EmbeddingIndexFileState).where(*predicates).values(**values)
        )
        if result.rowcount != 1:
            await self.db.rollback()
            lost.set()
            raise RuntimeError("Fenced migration state transition rejected")
        await self.db.commit()

    async def _run_qdrant_mutation(
        self,
        state_id: uuid.UUID,
        lease_token: str,
        lost: asyncio.Event,
        function: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        async with self._mutation_guard(state_id, lease_token, lost):
            task = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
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

    @staticmethod
    async def _drained_thread(function: Any, *args: Any) -> Any:
        task = asyncio.create_task(asyncio.to_thread(function, *args))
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

    async def recover_pending_mutation(
        self,
        repo_path: Path,
        *,
        generation_id: uuid.UUID,
        file_path: str,
        source_hash: str,
        intended_source_revision: str,
        indexing_paused: bool,
        writes_drained: bool,
    ) -> dict[str, int | str]:
        """Explicitly reconcile one pending file version against a frozen source snapshot."""
        if not (indexing_paused and writes_drained):
            raise RuntimeError("Qdrant mutation recovery requires indexing paused and writes drained")
        if not intended_source_revision:
            raise RuntimeError("Qdrant mutation recovery requires the intended source revision")
        if not await asyncio.to_thread(
            self._is_frozen_revision, repo_path, intended_source_revision
        ):
            raise RuntimeError("Qdrant mutation recovery requires a clean checkout at the intended revision")
        if self.lease_session_factory is None:
            raise RuntimeError("Qdrant mutation recovery requires PostgreSQL-backed lease sessions")
        snapshot = await asyncio.to_thread(
            self._snapshot_revision, repo_path, intended_source_revision
        )
        try:
            return await self._recover_pending_mutation_snapshot(
                snapshot,
                generation_id=generation_id,
                file_path=file_path,
                source_hash=source_hash,
                intended_source_revision=intended_source_revision,
            )
        finally:
            await asyncio.to_thread(self._remove_snapshot, snapshot)

    async def _recover_pending_mutation_snapshot(
        self,
        snapshot: Path,
        *,
        generation_id: uuid.UUID,
        file_path: str,
        source_hash: str,
        intended_source_revision: str,
    ) -> dict[str, int | str]:
        if len(source_hash) != 64 or any(char not in "0123456789abcdef" for char in source_hash):
            raise ValueError("Recovery requires a lowercase SHA-256 source hash")
        recovery_token = str(uuid.uuid4())
        async with self.lease_session_factory() as session:
            async with session.begin():
                generation = await session.scalar(
                    select(EmbeddingIndexGeneration)
                    .where(
                        EmbeddingIndexGeneration.id == generation_id,
                        EmbeddingIndexGeneration.repository_id == self.repository_id,
                        EmbeddingIndexGeneration.provider == GEMINI_MIGRATION_PROFILE.provider,
                        EmbeddingIndexGeneration.model == GEMINI_MIGRATION_PROFILE.model,
                        EmbeddingIndexGeneration.dimension == GEMINI_MIGRATION_PROFILE.dimension,
                        EmbeddingIndexGeneration.collection_name == GEMINI_MIGRATION_PROFILE.collection_name,
                    )
                    .with_for_update()
                    .execution_options(populate_existing=True)
                )
                if generation is None:
                    raise RuntimeError("The exact Gemini generation was not found")
                if generation.status not in {"backfilling", "reconciling", "failed"}:
                    raise RuntimeError("Mutation recovery is not allowed for a terminal generation")
                if generation.source_revision != intended_source_revision:
                    raise RuntimeError("Recovery source revision does not match the generation")
                state = await session.scalar(
                    select(EmbeddingIndexFileState)
                    .where(
                        EmbeddingIndexFileState.generation_id == generation_id,
                        EmbeddingIndexFileState.repository_id == self.repository_id,
                        EmbeddingIndexFileState.file_path == file_path,
                        EmbeddingIndexFileState.provider == GEMINI_MIGRATION_PROFILE.provider,
                        EmbeddingIndexFileState.model == GEMINI_MIGRATION_PROFILE.model,
                        EmbeddingIndexFileState.dimension == GEMINI_MIGRATION_PROFILE.dimension,
                        EmbeddingIndexFileState.collection_name == GEMINI_MIGRATION_PROFILE.collection_name,
                        EmbeddingIndexFileState.source_hash == source_hash,
                    )
                    .with_for_update()
                    .execution_options(populate_existing=True)
                )
                if state is None or not state.qdrant_mutation_pending:
                    raise RuntimeError("The exact file version has no pending Qdrant mutation")
                if state.status == "processing" and (
                    not state.lease_token or state.lease_expires_at is None
                ):
                    raise RuntimeError("The exact file version has an unverifiable lease")
                if state.lease_expires_at is not None and _aware_utc(state.lease_expires_at) > _utcnow():
                    raise RuntimeError("The exact file version still has an active lease")

                # Lock order matches ordinary mutation guards. The committed pending
                # marker remains set until Qdrant has been inspected and reconciled.
                state.status = "processing"
                state.worker_id = f"recovery:{recovery_token}"
                state.lease_token = recovery_token
                state.lease_expires_at = _utcnow() + timedelta(seconds=self.lease_seconds)
                await session.flush()

                manifest = await asyncio.to_thread(self.hash_manifest, snapshot)
                current_hash = manifest.get(file_path)
                if current_hash == source_hash:
                    chunks = await asyncio.to_thread(self._chunks_for_file, snapshot, file_path)
                    point_ids = self._point_ids(generation_id, file_path, source_hash, chunks)
                    expected_payloads = {
                        point_id: {
                            "repository_id": str(self.repository_id),
                            "migration_generation_id": str(generation_id),
                            "file_path": file_path,
                            "source_file_sha256": source_hash,
                            "chunk_ordinal": ordinal,
                        }
                        for ordinal, point_id in enumerate(point_ids)
                    }
                    existing_ids = await self._drained_thread(
                        self.vector_store.inspect_migration_points, expected_payloads
                    )
                    actual_ids = await self._drained_thread(
                        self.vector_store.list_migration_file_point_ids,
                        str(self.repository_id),
                        str(generation_id),
                        file_path,
                        source_hash,
                    )
                    if not set(actual_ids).issubset(set(point_ids)) or set(actual_ids) != existing_ids:
                        raise RuntimeError("Qdrant contains unexpected or unverifiable points for this file version")
                    missing_ids = [point_id for point_id in point_ids if point_id not in existing_ids]
                    if missing_ids:
                        missing_indexes = [point_ids.index(point_id) for point_id in missing_ids]
                        missing_chunks = [chunks[index] for index in missing_indexes]
                        missing_payloads = [expected_payloads[point_id] for point_id in missing_ids]
                        indexed = await self.vector_store.index_chunks(
                            str(self.repository_id),
                            missing_chunks,
                            point_ids=missing_ids,
                            payload_metadata=missing_payloads,
                            wait=True,
                        )
                        if indexed != len(missing_ids):
                            raise RuntimeError("Recovery upsert count did not match missing points")
                    verified = await asyncio.to_thread(
                        self._verify_file_points, generation, file_path, source_hash, chunks
                    )
                    final_ids = await self._drained_thread(
                        self.vector_store.inspect_migration_points, expected_payloads
                    )
                    if verified != len(point_ids) or final_ids != set(point_ids):
                        raise RuntimeError("Recovered Qdrant upsert could not be verified")
                    final_status = "complete"
                    verified_count = verified
                    result_status = "upserted_or_verified"
                else:
                    affected_ids = await self._drained_thread(
                        self.vector_store.list_migration_file_point_ids,
                        str(self.repository_id),
                        str(generation_id),
                        file_path,
                        source_hash,
                    )
                    if affected_ids:
                        await self._drained_thread(self.vector_store.delete_point_ids, affected_ids)
                        remaining_ids = await self._drained_thread(
                            self.vector_store.count_existing_point_ids, affected_ids
                        )
                        if remaining_ids:
                            raise RuntimeError("Exact stale Qdrant point IDs remain after recovery deletion")
                    remaining_version_points = await asyncio.to_thread(
                        self.vector_store.count_migration_points,
                        str(self.repository_id),
                        str(generation_id),
                        file_path,
                        source_hash,
                    )
                    if remaining_version_points:
                        raise RuntimeError("Exact stale Qdrant file version remains after recovery deletion")
                    final_status = "deleted" if file_path not in manifest else "superseded"
                    verified_count = 0
                    result_status = "deleted_or_verified_absent"

                transition = await session.execute(
                    update(EmbeddingIndexFileState)
                    .where(
                        EmbeddingIndexFileState.id == state.id,
                        EmbeddingIndexFileState.generation_id == generation_id,
                        EmbeddingIndexFileState.repository_id == self.repository_id,
                        EmbeddingIndexFileState.file_path == file_path,
                        EmbeddingIndexFileState.source_hash == source_hash,
                        EmbeddingIndexFileState.status == "processing",
                        EmbeddingIndexFileState.lease_token == recovery_token,
                        EmbeddingIndexFileState.qdrant_mutation_pending.is_(True),
                    )
                    .values(
                        status=final_status,
                        expected_chunk_count=len(point_ids) if current_hash == source_hash else state.expected_chunk_count,
                        verified_chunk_count=verified_count,
                        qdrant_mutation_pending=False,
                        worker_id=None,
                        lease_token=None,
                        lease_expires_at=None,
                        completed_at=_utcnow(),
                        last_error_code=None,
                        updated_at=_utcnow(),
                    )
                )
                if transition.rowcount != 1:
                    raise RuntimeError("Fenced Qdrant recovery state transition rejected")
                return {
                    "generation_id": str(generation_id),
                    "recovered_points": verified_count,
                    "status": result_status,
                }

    async def _load_file_state(
        self, generation_id: uuid.UUID, file_path: str, source_hash: str
    ) -> EmbeddingIndexFileState | None:
        result = await self.db.execute(
            select(EmbeddingIndexFileState).where(
                EmbeddingIndexFileState.generation_id == generation_id,
                EmbeddingIndexFileState.repository_id == self.repository_id,
                EmbeddingIndexFileState.file_path == file_path,
                EmbeddingIndexFileState.provider == self.profile.provider,
                EmbeddingIndexFileState.model == self.profile.model,
                EmbeddingIndexFileState.dimension == self.profile.dimension,
                EmbeddingIndexFileState.collection_name == self.profile.collection_name,
                EmbeddingIndexFileState.source_hash == source_hash,
            )
        )
        return result.scalar_one_or_none()

    async def _ensure_file_state(
        self, generation: EmbeddingIndexGeneration, file_path: str, source_hash: str
    ) -> EmbeddingIndexFileState:
        await self.db.execute(
            select(EmbeddingIndexGeneration.id)
            .where(EmbeddingIndexGeneration.id == generation.id)
            .with_for_update()
        )
        state = await self._load_file_state(generation.id, file_path, source_hash)
        if state is None:
            state = EmbeddingIndexFileState(
                generation_id=generation.id,
                repository_id=self.repository_id,
                file_path=file_path,
                provider=self.profile.provider,
                model=self.profile.model,
                dimension=self.profile.dimension,
                collection_name=self.profile.collection_name,
                source_hash=source_hash,
                status="pending",
            )
            self.db.add(state)
            await self._commit()
        return state

    def _chunks_for_file(self, repo_path: Path, file_path: str) -> list[CodeChunk]:
        source_path = repo_path / file_path
        language = detect_language(str(source_path)) or ""
        return _indexable_chunks(self.chunker.chunk_file(source_path, file_path, language))

    def _point_ids(
        self,
        generation_id: uuid.UUID,
        file_path: str,
        source_hash: str,
        chunks: list[CodeChunk],
    ) -> list[str]:
        ids: list[str] = []
        for ordinal, chunk in enumerate(chunks):
            content_hash = hashlib.sha256(chunk.content.encode()).hexdigest()
            identity = "|".join(
                (
                    str(ordinal),
                    chunk.chunk_type,
                    str(chunk.start_line),
                    str(chunk.end_line),
                    chunk.symbol_name or "",
                    content_hash,
                )
            )
            ids.append(
                deterministic_point_id(
                    str(generation_id),
                    str(self.repository_id),
                    file_path,
                    source_hash,
                    identity,
                )
            )
        return ids

    async def _claim(self, state: EmbeddingIndexFileState) -> str:
        generation_result = await self.db.execute(
            select(EmbeddingIndexGeneration)
            .where(
                EmbeddingIndexGeneration.id == state.generation_id,
                EmbeddingIndexGeneration.repository_id == self.repository_id,
            )
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        generation = generation_result.scalar_one_or_none()
        if generation is None or generation.status not in {"planned", "backfilling", "reconciling"}:
            raise RuntimeError("File claims are closed for this generation state")
        locked = await self.db.execute(
            select(EmbeddingIndexFileState)
            .where(EmbeddingIndexFileState.id == state.id)
            .with_for_update(skip_locked=True)
            .execution_options(populate_existing=True)
        )
        state = locked.scalar_one_or_none()
        if state is None:
            raise RuntimeError("File state is already claimed by another migration worker")
        if state.qdrant_mutation_pending:
            raise RuntimeError(
                "A prior Qdrant mutation has an uncertain outcome; reconcile it before lease transfer"
            )
        now = _utcnow()
        if (
            state.status == "processing"
            and (
                state.lease_expires_at is None
                or _aware_utc(state.lease_expires_at) > now
            )
        ):
            raise RuntimeError("File version is leased by another migration worker")
        state.status = "processing"
        lease_token = str(uuid.uuid4())
        state.attempt_count += 1
        state.worker_id = self.worker_id
        state.lease_token = lease_token
        state.started_at = state.started_at or now
        state.last_attempt_at = now
        state.lease_expires_at = now + timedelta(seconds=self.lease_seconds)
        state.last_error_code = None
        await self._commit()
        return lease_token

    async def _lease_heartbeat(
        self, state_id: uuid.UUID, lease_token: str, stop: asyncio.Event, lost: asyncio.Event
    ) -> None:
        if self.lease_session_factory is None:
            return
        interval = max(0.25, self.lease_seconds / 3)
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), timeout=interval)
                return
            except asyncio.TimeoutError:
                pass
            try:
                async with self.lease_session_factory() as session:
                    result = await session.execute(
                        update(EmbeddingIndexFileState)
                        .where(
                            EmbeddingIndexFileState.id == state_id,
                            EmbeddingIndexFileState.status == "processing",
                            EmbeddingIndexFileState.lease_token == lease_token,
                            EmbeddingIndexFileState.lease_expires_at > _utcnow(),
                        )
                        .values(lease_expires_at=_utcnow() + timedelta(seconds=self.lease_seconds))
                    )
                    await session.commit()
                    if result.rowcount != 1:
                        lost.set()
                        logger.warning("embedding_migration.lease_renewal_lost reason=ownership_changed")
                        return
            except Exception as exc:
                lost.set()
                logger.warning(
                    "embedding_migration.lease_renewal_failed error_type=%s",
                    type(exc).__name__,
                )
                return

    async def _assert_lease_owned(
        self, state: EmbeddingIndexFileState, lease_token: str, lost: asyncio.Event
    ) -> None:
        if lost.is_set():
            raise RuntimeError("Migration file lease was lost")
        if self.lease_session_factory is None:
            if (
                state.lease_token != lease_token
                or _aware_utc(state.lease_expires_at) <= _utcnow()
            ):
                raise RuntimeError("Migration file lease was lost")
            state.lease_expires_at = _utcnow() + timedelta(seconds=self.lease_seconds)
            return
        async with self.lease_session_factory() as session:
            result = await session.execute(
                update(EmbeddingIndexFileState)
                .where(
                    EmbeddingIndexFileState.id == state.id,
                    EmbeddingIndexFileState.status == "processing",
                    EmbeddingIndexFileState.lease_token == lease_token,
                    EmbeddingIndexFileState.lease_expires_at > _utcnow(),
                )
                .values(lease_expires_at=_utcnow() + timedelta(seconds=self.lease_seconds))
            )
            await session.commit()
            if result.rowcount != 1:
                lost.set()
                raise RuntimeError("Migration file lease was lost")

    def _verify_file_points(
        self,
        generation: EmbeddingIndexGeneration,
        file_path: str,
        source_hash: str,
        chunks: list[CodeChunk],
    ) -> int:
        point_ids = self._point_ids(generation.id, file_path, source_hash, chunks)
        if point_ids:
            verified = self.vector_store.verify_migration_points(
                point_ids,
                {
                    "migration_generation_id": str(generation.id),
                    "source_file_sha256": source_hash,
                    "file_path": file_path,
                },
            )
        else:
            verified = 0
        actual = self.vector_store.count_migration_points(
            str(self.repository_id), str(generation.id), file_path, source_hash
        )
        if actual != len(chunks) or verified != len(chunks):
            raise RuntimeError("Per-file Qdrant point count verification failed")
        return verified

    async def _index_file(
        self,
        generation: EmbeddingIndexGeneration,
        repo_path: Path,
        file_path: str,
        source_hash: str,
    ) -> int:
        state = await self._ensure_file_state(generation, file_path, source_hash)
        chunks = await asyncio.to_thread(self._chunks_for_file, repo_path, file_path)
        state.expected_chunk_count = len(chunks)
        if state.status == "complete":
            try:
                verified = await asyncio.to_thread(
                    self._verify_file_points, generation, file_path, source_hash, chunks
                )
                return verified
            except Exception:
                # Keep the durable state unchanged; _claim takes ownership with
                # a new fencing token before any repair upsert is attempted.
                pass

        lease_token = await self._claim(state)
        lease_stop = asyncio.Event()
        lease_lost = asyncio.Event()
        heartbeat = asyncio.create_task(
            self._lease_heartbeat(state.id, lease_token, lease_stop, lease_lost)
        )
        try:
            await self._assert_lease_owned(state, lease_token, lease_lost)
            current_hash = await asyncio.to_thread(
                lambda: hashlib.sha256((repo_path / file_path).read_bytes()).hexdigest()
            )
            if current_hash != source_hash:
                await self._fenced_transition(
                    state.id, lease_token, lease_lost,
                    status="superseded", worker_id=None, lease_token=None,
                    lease_expires_at=None,
                )
                return 0

            # Gemini upserts use stable source-version point IDs. Repeating an
            # upsert safely replaces the same points; pre-deleting creates a race.

            point_ids = self._point_ids(generation.id, file_path, source_hash, chunks)
            payload_metadata = [
                {
                    "migration_generation_id": str(generation.id),
                    "source_file_sha256": source_hash,
                    "chunk_ordinal": ordinal,
                }
                for ordinal in range(len(chunks))
            ]
            if chunks:
                await self._assert_lease_owned(state, lease_token, lease_lost)
                indexed = await self.vector_store.index_chunks(
                    str(self.repository_id),
                    chunks,
                    point_ids=point_ids,
                    payload_metadata=payload_metadata,
                    wait=True,
                    mutation_guard=lambda: self._mutation_guard(state.id, lease_token, lease_lost),
                )
                if indexed != len(chunks):
                    raise RuntimeError("Qdrant upsert count did not match expected chunks")

            verified = await asyncio.to_thread(
                self._verify_file_points, generation, file_path, source_hash, chunks
            )

            final_hash = await asyncio.to_thread(
                lambda: hashlib.sha256((repo_path / file_path).read_bytes()).hexdigest()
            )
            if final_hash != source_hash:
                await self._fenced_transition(
                    state.id, lease_token, lease_lost,
                    status="superseded", worker_id=None, lease_token=None,
                    lease_expires_at=None,
                )
                return verified

            await self._assert_lease_owned(state, lease_token, lease_lost)
            # Old source-version points remain until final frozen-manifest
            # reconciliation; this worker never removes another version's points.

            await self._assert_lease_owned(state, lease_token, lease_lost)
            lease_stop.set()
            await heartbeat
            await self._fenced_transition(
                state.id, lease_token, lease_lost,
                status="complete", expected_chunk_count=len(chunks),
                verified_chunk_count=verified, completed_at=_utcnow(),
                worker_id=None, lease_token=None, lease_expires_at=None,
                last_error_code=None,
            )

            # Historical rows are informational; they are not transitioned by a
            # worker that no longer owns their distinct source-version lease.
            return verified
        except Exception as exc:
            lease_stop.set()
            if not heartbeat.done():
                heartbeat.cancel()
            await asyncio.gather(heartbeat, return_exceptions=True)
            if not lease_lost.is_set():
                try:
                    await self._fenced_transition(
                        state.id, lease_token, lease_lost,
                        status="failed", last_error_code=type(exc).__name__[:128],
                        worker_id=None, lease_token=None, lease_expires_at=None,
                    )
                except RuntimeError:
                    pass
            logger.warning(
                "embedding_migration.file_failed error_type=%s attempt=%d",
                type(exc).__name__,
                state.attempt_count,
            )
            raise
        finally:
            lease_stop.set()
            if not heartbeat.done():
                heartbeat.cancel()
            await asyncio.gather(heartbeat, return_exceptions=True)

    async def _reconcile_deleted_paths(
        self, generation: EmbeddingIndexGeneration, manifest_paths: set[str], *, frozen: bool = False
    ) -> int:
        if not frozen:
            return 0
        result = await self.db.execute(
            select(EmbeddingIndexFileState).where(
                EmbeddingIndexFileState.generation_id == generation.id,
                EmbeddingIndexFileState.repository_id == self.repository_id,
            )
        )
        states = result.scalars().all()
        stale_paths_set = {state.file_path for state in states} - manifest_paths
        if self.legacy_mode:
            remote_paths = await asyncio.to_thread(
                self.vector_store.list_repository_file_paths,
                str(self.repository_id),
            )
            stale_paths_set.update(remote_paths - manifest_paths)
        stale_paths = sorted(stale_paths_set)
        for file_path in stale_paths:
            now = _utcnow()
            if any(
                state.file_path == file_path
                and state.status == "processing"
                and state.lease_expires_at
                and _aware_utc(state.lease_expires_at) > now
                for state in states
            ):
                raise RuntimeError("A deleted path is still leased by a migration worker")
            for state in [item for item in states if item.file_path == file_path]:
                token = await self._claim(state)
                await self._run_qdrant_mutation(
                    state.id, token, asyncio.Event(), self.vector_store.delete_migration_file_version,
                    str(self.repository_id), str(generation.id), file_path, state.source_hash,
                )
                remaining = await asyncio.to_thread(
                    self.vector_store.count_migration_points,
                    str(self.repository_id), str(generation.id), file_path, state.source_hash,
                )
                if remaining:
                    raise RuntimeError("Deleted-file points remain in the migration collection")
                await self._fenced_transition(
                    state.id, token, asyncio.Event(), status="deleted", worker_id=None,
                    lease_token=None, lease_expires_at=None, completed_at=_utcnow(),
                )
        return len(stale_paths)

    async def _reconcile_target_file_versions(
        self, generation: EmbeddingIndexGeneration, manifest: dict[str, str], *, frozen: bool = False
    ) -> None:
        if not frozen:
            return
        versions = await asyncio.to_thread(
            self.vector_store.list_migration_file_versions,
            str(self.repository_id),
            str(generation.id),
        )
        for file_path, source_hash in versions:
            if manifest.get(file_path) == source_hash:
                continue
            state = await self._load_file_state(generation.id, file_path, source_hash)
            if state is None:
                raise RuntimeError("Stale Qdrant version has no durable SQL file state")
            token = await self._claim(state)
            await self._run_qdrant_mutation(
                state.id, token, asyncio.Event(), self.vector_store.delete_migration_file_version,
                str(self.repository_id), str(generation.id), file_path, source_hash,
            )
            remaining = await asyncio.to_thread(
                self.vector_store.count_migration_points,
                str(self.repository_id),
                str(generation.id),
                file_path,
                source_hash,
            )
            if remaining:
                raise RuntimeError("Stale target file-version points remain after reconciliation")
            await self._fenced_transition(
                state.id, token, asyncio.Event(), status="superseded", worker_id=None,
                lease_token=None, lease_expires_at=None,
            )

    async def backfill(
        self,
        repo_path: Path,
        max_reconciliation_passes: int = 3,
        *,
        intended_source_revision: str | None = None,
        indexing_paused: bool = False,
        writes_drained: bool = False,
        final_reconciliation: bool = False,
    ) -> dict[str, int | str]:
        if final_reconciliation:
            if not (intended_source_revision and indexing_paused and writes_drained):
                raise RuntimeError(
                    "Final reconciliation requires an explicit source revision, paused indexing, and drained writes"
                )
            if not intended_source_revision or not await asyncio.to_thread(
                self._is_frozen_revision, repo_path, intended_source_revision
            ):
                raise RuntimeError("Final reconciliation requires a clean checkout at the intended revision")
            snapshot = await asyncio.to_thread(
                self._snapshot_revision, repo_path, intended_source_revision
            )
            try:
                return await self._backfill_impl(
                    snapshot,
                    max_reconciliation_passes,
                    intended_source_revision=intended_source_revision,
                    indexing_paused=indexing_paused,
                    writes_drained=writes_drained,
                    final_reconciliation=True,
                    snapshot_bound=True,
                )
            finally:
                await asyncio.to_thread(self._remove_snapshot, snapshot)
        return await self._backfill_impl(
            repo_path,
            max_reconciliation_passes,
            intended_source_revision=intended_source_revision,
            indexing_paused=indexing_paused,
            writes_drained=writes_drained,
            final_reconciliation=False,
            snapshot_bound=False,
        )

    async def _backfill_impl(
        self,
        repo_path: Path,
        max_reconciliation_passes: int,
        *,
        intended_source_revision: str | None,
        indexing_paused: bool,
        writes_drained: bool,
        final_reconciliation: bool,
        snapshot_bound: bool,
    ) -> dict[str, int | str]:
        revision = intended_source_revision if snapshot_bound else await asyncio.to_thread(self._revision, repo_path)
        if final_reconciliation and not (intended_source_revision and indexing_paused and writes_drained):
            raise RuntimeError(
                "Final reconciliation requires an explicit source revision, paused indexing, and drained writes"
            )
        if intended_source_revision and revision != intended_source_revision:
            raise RuntimeError("Checked-out source revision does not match the intended revision")
        generation = await self.get_or_create_generation(revision)
        if self.legacy_mode:
            await self._require_validated_gemini_generation()
        if generation.status in {"validated", "cutover"}:
            raise RuntimeError("Validated generations are immutable; create an explicit new generation to rebuild")
        if generation.status == "planned" and not self.legacy_mode:
            target_points = await asyncio.to_thread(
                self.vector_store.count_repository_points, str(self.repository_id)
            )
            if target_points:
                raise RuntimeError(
                    "New migration generation requires an empty, explicitly bound target collection"
                )
        await self._transition_generation(
            generation,
            expected_statuses={generation.status},
            status="backfilling",
            started_at=generation.started_at or _utcnow(),
        )

        indexed = 0
        deleted = 0
        try:
            for _pass_number in range(max_reconciliation_passes):
                manifest = await asyncio.to_thread(self.hash_manifest, repo_path)
                for file_path, source_hash in manifest.items():
                    await self._ensure_file_state(generation, file_path, source_hash)
                    indexed += await self._index_file(generation, repo_path, file_path, source_hash)
                deleted += await self._reconcile_deleted_paths(
                    generation, set(manifest), frozen=final_reconciliation
                )
                if not self.legacy_mode:
                    await self._reconcile_target_file_versions(
                        generation, manifest, frozen=final_reconciliation
                    )
                final_manifest = await asyncio.to_thread(self.hash_manifest, repo_path)
                if final_manifest == manifest:
                    break
                await self._transition_generation(
                    generation,
                    expected_statuses={generation.status},
                    status="reconciling",
                    source_revision=(
                        intended_source_revision if snapshot_bound
                        else await asyncio.to_thread(self._revision, repo_path)
                    ),
                )
            else:
                raise RuntimeError("Source manifest changed throughout reconciliation")
        except Exception as exc:
            try:
                await self._transition_generation(
                    generation,
                    expected_statuses={generation.status},
                    status="failed",
                    last_error_code=type(exc).__name__[:128],
                )
            except RuntimeError:
                # A newer terminal generation transition takes precedence.
                pass
            raise

        expected_chunk_count = sum(
            int(state.expected_chunk_count or 0)
            for state in (
                await self.db.execute(
                    select(EmbeddingIndexFileState).where(
                        EmbeddingIndexFileState.generation_id == generation.id,
                        EmbeddingIndexFileState.repository_id == self.repository_id,
                        EmbeddingIndexFileState.status == "complete",
                    )
                )
            ).scalars().all()
        )
        await self._transition_generation(
            generation,
            expected_statuses={generation.status},
            status="reconciling",
            source_revision=(
                intended_source_revision if snapshot_bound
                else await asyncio.to_thread(self._revision, repo_path)
            ),
            eligible_file_count=len(final_manifest),
            complete_file_count=len(final_manifest),
            expected_chunk_count=expected_chunk_count,
            verified_point_count=expected_chunk_count,
        )
        logger.info(
            "embedding_migration.backfill_finished files=%d indexed_points=%d deleted_paths=%d",
            len(final_manifest),
            indexed,
            deleted,
        )
        return {
            "generation_id": str(generation.id),
            "eligible_files": len(final_manifest),
            "verified_points": generation.verified_point_count,
            "deleted_paths": deleted,
        }

    async def _require_validated_gemini_generation(self) -> None:
        result = await self.db.execute(
            select(EmbeddingIndexGeneration).where(
                EmbeddingIndexGeneration.repository_id == self.repository_id,
                EmbeddingIndexGeneration.provider == GEMINI_MIGRATION_PROFILE.provider,
                EmbeddingIndexGeneration.model == GEMINI_MIGRATION_PROFILE.model,
                EmbeddingIndexGeneration.dimension == GEMINI_MIGRATION_PROFILE.dimension,
                EmbeddingIndexGeneration.collection_name == GEMINI_MIGRATION_PROFILE.collection_name,
                EmbeddingIndexGeneration.status == "validated",
            )
        )
        if result.scalars().first() is None:
            raise RuntimeError("Legacy catch-up requires an already validated Gemini generation")

    async def validate(
        self,
        repo_path: Path,
        quality_reviewed: bool = False,
        *,
        intended_source_revision: str | None = None,
        indexing_paused: bool = False,
        writes_drained: bool = False,
    ) -> dict[str, int | str]:
        if not (intended_source_revision and indexing_paused and writes_drained):
            raise RuntimeError(
                "Validation requires an explicit source revision, paused indexing, and drained writes"
            )
        if not await asyncio.to_thread(
            self._is_frozen_revision, repo_path, intended_source_revision
        ):
            raise RuntimeError("Validation requires a clean checkout at the intended cutover revision")
        snapshot = await asyncio.to_thread(
            self._snapshot_revision, repo_path, intended_source_revision
        )
        try:
            return await self._validate_snapshot(
                snapshot,
                quality_reviewed=quality_reviewed,
                intended_source_revision=intended_source_revision,
            )
        finally:
            await asyncio.to_thread(self._remove_snapshot, snapshot)

    async def _validate_snapshot(
        self,
        repo_path: Path,
        *,
        quality_reviewed: bool,
        intended_source_revision: str,
    ) -> dict[str, int | str]:
        result = await self.db.execute(
            select(EmbeddingIndexGeneration)
            .where(
                EmbeddingIndexGeneration.repository_id == self.repository_id,
                EmbeddingIndexGeneration.provider == self.profile.provider,
                EmbeddingIndexGeneration.model == self.profile.model,
                EmbeddingIndexGeneration.dimension == self.profile.dimension,
                EmbeddingIndexGeneration.collection_name == self.profile.collection_name,
            )
            .order_by(EmbeddingIndexGeneration.created_at.desc())
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        generation = result.scalars().first()
        if generation is None:
            raise RuntimeError("No embedding generation exists for the selected source revision")
        if generation.status not in {"reconciling"}:
            raise RuntimeError("Only a reconciled generation can be validated")
        if generation.source_revision != intended_source_revision:
            raise RuntimeError("Generation source revision does not match the intended cutover revision")
        unresolved = await self.db.execute(
            select(EmbeddingIndexFileState.id).where(
                EmbeddingIndexFileState.generation_id == generation.id,
                (EmbeddingIndexFileState.status == "processing")
                | EmbeddingIndexFileState.qdrant_mutation_pending.is_(True),
            )
        )
        if unresolved.first() is not None:
            raise RuntimeError("Generation validation found an active or uncertain file mutation")
        manifest = await asyncio.to_thread(self.hash_manifest, repo_path)
        expected_total = 0
        for file_path, source_hash in manifest.items():
            state = await self._load_file_state(generation.id, file_path, source_hash)
            if state is None or state.status != "complete":
                raise RuntimeError("Generation validation found a missing or incomplete file state")
            chunks = await asyncio.to_thread(self._chunks_for_file, repo_path, file_path)
            if state.expected_chunk_count != len(chunks):
                raise RuntimeError("Generation validation found a changed expected chunk count")
            verified = await asyncio.to_thread(
                self._verify_file_points, generation, file_path, source_hash, chunks
            )
            if verified != len(chunks):
                raise RuntimeError("Generation validation found missing or duplicate points")
            expected_total += len(chunks)

        actual_total = await asyncio.to_thread(
            self.vector_store.count_migration_points,
            str(self.repository_id),
            str(generation.id),
        )
        if actual_total != expected_total:
            raise RuntimeError("Generation validation found unexpected or missing target points")
        if await asyncio.to_thread(self.hash_manifest, repo_path) != manifest:
            raise RuntimeError("Source manifest changed during generation validation")
        # All reads and manifest calculations above use the exact read-only tree
        # materialized from intended_source_revision; the mutable checkout is no
        # longer part of the validation-to-commit window.
        if self.vector_store.vector_dimension != self.profile.dimension:
            raise RuntimeError("Generation vector dimension does not match the selected profile")
        if not quality_reviewed:
            raise RuntimeError("Semantic and hybrid retrieval quality review is required before validation")

        await self._transition_generation(
            generation,
            expected_statuses={"reconciling"},
            status="validated",
            eligible_file_count=len(manifest),
            complete_file_count=len(manifest),
            expected_chunk_count=expected_total,
            verified_point_count=actual_total,
            validated_at=_utcnow(),
            completed_at=generation.completed_at or _utcnow(),
        )
        logger.info(
            "embedding_migration.validation_passed files=%d points=%d",
            len(manifest),
            actual_total,
        )
        return {"generation_id": str(generation.id), "eligible_files": len(manifest), "verified_points": actual_total}
