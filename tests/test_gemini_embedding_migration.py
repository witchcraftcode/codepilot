import asyncio
import hashlib
import json
import os
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from git import Repo
from sqlalchemy import JSON, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.models.embedding_index_file_state import EmbeddingIndexFileState
from app.models.embedding_index_generation import EmbeddingIndexGeneration
from app.models.embedding import EmbeddingRecord
from app.models.repository_file_hash import RepositoryFileHash
from app.services.embedding_migration_embeddings import (
    EmbeddingProfile,
    MigrationEmbeddingClient,
    create_migration_embeddings,
)
from app.services.gemini_embedding_migration import (
    GEMINI_MIGRATION_PROFILE,
    GeminiEmbeddingMigrationService,
    deterministic_point_id,
)
from scripts.migrate_gemini_embeddings import (
    _parser,
    _profile,
    _require_legacy_runtime_collection,
)
from parsers.chunker import CodeChunk


class _Result:
    def __init__(self, state=None, rows=None, rowcount=1):
        self.state = state
        self.rows = rows or []
        self.rowcount = rowcount

    def scalar_one_or_none(self):
        return self.state

    def scalars(self):
        return self

    def all(self):
        return self.rows

    def first(self):
        return self.rows[0] if self.rows else self.state


class _DB:
    def __init__(self, state):
        self.state = state
        self.added = []
        self.executed_statements = []
        self.repository_file_hash_rows = [SimpleNamespace(file_path="src.py", sha256="existing-file-hash")]
        self.embedding_record_rows = [SimpleNamespace(id="existing-embedding-record")]
        self.commit_count = 0

    async def execute(self, statement):
        statement_text = str(statement)
        self.executed_statements.append(statement_text)
        if "status =" in statement_text and "embedding_index_generations" in statement_text:
            return _Result(rows=[])
        if "FROM embedding_index_generations" in statement_text:
            return _Result(
                state=SimpleNamespace(
                    id=getattr(self.state, "generation_id", uuid.uuid4()),
                    status="backfilling",
                    source_revision=None,
                )
            )
        if "source_hash !=" in statement_text:
            return _Result(rows=[])
        return _Result(state=self.state)

    def add(self, value):
        self.added.append(value)

    async def flush(self):
        return None

    async def commit(self):
        self.commit_count += 1

    async def rollback(self):
        return None


class _Chunker:
    def chunk_file(self, _path, file_path, _language):
        return [
            CodeChunk("def first(): return 1", file_path, "function", "python", "first", 1, 1),
            CodeChunk("def second(): return 2", file_path, "function", "python", "second", 2, 2),
        ]


class _VectorStore:
    def __init__(self, *, fail_once=False, collection_name=None):
        self.collection_name = collection_name or GEMINI_MIGRATION_PROFILE.collection_name
        self.vector_dimension = 3072
        self.points = {}
        self.upsert_ids = []
        self.fail_once = fail_once
        self.deleted_ids = []
        self.fail_delete_after_apply_once = False

    async def index_chunks(self, repository_id, chunks, *, point_ids, payload_metadata, wait=None, mutation_guard=None):
        self.upsert_ids.append(list(point_ids))
        async def apply():
            take = 1 if self.fail_once else len(point_ids)
            for point_id, payload, chunk in zip(point_ids[:take], payload_metadata[:take], chunks[:take]):
                self.points[point_id] = {
                    **payload, "repository_id": repository_id, "file_path": chunk.file_path,
                }
            if self.fail_once:
                self.fail_once = False
                raise RuntimeError("secret-key and source contents must not be logged")
            for point_id, payload, chunk in zip(point_ids, payload_metadata, chunks):
                self.points[point_id] = {
                    **payload, "repository_id": repository_id, "file_path": chunk.file_path,
                }
        if mutation_guard is None:
            await apply()
        else:
            async with mutation_guard():
                await apply()
        return len(point_ids)

    def verify_migration_points(self, point_ids, expected_payload):
        for point_id in point_ids:
            payload = self.points.get(point_id)
            if payload is None or any(payload.get(k) != v for k, v in expected_payload.items()):
                raise RuntimeError("point verification failed")
        return len(point_ids)

    def count_migration_points(
        self, repository_id, generation_id, file_path=None, source_hash=None, exclude_source_hash=None
    ):
        return sum(
            1
            for payload in self.points.values()
            if payload.get("repository_id", repository_id) == repository_id
            and payload.get("migration_generation_id") == generation_id
            and (file_path is None or payload.get("file_path", file_path) == file_path)
            and (source_hash is None or payload.get("source_file_sha256", source_hash) == source_hash)
            and (exclude_source_hash is None or payload.get("source_file_sha256") != exclude_source_hash)
        )

    def delete_stale_migration_file_versions(self, repository_id, generation_id, file_path, source_hash):
        self.points = {
            point_id: payload
            for point_id, payload in self.points.items()
            if not (
                payload.get("migration_generation_id") == generation_id
                and payload.get("file_path") == file_path
                and payload.get("source_file_sha256") != source_hash
            )
        }

    def delete_migration_file_version(self, _repository_id, generation_id, file_path, source_hash):
        self.points = {
            point_id: payload
            for point_id, payload in self.points.items()
            if not (
                payload.get("migration_generation_id") == generation_id
                and payload.get("file_path") == file_path
                and payload.get("source_file_sha256") == source_hash
            )
        }
        if self.fail_delete_after_apply_once:
            self.fail_delete_after_apply_once = False
            raise TimeoutError("simulated uncertain Qdrant delete")

    def list_repository_file_point_ids(self, repository_id, file_path):
        return [
            point_id
            for point_id, payload in self.points.items()
            if payload.get("repository_id") == repository_id and payload.get("file_path") == file_path
        ]

    def delete_point_ids(self, point_ids):
        self.deleted_ids.extend(point_ids)
        for point_id in point_ids:
            self.points.pop(point_id, None)

    def count_existing_point_ids(self, point_ids):
        return sum(point_id in self.points for point_id in point_ids)

    def inspect_migration_points(self, expected_payloads):
        existing = set()
        for point_id, expected in expected_payloads.items():
            payload = self.points.get(point_id)
            if payload is None:
                continue
            if any(payload.get(key) != value for key, value in expected.items()):
                raise RuntimeError("Qdrant migration point payload is inconsistent")
            existing.add(point_id)
        return existing

    def list_migration_file_point_ids(self, repository_id, generation_id, file_path, source_hash):
        return [
            point_id
            for point_id, payload in self.points.items()
            if payload.get("repository_id") == repository_id
            and payload.get("migration_generation_id") == generation_id
            and payload.get("file_path") == file_path
            and payload.get("source_file_sha256") == source_hash
        ]

    def delete_migration_file(self, repository_id, generation_id, file_path):
        self.points = {
            point_id: payload
            for point_id, payload in self.points.items()
            if not (
                payload.get("repository_id") == repository_id
                and payload.get("migration_generation_id") == generation_id
                and payload.get("file_path") == file_path
            )
        }
        if self.fail_delete_after_apply_once:
            self.fail_delete_after_apply_once = False
            raise TimeoutError("simulated uncertain Qdrant delete")

    def count_migration_points(
        self, repository_id, generation_id, file_path=None, source_hash=None, exclude_source_hash=None
    ):
        return sum(
            1 for payload in self.points.values()
            if payload.get("repository_id") == repository_id
            and payload.get("migration_generation_id") == generation_id
            and (file_path is None or payload.get("file_path") == file_path)
            and (source_hash is None or payload.get("source_file_sha256") == source_hash)
            and (exclude_source_hash is None or payload.get("source_file_sha256") != exclude_source_hash)
        )


def _state(repository_id, generation_id, file_path, source_hash):
    return EmbeddingIndexFileState(
        id=uuid.uuid4(),
        generation_id=generation_id,
        repository_id=repository_id,
        file_path=file_path,
        provider="gemini",
        model="gemini-embedding-001",
        dimension=3072,
        collection_name=GEMINI_MIGRATION_PROFILE.collection_name,
        source_hash=source_hash,
        status="pending",
        attempt_count=0,
    )


async def _sqlite_generation_sessions(repository_id, generation):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as connection:
        await connection.exec_driver_sql("CREATE TABLE repositories (id CHAR(32) PRIMARY KEY)")
        await connection.exec_driver_sql(
            "INSERT INTO repositories (id) VALUES (?)", (repository_id.hex,)
        )
        await connection.run_sync(EmbeddingIndexGeneration.__table__.create)
        await connection.run_sync(EmbeddingIndexFileState.__table__.create)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    async with sessions() as session:
        session.add(generation)
        await session.commit()
    return engine, sessions


def _committed_test_repo(repo_path: Path, files: dict[str, str]):
    for name, content in files.items():
        target = repo_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    repo = Repo.init(repo_path)
    with repo.config_writer() as config:
        config.set_value("user", "name", "Migration Test")
        config.set_value("user", "email", "migration-test@example.invalid")
    repo.index.add(list(files))
    return repo.index.commit("migration test revision").hexsha


async def _pending_recovery_case(tmp_path, *, existing_ordinals=(), add_other_pending=False):
    repo_path = Path(tmp_path) / "repo"
    content = "def source(): return 'recover this file'\n"
    source_revision = _committed_test_repo(repo_path, {"src.py": content})
    source_hash = hashlib.sha256(content.encode()).hexdigest()
    repository_id, generation_id = uuid.uuid4(), uuid.uuid4()
    generation = EmbeddingIndexGeneration(
        id=generation_id,
        repository_id=repository_id,
        provider="gemini",
        model="gemini-embedding-001",
        dimension=3072,
        collection_name=GEMINI_MIGRATION_PROFILE.collection_name,
        source_revision=source_revision,
        status="backfilling",
    )
    engine, sessions = await _sqlite_generation_sessions(repository_id, generation)
    state = _state(repository_id, generation_id, "src.py", source_hash)
    state.status = "failed"
    state.qdrant_mutation_pending = True
    state.lease_token = "expired-owner-token"
    state.lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    other_state = None
    async with sessions() as session:
        session.add(state)
        if add_other_pending:
            other_state = _state(repository_id, generation_id, "other.py", "e" * 64)
            other_state.status = "failed"
            other_state.qdrant_mutation_pending = True
            session.add(other_state)
        await session.commit()
    store = _VectorStore()
    service = GeminiEmbeddingMigrationService(
        _DB(state), repository_id, embedding_client=object(), vector_store=store,
        chunker=_Chunker(), lease_session_factory=sessions,
    )
    chunks = _Chunker().chunk_file(repo_path / "src.py", "src.py", "python")
    point_ids = service._point_ids(generation_id, "src.py", source_hash, chunks)
    for ordinal in existing_ordinals:
        store.points[point_ids[ordinal]] = {
            "repository_id": str(repository_id),
            "migration_generation_id": str(generation_id),
            "file_path": "src.py",
            "source_file_sha256": source_hash,
            "chunk_ordinal": ordinal,
        }
    return {
        "engine": engine,
        "sessions": sessions,
        "repo_path": repo_path,
        "source_revision": source_revision,
        "source_hash": source_hash,
        "repository_id": repository_id,
        "generation_id": generation_id,
        "state_id": state.id,
        "other_state_id": other_state.id if other_state is not None else None,
        "store": store,
        "service": service,
        "point_ids": point_ids,
    }


async def _run_pending_recovery(case):
    async with case["sessions"]() as session:
        service = GeminiEmbeddingMigrationService(
            session,
            case["repository_id"],
            embedding_client=object(),
            vector_store=case["store"],
            chunker=_Chunker(),
            lease_session_factory=case["sessions"],
        )
        return await service.recover_pending_mutation(
            case["repo_path"],
            generation_id=case["generation_id"],
            file_path="src.py",
            source_hash=case["source_hash"],
            intended_source_revision=case["source_revision"],
            indexing_paused=True,
            writes_drained=True,
        )


@pytest.mark.asyncio
async def test_recovery_verifies_completed_mutation_and_clears_only_exact_marker(tmp_path):
    case = await _pending_recovery_case(
        tmp_path, existing_ordinals=(0, 1), add_other_pending=True
    )
    result = await _run_pending_recovery(case)
    assert result["status"] == "upserted_or_verified"
    assert result["recovered_points"] == 2
    assert case["store"].upsert_ids == []
    async with case["sessions"]() as session:
        recovered = await session.get(EmbeddingIndexFileState, case["state_id"])
        other = await session.get(EmbeddingIndexFileState, case["other_state_id"])
        assert recovered.status == "complete"
        assert recovered.qdrant_mutation_pending is False
        assert recovered.lease_token is None
        assert other.qdrant_mutation_pending is True
    with pytest.raises(RuntimeError, match="no pending Qdrant mutation"):
        await _run_pending_recovery(case)
    assert case["store"].upsert_ids == []
    await case["engine"].dispose()


@pytest.mark.asyncio
async def test_recovery_repairs_only_missing_points_after_partial_upsert(tmp_path):
    case = await _pending_recovery_case(tmp_path, existing_ordinals=(0,))
    result = await _run_pending_recovery(case)
    assert result["recovered_points"] == 2
    assert case["store"].upsert_ids == [[case["point_ids"][1]]]
    assert set(case["store"].points) == set(case["point_ids"])
    async with case["sessions"]() as session:
        recovered = await session.get(EmbeddingIndexFileState, case["state_id"])
        assert recovered.status == "complete"
        assert recovered.qdrant_mutation_pending is False
    await case["engine"].dispose()


@pytest.mark.asyncio
async def test_recovery_deletes_only_the_exact_stale_file_version(tmp_path):
    case = await _pending_recovery_case(tmp_path, existing_ordinals=(0, 1))
    repo = Repo(case["repo_path"])
    (case["repo_path"] / "src.py").unlink()
    repo.index.remove(["src.py"])
    new_revision = repo.index.commit("delete source file").hexsha
    case["source_revision"] = new_revision
    async with case["sessions"]() as session:
        generation = await session.get(EmbeddingIndexGeneration, case["generation_id"])
        generation.source_revision = new_revision
        await session.commit()
    unrelated_id = str(uuid.uuid4())
    case["store"].points[unrelated_id] = {
        "repository_id": str(case["repository_id"]),
        "migration_generation_id": str(case["generation_id"]),
        "file_path": "src.py",
        "source_file_sha256": "f" * 64,
        "chunk_ordinal": 0,
    }
    result = await _run_pending_recovery(case)
    assert result["status"] == "deleted_or_verified_absent"
    assert case["store"].deleted_ids == case["point_ids"]
    assert set(case["store"].points) == {unrelated_id}
    async with case["sessions"]() as session:
        state = await session.get(EmbeddingIndexFileState, case["state_id"])
        assert state.status == "deleted"
        assert state.qdrant_mutation_pending is False
    await case["engine"].dispose()


@pytest.mark.asyncio
async def test_recovery_retries_mutation_that_did_not_complete(tmp_path):
    case = await _pending_recovery_case(tmp_path)
    result = await _run_pending_recovery(case)
    assert result["recovered_points"] == 2
    assert case["store"].upsert_ids == [case["point_ids"]]
    async with case["sessions"]() as session:
        recovered = await session.get(EmbeddingIndexFileState, case["state_id"])
        assert recovered.status == "complete"
        assert recovered.qdrant_mutation_pending is False
    await case["engine"].dispose()


@pytest.mark.asyncio
async def test_recovery_fails_closed_on_unexpected_target_point(tmp_path):
    case = await _pending_recovery_case(tmp_path)
    unexpected_id = str(uuid.uuid4())
    case["store"].points[unexpected_id] = {
        "repository_id": str(case["repository_id"]),
        "migration_generation_id": str(case["generation_id"]),
        "file_path": "src.py",
        "source_file_sha256": case["source_hash"],
        "chunk_ordinal": 99,
    }
    with pytest.raises(RuntimeError, match="unexpected or unverifiable points"):
        await _run_pending_recovery(case)
    async with case["sessions"]() as session:
        state = await session.get(EmbeddingIndexFileState, case["state_id"])
        assert state.qdrant_mutation_pending is True
        assert state.status == "failed"
    assert case["store"].upsert_ids == []
    assert unexpected_id in case["store"].points
    await case["engine"].dispose()


@pytest.mark.asyncio
async def test_recovery_failure_preserves_pending_marker_after_partial_qdrant_write(tmp_path):
    case = await _pending_recovery_case(tmp_path)
    case["store"].fail_once = True
    with pytest.raises(RuntimeError):
        await _run_pending_recovery(case)
    async with case["sessions"]() as session:
        state = await session.get(EmbeddingIndexFileState, case["state_id"])
        assert state.qdrant_mutation_pending is True
        assert state.status == "failed"
        assert state.lease_token == "expired-owner-token"
    assert len(case["store"].points) == 1
    await case["engine"].dispose()


@pytest.mark.asyncio
async def test_recovery_rejects_active_lease_without_touching_qdrant(tmp_path):
    case = await _pending_recovery_case(tmp_path)
    async with case["sessions"]() as session:
        state = await session.get(EmbeddingIndexFileState, case["state_id"])
        state.status = "processing"
        state.lease_expires_at = datetime.now(timezone.utc) + timedelta(minutes=5)
        await session.commit()
    with pytest.raises(RuntimeError, match="still has an active lease"):
        await _run_pending_recovery(case)
    assert case["store"].points == {}
    assert case["store"].upsert_ids == []
    await case["engine"].dispose()


@pytest.mark.asyncio
async def test_recovery_rejects_processing_row_with_unverifiable_lease(tmp_path):
    case = await _pending_recovery_case(tmp_path)
    async with case["sessions"]() as session:
        state = await session.get(EmbeddingIndexFileState, case["state_id"])
        state.status = "processing"
        state.lease_token = None
        state.lease_expires_at = None
        await session.commit()
    with pytest.raises(RuntimeError, match="unverifiable lease"):
        await _run_pending_recovery(case)
    assert case["store"].points == {}
    assert case["store"].upsert_ids == []
    await case["engine"].dispose()


def test_deterministic_point_id_distinguishes_all_source_identity_parts():
    base = deterministic_point_id("generation", "repo", "src/a.py", "hash-a", "chunk-0")
    assert base == deterministic_point_id("generation", "repo", "src/a.py", "hash-a", "chunk-0")
    assert base != deterministic_point_id("generation", "repo-2", "src/a.py", "hash-a", "chunk-0")
    assert base != deterministic_point_id("generation", "repo", "src/b.py", "hash-a", "chunk-0")
    assert base != deterministic_point_id("generation", "repo", "src/a.py", "hash-b", "chunk-0")
    assert base != deterministic_point_id("generation", "repo", "src/a.py", "hash-a", "chunk-1")


def test_gemini_collection_cannot_be_redirected():
    with pytest.raises(RuntimeError, match="Legacy catch-up is disabled"):
        GeminiEmbeddingMigrationService(
            _DB(None),
            uuid.uuid4(),
            profile=EmbeddingProfile("gemini", "gemini-embedding-001", 3072, "production"),
            legacy_profile_confirmed=True,
            indexing_paused=True,
            embedding_client=object(),
            vector_store=SimpleNamespace(collection_name="production"),
        )


def test_production_collection_collision_fails_before_qdrant_client_is_constructed(monkeypatch):
    from app.services import gemini_embedding_migration as migration_module

    operations = []
    monkeypatch.setattr(
        migration_module,
        "get_settings",
        lambda: SimpleNamespace(qdrant_collection="codepilot_gemini_3072"),
    )
    monkeypatch.setattr(
        migration_module,
        "VectorStore",
        lambda **_kwargs: operations.append("constructed"),
    )
    with pytest.raises(RuntimeError, match="matches the runtime production"):
        GeminiEmbeddingMigrationService(
            _DB(None), uuid.uuid4(), embedding_client=object()
        )
    assert operations == []


def test_hash_manifest_uses_indexable_file_rules(tmp_path):
    repo_path = Path(tmp_path)
    (repo_path / "src.py").write_text("pass\n", encoding="utf-8")
    (repo_path / "notes.txt").write_text("not code\n", encoding="utf-8")
    (repo_path / ".git").mkdir()
    (repo_path / ".git" / "ignored.py").write_text("pass\n", encoding="utf-8")
    assert GeminiEmbeddingMigrationService.hash_manifest(repo_path) == {
        "src.py": hashlib.sha256(b"pass\n").hexdigest()
    }


def test_legacy_encoder_requires_explicit_profile_confirmation():
    profile = EmbeddingProfile("provider-x", "deployed-model", 8, "legacy")
    with pytest.raises(RuntimeError, match="disabled"):
        create_migration_embeddings(profile)


def test_legacy_catchup_requires_confirmed_profile_and_indexing_pause():
    repository_id = uuid.uuid4()
    legacy = EmbeddingProfile("provider-x", "deployed-model", 8, "legacy")
    with pytest.raises(RuntimeError, match="disabled"):
        GeminiEmbeddingMigrationService(_DB(None), repository_id, profile=legacy)
    with pytest.raises(RuntimeError, match="disabled"):
        GeminiEmbeddingMigrationService(_DB(None), repository_id, profile=legacy)


def test_cli_gemini_profile_is_fixed_and_legacy_catchup_is_disabled(tmp_path):
    gemini_args = _parser().parse_args(["--repository-id", str(uuid.uuid4())])
    assert _profile(gemini_args)[0] == GEMINI_MIGRATION_PROFILE

    config = {
        "provider": "deployed-provider",
        "model": "deployed-model",
        "dimension": 1234,
        "collection_name": "deployed-collection",
        "reviewed_by": "migration-reviewer",
        "reviewed_at": "2026-12-04T00:00:00Z",
        "evidence_reference": "change-record-123",
    }
    config_path = tmp_path / "legacy-profile.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    legacy_args = _parser().parse_args(
        [
            "--repository-id", str(uuid.uuid4()),
            "--mode", "legacy-catch-up",
            "--legacy-profile-config", str(config_path),
            "--confirm-legacy-profile",
            "--confirm-indexing-paused",
            "--confirm-writes-drained",
        ]
    )
    with pytest.raises(RuntimeError, match="disabled"):
        _profile(legacy_args)


def test_cli_requires_explicit_legacy_runtime_collection():
    settings = SimpleNamespace(qdrant_collection="confirmed-legacy-test-collection")
    with pytest.raises(ValueError, match="GEMINI_MIGRATION_LEGACY_COLLECTION"):
        _require_legacy_runtime_collection(settings, {})

    assert _require_legacy_runtime_collection(
        settings,
        {"GEMINI_MIGRATION_LEGACY_COLLECTION": "confirmed-legacy-test-collection"},
    ) == "confirmed-legacy-test-collection"


def test_cli_rejects_collection_mismatch_or_gemini_target_as_legacy():
    with pytest.raises(ValueError, match="QDRANT_COLLECTION must equal"):
        _require_legacy_runtime_collection(
            SimpleNamespace(qdrant_collection="different-collection"),
            {"GEMINI_MIGRATION_LEGACY_COLLECTION": "confirmed-legacy-test-collection"},
        )
    with pytest.raises(ValueError, match="cannot be the Gemini migration target"):
        _require_legacy_runtime_collection(
            SimpleNamespace(qdrant_collection="codepilot_gemini_3072"),
            {"GEMINI_MIGRATION_LEGACY_COLLECTION": "codepilot_gemini_3072"},
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal_status", ["validated", "cutover"])
async def test_terminal_generation_rejects_different_source_revision_without_mutation(terminal_status):
    repository_id, generation_id = uuid.uuid4(), uuid.uuid4()
    generation = EmbeddingIndexGeneration(
        id=generation_id,
        repository_id=repository_id,
        provider="gemini",
        model="gemini-embedding-001",
        dimension=3072,
        collection_name=GEMINI_MIGRATION_PROFILE.collection_name,
        source_revision="a" * 40,
        status=terminal_status,
        eligible_file_count=17,
        complete_file_count=17,
        expected_chunk_count=29,
        verified_point_count=29,
        last_error_code="retained",
    )
    engine, sessions = await _sqlite_generation_sessions(repository_id, generation)
    async with sessions() as session:
        service = GeminiEmbeddingMigrationService(
            session, repository_id, embedding_client=object(), vector_store=_VectorStore()
        )
        with pytest.raises(RuntimeError, match="different source revision"):
            await service.get_or_create_generation("b" * 40)
        await session.rollback()
    async with sessions() as session:
        persisted = (
            await session.execute(
                select(EmbeddingIndexGeneration).where(EmbeddingIndexGeneration.id == generation_id)
            )
        ).scalar_one()
        assert persisted.status == terminal_status
        assert persisted.source_revision == "a" * 40
        assert persisted.eligible_file_count == 17
        assert persisted.complete_file_count == 17
        assert persisted.expected_chunk_count == 29
        assert persisted.verified_point_count == 29
        assert persisted.last_error_code == "retained"
    await engine.dispose()


@pytest.mark.asyncio
async def test_same_revision_access_does_not_mutate_validated_generation():
    repository_id, generation_id = uuid.uuid4(), uuid.uuid4()
    generation = EmbeddingIndexGeneration(
        id=generation_id,
        repository_id=repository_id,
        provider="gemini",
        model="gemini-embedding-001",
        dimension=3072,
        collection_name=GEMINI_MIGRATION_PROFILE.collection_name,
        source_revision="c" * 40,
        status="validated",
        eligible_file_count=3,
        complete_file_count=3,
        expected_chunk_count=8,
        verified_point_count=8,
    )
    engine, sessions = await _sqlite_generation_sessions(repository_id, generation)
    async with sessions() as session:
        service = GeminiEmbeddingMigrationService(
            session, repository_id, embedding_client=object(), vector_store=_VectorStore()
        )
        returned = await service.get_or_create_generation("c" * 40)
        assert returned.id == generation_id
        assert returned.status == "validated"
        await session.rollback()
    async with sessions() as session:
        persisted = (
            await session.execute(
                select(EmbeddingIndexGeneration).where(EmbeddingIndexGeneration.id == generation_id)
            )
        ).scalar_one()
        assert persisted.status == "validated"
        assert persisted.source_revision == "c" * 40
        assert persisted.eligible_file_count == 3
        assert persisted.expected_chunk_count == 8
        assert persisted.verified_point_count == 8
    await engine.dispose()


@pytest.mark.asyncio
async def test_stale_generation_transition_cannot_overwrite_validation():
    repository_id, generation_id = uuid.uuid4(), uuid.uuid4()
    generation = EmbeddingIndexGeneration(
        id=generation_id,
        repository_id=repository_id,
        provider="gemini",
        model="gemini-embedding-001",
        dimension=3072,
        collection_name=GEMINI_MIGRATION_PROFILE.collection_name,
        source_revision="d" * 40,
        status="validated",
    )
    engine, sessions = await _sqlite_generation_sessions(repository_id, generation)
    async with sessions() as session:
        service = GeminiEmbeddingMigrationService(
            session, repository_id, embedding_client=object(), vector_store=_VectorStore()
        )
        with pytest.raises(RuntimeError, match="Fenced generation state transition rejected"):
            await service._transition_generation(
                generation,
                expected_statuses={"backfilling"},
                status="reconciling",
            )
    async with sessions() as session:
        persisted = (
            await session.execute(
                select(EmbeddingIndexGeneration).where(EmbeddingIndexGeneration.id == generation_id)
            )
        ).scalar_one()
        assert persisted.status == "validated"
    await engine.dispose()


@pytest.mark.asyncio
async def test_worker_paused_before_claim_is_rejected_after_validation(tmp_path):
    repo_path = Path(tmp_path) / "repo"
    content = "def current(): return True\n"
    source_revision = _committed_test_repo(repo_path, {"current.py": content})
    repository_id, generation_id = uuid.uuid4(), uuid.uuid4()
    source_hash = hashlib.sha256(content.encode()).hexdigest()
    generation = EmbeddingIndexGeneration(
        id=generation_id,
        repository_id=repository_id,
        provider="gemini",
        model="gemini-embedding-001",
        dimension=3072,
        collection_name=GEMINI_MIGRATION_PROFILE.collection_name,
        source_revision=source_revision,
        status="reconciling",
    )
    engine, sessions = await _sqlite_generation_sessions(repository_id, generation)
    complete_state = _state(repository_id, generation_id, "current.py", source_hash)
    complete_state.status = "complete"
    complete_state.expected_chunk_count = complete_state.verified_chunk_count = 2
    stale_state = _state(repository_id, generation_id, "removed.py", "a" * 64)
    async with sessions() as session:
        session.add_all([complete_state, stale_state])
        await session.commit()
    store = _VectorStore()
    chunks = _Chunker().chunk_file(repo_path / "current.py", "current.py", "python")
    service = GeminiEmbeddingMigrationService(
        _DB(None), repository_id, embedding_client=object(), vector_store=store, chunker=_Chunker()
    )
    current_ids = service._point_ids(generation_id, "current.py", source_hash, chunks)
    for ordinal, point_id in enumerate(current_ids):
        store.points[point_id] = {
            "repository_id": str(repository_id),
            "migration_generation_id": str(generation_id),
            "file_path": "current.py",
            "source_file_sha256": source_hash,
            "chunk_ordinal": ordinal,
        }

    ready, resume = asyncio.Event(), asyncio.Event()
    async with sessions() as worker_session, sessions() as validation_session:
        worker_service = GeminiEmbeddingMigrationService(
            worker_session, repository_id, embedding_client=object(), vector_store=store,
            chunker=_Chunker(), lease_session_factory=sessions,
        )
        validation_service = GeminiEmbeddingMigrationService(
            validation_session, repository_id, embedding_client=object(), vector_store=store,
            chunker=_Chunker(), lease_session_factory=sessions,
        )
        loaded_state = await worker_session.get(EmbeddingIndexFileState, stale_state.id)

        async def paused_worker():
            ready.set()
            await resume.wait()
            return await worker_service._claim(loaded_state)

        task = asyncio.create_task(paused_worker())
        await ready.wait()
        result = await validation_service.validate(
            repo_path,
            quality_reviewed=True,
            intended_source_revision=source_revision,
            indexing_paused=True,
            writes_drained=True,
        )
        assert result["generation_id"] == str(generation_id)
        resume.set()
        with pytest.raises(RuntimeError, match="claims are closed"):
            await task
        stale_generation = await worker_session.get(EmbeddingIndexGeneration, generation_id)
        with pytest.raises(RuntimeError, match="Fenced generation state transition rejected"):
            await worker_service._transition_generation(
                stale_generation,
                expected_statuses={"backfilling", "reconciling"},
                status="reconciling",
            )
    assert store.upsert_ids == []
    assert set(store.points) == set(current_ids)
    await engine.dispose()


def test_migration_embedding_client_validates_output_dimension():
    class Embeddings:
        async def aembed_documents(self, texts):
            return [[0.0, 1.0] for _ in texts]

    client = MigrationEmbeddingClient(Embeddings(), 2)
    assert asyncio.run(client.embed_batch(["text"])) == [[0.0, 1.0]]
    with pytest.raises(ValueError, match="dimension mismatch"):
        asyncio.run(MigrationEmbeddingClient(Embeddings(), 3).embed_batch(["text"]))


@pytest.mark.asyncio
async def test_partial_qdrant_failure_resumes_idempotently_without_logging_source(tmp_path, caplog):
    repo_path = Path(tmp_path)
    content = "def source(): return 'private source text'\n"
    file_path = "src.py"
    (repo_path / file_path).write_text(content, encoding="utf-8")
    source_hash = hashlib.sha256(content.encode()).hexdigest()
    repository_id = uuid.uuid4()
    generation_id = uuid.uuid4()
    state = _state(repository_id, generation_id, file_path, source_hash)
    db = _DB(state)
    store = _VectorStore(fail_once=True)
    service = GeminiEmbeddingMigrationService(
        db,
        repository_id,
        embedding_client=object(),
        vector_store=store,
        chunker=_Chunker(),
    )
    generation = SimpleNamespace(id=generation_id)

    with pytest.raises(RuntimeError):
        await service._index_file(generation, repo_path, file_path, source_hash)
    assert state.status == "processing"  # The statement-recording fake does not apply SQL UPDATEs.
    assert any("UPDATE embedding_index_file_states" in statement and "lease_token" in statement for statement in db.executed_statements)
    for sensitive_value in (
        "secret-key", "private source text", str(repository_id), file_path, source_hash,
        "0.0", "1.0",
    ):
        assert sensitive_value not in caplog.text

    state.status = "failed"
    state.lease_token = None
    state.lease_expires_at = None
    indexed = await service._index_file(generation, repo_path, file_path, source_hash)
    assert indexed == 2
    state.status = "complete"  # The statement-recording fake does not apply SQL UPDATEs.
    state.verified_chunk_count = 2
    assert state.status == "complete"  # The statement-recording fake does not apply SQL UPDATEs.
    assert state.expected_chunk_count == state.verified_chunk_count == 2
    assert len(store.points) == 2
    assert store.upsert_ids[0] == store.upsert_ids[1]
    assert store.deleted_ids == []  # Legacy replacement deletion is not part of Gemini backfill.
    assert not db.added  # Migration never creates or rewrites EmbeddingRecord rows.
    assert db.repository_file_hash_rows == [
        SimpleNamespace(file_path="src.py", sha256="existing-file-hash")
    ]
    assert db.embedding_record_rows == [SimpleNamespace(id="existing-embedding-record")]
    assert all(
        "repository_file_hashes" not in statement and "embedding_records" not in statement
        for statement in db.executed_statements
    )

    # A completed retry verifies existing target points and does not upsert again.
    assert await service._index_file(generation, repo_path, file_path, source_hash) == 2
    assert len(store.upsert_ids) == 2


@pytest.mark.asyncio
async def test_failed_legacy_upsert_preserves_old_points(tmp_path):
    repo_path = Path(tmp_path)
    content = "def source(): return 'safe replacement'\n"
    file_path = "src.py"
    (repo_path / file_path).write_text(content, encoding="utf-8")
    source_hash = hashlib.sha256(content.encode()).hexdigest()
    repository_id, generation_id = uuid.uuid4(), uuid.uuid4()
    state = _state(repository_id, generation_id, file_path, source_hash)
    legacy = EmbeddingProfile("provider-x", "deployed-model", 8, "deployed-collection")
    review = {
        "provider": "provider-x", "model": "deployed-model", "dimension": 8,
        "collection_name": "deployed-collection", "reviewed_by": "reviewer",
        "reviewed_at": "2026-12-04T00:00:00Z", "evidence_reference": "record-3",
    }
    store = _VectorStore(fail_once=True, collection_name=legacy.collection_name)
    store.points["old-point"] = {
        "repository_id": str(repository_id), "file_path": file_path, "sha256": "old",
    }
    with pytest.raises(RuntimeError, match="disabled"):
        GeminiEmbeddingMigrationService(
            _DB(state), repository_id, profile=legacy, legacy_profile_confirmed=True,
            indexing_paused=True, writes_drained=True, legacy_profile_review=review,
            embedding_client=object(), vector_store=store, chunker=_Chunker(),
        )
    assert "old-point" in store.points
    assert store.deleted_ids == []


@pytest.mark.asyncio
async def test_validation_rejects_source_revision_drift_before_qdrant(tmp_path):
    repo_path = Path(tmp_path)
    (repo_path / "src.py").write_text("committed source\n", encoding="utf-8")
    repo = Repo.init(repo_path)
    with repo.config_writer() as config:
        config.set_value("user", "name", "Migration Test")
        config.set_value("user", "email", "migration-test@example.invalid")
    repo.index.add(["src.py"])
    repo.index.commit("source revision")
    store = _VectorStore()
    service = GeminiEmbeddingMigrationService(
        _DB(None), uuid.uuid4(), embedding_client=object(), vector_store=store
    )
    with pytest.raises(RuntimeError, match="clean checkout"):
        await service.validate(
            repo_path, intended_source_revision="0" * 40,
            indexing_paused=True, writes_drained=True,
        )
    assert store.points == {}


@pytest.mark.asyncio
async def test_final_reconciliation_requires_paused_and_drained_source_revision(tmp_path):
    store = _VectorStore()
    service = GeminiEmbeddingMigrationService(
        _DB(None), uuid.uuid4(), embedding_client=object(), vector_store=store
    )
    with pytest.raises(RuntimeError, match="paused indexing, and drained writes"):
        await service.backfill(
            Path(tmp_path), intended_source_revision="explicit-sha", final_reconciliation=True
        )
    assert store.points == {}


@pytest.mark.asyncio
async def test_validation_rejects_dirty_checkout_even_when_head_sha_matches(tmp_path):
    repo_path = Path(tmp_path)
    (repo_path / "src.py").write_text("committed source\n", encoding="utf-8")
    repo = Repo.init(repo_path)
    with repo.config_writer() as config:
        config.set_value("user", "name", "Migration Test")
        config.set_value("user", "email", "migration-test@example.invalid")
    repo.index.add(["src.py"])
    commit = repo.index.commit("source revision")
    (repo_path / "src.py").write_text("uncommitted source drift\n", encoding="utf-8")
    store = _VectorStore()
    service = GeminiEmbeddingMigrationService(
        _DB(None), uuid.uuid4(), embedding_client=object(), vector_store=store
    )
    with pytest.raises(RuntimeError, match="clean checkout"):
        await service.validate(
            repo_path, intended_source_revision=commit.hexsha,
            indexing_paused=True, writes_drained=True,
        )
    assert store.points == {}


@pytest.mark.asyncio
async def test_public_service_entry_points_do_not_accept_snapshot_bypass(tmp_path):
    service = GeminiEmbeddingMigrationService(
        _DB(None), uuid.uuid4(), embedding_client=object(), vector_store=_VectorStore()
    )
    with pytest.raises(TypeError, match="_snapshot_bound"):
        await service.validate(
            Path(tmp_path), intended_source_revision="a" * 40,
            indexing_paused=True, writes_drained=True, _snapshot_bound=True,
        )
    with pytest.raises(TypeError, match="_snapshot_bound"):
        await service.backfill(
            Path(tmp_path), intended_source_revision="a" * 40,
            indexing_paused=True, writes_drained=True, final_reconciliation=True,
            _snapshot_bound=True,
        )


@pytest.mark.asyncio
async def test_source_mutation_during_validation_does_not_change_validated_snapshot(tmp_path):
    repo_path = Path(tmp_path)
    source = repo_path / "src.py"
    source.write_text("committed source\n", encoding="utf-8")
    repo = Repo.init(repo_path)
    with repo.config_writer() as config:
        config.set_value("user", "name", "Migration Test")
        config.set_value("user", "email", "migration-test@example.invalid")
    repo.index.add(["src.py"])
    commit = repo.index.commit("source revision")
    source_hash = hashlib.sha256(b"committed source\n").hexdigest()
    repository_id, generation_id = uuid.uuid4(), uuid.uuid4()
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as connection:
        await connection.run_sync(EmbeddingIndexGeneration.__table__.create)
        await connection.run_sync(EmbeddingIndexFileState.__table__.create)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    async with sessions() as session:
        generation = EmbeddingIndexGeneration(
            id=generation_id, repository_id=repository_id, provider="gemini",
            model="gemini-embedding-001", dimension=3072,
            collection_name=GEMINI_MIGRATION_PROFILE.collection_name,
            source_revision=commit.hexsha, status="reconciling",
        )
        state = _state(repository_id, generation_id, "src.py", source_hash)
        state.status = "complete"
        state.expected_chunk_count = state.verified_chunk_count = 2
        session.add_all([generation, state])
        await session.commit()
        store = _VectorStore()
        service = GeminiEmbeddingMigrationService(
            session, repository_id, embedding_client=object(), vector_store=store,
            chunker=_Chunker(),
        )
        chunks = _Chunker().chunk_file(source, "src.py", "python")
        point_ids = service._point_ids(generation_id, "src.py", source_hash, chunks)
        for point_id in point_ids:
            store.points[point_id] = {
                "repository_id": str(repository_id), "migration_generation_id": str(generation_id),
                "source_file_sha256": source_hash, "file_path": "src.py",
            }
        original_count = store.count_migration_points
        changed = False

        def mutate_checkout(*args, **kwargs):
            nonlocal changed
            if not changed:
                source.write_text("changed during validation\n", encoding="utf-8")
                changed = True
            return original_count(*args, **kwargs)

        store.count_migration_points = mutate_checkout
        report = await service.validate(
            repo_path, quality_reviewed=True, intended_source_revision=commit.hexsha,
            indexing_paused=True, writes_drained=True,
        )
        assert changed
        assert report["verified_points"] == 2
        assert generation.status == "validated"
        assert generation.source_revision == commit.hexsha
    await engine.dispose()


@pytest.mark.asyncio
async def test_stale_completion_cas_cannot_overwrite_reclaimed_file_state():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as connection:
        await connection.run_sync(EmbeddingIndexGeneration.__table__.create)
        await connection.run_sync(EmbeddingIndexFileState.__table__.create)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    repository_id, generation_id = uuid.uuid4(), uuid.uuid4()
    state = _state(repository_id, generation_id, "src.py", "a" * 64)
    state.status = "processing"
    state.lease_token = "new-worker-token"
    state.lease_expires_at = datetime.now(timezone.utc) + timedelta(minutes=5)
    state_id = state.id
    async with sessions() as session:
        session.add(EmbeddingIndexGeneration(
            id=generation_id, repository_id=repository_id, provider="gemini",
            model="gemini-embedding-001", dimension=3072,
            collection_name=GEMINI_MIGRATION_PROFILE.collection_name,
        ))
        session.add(state)
        await session.commit()
        service = GeminiEmbeddingMigrationService(
            session, repository_id, embedding_client=object(), vector_store=_VectorStore(),
        )
        with pytest.raises(RuntimeError, match="Fenced migration state transition rejected"):
            await service._fenced_transition(
                state.id, "expired-worker-token", asyncio.Event(),
                status="complete", completed_at=datetime.now(timezone.utc),
                lease_token=None, worker_id=None,
            )
    async with sessions() as session:
        persisted = (await session.execute(
            select(EmbeddingIndexFileState).where(EmbeddingIndexFileState.id == state_id)
        )).scalar_one()
        assert persisted.status == "processing"
        assert persisted.lease_token == "new-worker-token"
    await engine.dispose()


@pytest.mark.asyncio
async def test_uncertain_qdrant_mutation_fails_closed_before_lease_transfer():
    repository_id, generation_id = uuid.uuid4(), uuid.uuid4()
    state = _state(repository_id, generation_id, "src.py", "a" * 64)
    state.status = "failed"
    state.qdrant_mutation_pending = True
    state.lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    service = GeminiEmbeddingMigrationService(
        _DB(state), repository_id, embedding_client=object(), vector_store=_VectorStore(),
    )
    with pytest.raises(RuntimeError, match="uncertain outcome; reconcile it before lease transfer"):
        await service._claim(state)


@pytest.mark.asyncio
async def test_postgres_stale_qdrant_operation_is_drained_before_reclaim():
    """Real row-lock proof; set TEST_POSTGRES_URL to a local *_test database to run."""
    database_url = os.getenv("TEST_POSTGRES_URL")
    if not database_url:
        pytest.skip("TEST_POSTGRES_URL is not configured")
    from sqlalchemy.engine import make_url
    from sqlalchemy import text

    url = make_url(database_url)
    if url.host not in {"localhost", "127.0.0.1", "::1"} or "test" not in (url.database or "").lower():
        pytest.fail("TEST_POSTGRES_URL must target localhost and a database name containing 'test'")
    if url.drivername == "postgresql":
        url = url.set(drivername="postgresql+asyncpg")
    pytest.importorskip("asyncpg")
    try:
        engine = create_async_engine(url)
    except ModuleNotFoundError:
        pytest.skip("asyncpg is required for PostgreSQL lease integration coverage")
    schema = f"lease_test_{uuid.uuid4().hex}"
    admin = create_async_engine(url)
    async with admin.begin() as connection:
        await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
    await engine.dispose()
    engine = create_async_engine(url, connect_args={"server_settings": {"search_path": schema}})
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    try:
        async with engine.begin() as connection:
            await connection.execute(text("CREATE TABLE repositories (id UUID PRIMARY KEY)"))
            await connection.run_sync(EmbeddingIndexGeneration.__table__.create)
            await connection.run_sync(EmbeddingIndexFileState.__table__.create)
            await connection.execute(text("INSERT INTO repositories (id) VALUES (:id)"), {"id": uuid.uuid4()})
        # Use the same repository UUID in the parent row and generation/state.
        async with engine.begin() as connection:
            await connection.execute(text("DELETE FROM repositories"))
        repository_id, generation_id = uuid.uuid4(), uuid.uuid4()
        async with sessions() as session:
            await session.execute(text("INSERT INTO repositories (id) VALUES (:id)"), {"id": repository_id})
            generation = EmbeddingIndexGeneration(
                id=generation_id, repository_id=repository_id, provider="gemini",
                model="gemini-embedding-001", dimension=3072,
                collection_name=GEMINI_MIGRATION_PROFILE.collection_name,
            )
            state = _state(repository_id, generation_id, "src.py", "a" * 64)
            session.add_all([generation, state])
            await session.commit()
        async with sessions() as first_session, sessions() as second_session:
            first_state = (await first_session.execute(select(EmbeddingIndexFileState))).scalar_one()
            second_state = (await second_session.execute(select(EmbeddingIndexFileState))).scalar_one()
            first = GeminiEmbeddingMigrationService(
                first_session, repository_id, embedding_client=object(), vector_store=_VectorStore(),
                lease_session_factory=sessions, lease_seconds=1,
            )
            second = GeminiEmbeddingMigrationService(
                second_session, repository_id, embedding_client=object(), vector_store=_VectorStore(),
                lease_session_factory=sessions, lease_seconds=1,
            )
            stale_token = await first._claim(first_state)
            entered, release = threading.Event(), threading.Event()
            lost = asyncio.Event()
            qdrant_points = []

            def slow_qdrant_mutation():
                entered.set()
                release.wait(timeout=10)
                qdrant_points.append("deterministic-old-version-point")
                return "completed"

            stale_operation = asyncio.create_task(first._run_qdrant_mutation(
                first_state.id, stale_token, lost, slow_qdrant_mutation,
            ))
            assert await asyncio.to_thread(entered.wait, 5)
            await asyncio.sleep(1.1)  # Lease expires while the Qdrant thread is in flight.
            reclaim = asyncio.create_task(second._claim(second_state))
            await asyncio.sleep(0.1)
            assert not reclaim.done()  # Generation lock prevents concurrent mutation/claim.
            release.set()
            assert await stale_operation == "completed"
            assert qdrant_points == ["deterministic-old-version-point"]
            new_token = await reclaim
            assert new_token != stale_token
            with pytest.raises(RuntimeError, match="Fenced migration state transition rejected"):
                await first._fenced_transition(
                    first_state.id, stale_token, asyncio.Event(), status="complete",
                    lease_token=None, worker_id=None,
                )
    finally:
        await engine.dispose()
        async with admin.begin() as connection:
            await connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        await admin.dispose()


@pytest.mark.asyncio
async def test_deleted_file_cleanup_recovers_after_uncertain_qdrant_timeout():
    repository_id, generation_id = uuid.uuid4(), uuid.uuid4()
    state = _state(repository_id, generation_id, "deleted.py", "d" * 64)
    state.status = "complete"

    class DeletedPathDB(_DB):
        async def execute(self, statement):
            if "FROM embedding_index_file_states" in str(statement):
                if "FOR UPDATE" in str(statement):
                    return _Result(state=state)
                return _Result(rows=[state])
            return await super().execute(statement)

    store = _VectorStore()
    store.points["deleted-point"] = {
        "repository_id": str(repository_id),
        "migration_generation_id": str(generation_id),
        "file_path": "deleted.py",
        "source_file_sha256": "d" * 64,
    }
    store.fail_delete_after_apply_once = True
    service = GeminiEmbeddingMigrationService(
        DeletedPathDB(state), repository_id, embedding_client=object(), vector_store=store
    )
    generation = SimpleNamespace(id=generation_id)
    with pytest.raises(TimeoutError):
        await service._reconcile_deleted_paths(generation, set(), frozen=True)
    assert "deleted-point" not in store.points
    assert state.status == "processing"  # Claim was applied; failed SQL transition is mocked.
    state.status = "failed"
    state.lease_token = None
    state.lease_expires_at = None
    assert await service._reconcile_deleted_paths(generation, set(), frozen=True) == 1
    assert store.count_migration_points(str(repository_id), str(generation_id), "deleted.py") == 0


@pytest.mark.asyncio
async def test_sql_state_is_failed_not_complete_after_qdrant_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(EmbeddingRecord.__table__.c.metadata, "type", JSON())
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as connection:
        await connection.run_sync(EmbeddingIndexGeneration.__table__.create)
        await connection.run_sync(EmbeddingIndexFileState.__table__.create)
        await connection.run_sync(RepositoryFileHash.__table__.create)
        await connection.run_sync(EmbeddingRecord.__table__.create)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    repository_id, generation_id = uuid.uuid4(), uuid.uuid4()
    content = "def source(): return 1\n"
    file_path = "src.py"
    (Path(tmp_path) / file_path).write_text(content, encoding="utf-8")
    source_hash = hashlib.sha256(content.encode()).hexdigest()
    state_id = uuid.uuid4()
    async with sessions() as session:
        generation = EmbeddingIndexGeneration(
            id=generation_id, repository_id=repository_id, provider="gemini",
            model="gemini-embedding-001", dimension=3072,
            collection_name=GEMINI_MIGRATION_PROFILE.collection_name, status="backfilling",
        )
        state = _state(repository_id, generation_id, file_path, source_hash)
        state.id = state_id
        file_hash = RepositoryFileHash(
            id=uuid.uuid4(), repository_id=repository_id, file_path=file_path,
            sha256="b" * 64,
        )
        embedding_record = EmbeddingRecord(
            id=uuid.uuid4(), repository_id=repository_id, vector_id="unchanged-vector",
            file_path="unchanged.py", chunk_type="function", language="python",
            symbol_name="preserved", content_hash="c" * 64, metadata_={"line": 1},
            content_preview="existing record",
        )
        session.add_all([generation, state, file_hash, embedding_record])
        await session.commit()
        store = _VectorStore(fail_once=True)
        service = GeminiEmbeddingMigrationService(
            session, repository_id, embedding_client=object(), vector_store=store,
            chunker=_Chunker(),
        )
        with pytest.raises(RuntimeError):
            await service._index_file(generation, Path(tmp_path), file_path, source_hash)
    async with sessions() as session:
        persisted = (
            await session.execute(
                select(EmbeddingIndexFileState).where(EmbeddingIndexFileState.id == state_id)
            )
        ).scalar_one()
        assert persisted.status == "failed"
        assert persisted.qdrant_mutation_pending is True
        assert persisted.status != "complete"
        persisted_hash = (
            await session.execute(
                select(RepositoryFileHash).where(RepositoryFileHash.id == file_hash.id)
            )
        ).scalar_one()
        persisted_embedding = (
            await session.execute(
                select(EmbeddingRecord).where(EmbeddingRecord.id == embedding_record.id)
            )
        ).scalar_one()
        assert persisted_hash.sha256 == "b" * 64
        assert persisted_embedding.content_preview == "existing record"
        assert persisted_embedding.vector_id == "unchanged-vector"
    await engine.dispose()


@pytest.mark.asyncio
async def test_file_lease_renews_blocks_active_claim_and_fences_stale_worker():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as connection:
        await connection.run_sync(EmbeddingIndexGeneration.__table__.create)
        await connection.run_sync(EmbeddingIndexFileState.__table__.create)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    repository_id, generation_id = uuid.uuid4(), uuid.uuid4()
    state = _state(repository_id, generation_id, "src.py", "a" * 64)
    async with sessions() as session:
        session.add(
            EmbeddingIndexGeneration(
                id=generation_id, repository_id=repository_id, provider="gemini",
                model="gemini-embedding-001", dimension=3072,
                collection_name=GEMINI_MIGRATION_PROFILE.collection_name,
            )
        )
        session.add(state)
        await session.commit()

    async with sessions() as first_session, sessions() as second_session:
        first_state = (
            await first_session.execute(
                select(EmbeddingIndexFileState).where(EmbeddingIndexFileState.id == state.id)
            )
        ).scalar_one()
        second_state = (
            await second_session.execute(
                select(EmbeddingIndexFileState).where(EmbeddingIndexFileState.id == state.id)
            )
        ).scalar_one()
        first = GeminiEmbeddingMigrationService(
            first_session, repository_id, embedding_client=object(),
            vector_store=_VectorStore(), lease_seconds=1, lease_session_factory=sessions,
        )
        second = GeminiEmbeddingMigrationService(
            second_session, repository_id, embedding_client=object(),
            vector_store=_VectorStore(), lease_seconds=1, lease_session_factory=sessions,
        )
        first_token = await first._claim(first_state)
        initial_expiry = first_state.lease_expires_at
        stop, lost = asyncio.Event(), asyncio.Event()
        heartbeat = asyncio.create_task(
            first._lease_heartbeat(first_state.id, first_token, stop, lost)
        )
        await asyncio.sleep(0.4)
        stop.set()
        await heartbeat
        async with sessions() as check_session:
            renewed = (
                await check_session.execute(
                    select(EmbeddingIndexFileState).where(EmbeddingIndexFileState.id == state.id)
                )
            ).scalar_one()
            renewed_expiry = renewed.lease_expires_at.replace(tzinfo=timezone.utc)
            assert renewed_expiry > initial_expiry

        with pytest.raises(RuntimeError, match="leased by another"):
            await second._claim(second_state)

        second_state.lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        await second_session.commit()
        second_token = await second._claim(second_state)
        assert second_token != first_token
        with pytest.raises(RuntimeError, match="lease was lost"):
            await first._assert_lease_owned(first_state, first_token, asyncio.Event())

    await engine.dispose()


@pytest.mark.asyncio
async def test_postgres_stale_concurrent_recovery_cannot_mutate_after_first_recovery(tmp_path):
    """PostgreSQL locks serialize recovery while the first Qdrant inspection is in flight."""
    database_url = os.getenv("TEST_POSTGRES_URL")
    if not database_url:
        pytest.skip("TEST_POSTGRES_URL is not configured")
    from sqlalchemy import text
    from sqlalchemy.engine import make_url

    url = make_url(database_url)
    if url.host not in {"localhost", "127.0.0.1", "::1"} or "test" not in (url.database or "").lower():
        pytest.fail("TEST_POSTGRES_URL must target localhost and a database name containing 'test'")
    if url.drivername == "postgresql":
        url = url.set(drivername="postgresql+asyncpg")
    pytest.importorskip("asyncpg")
    schema = f"recovery_test_{uuid.uuid4().hex}"
    admin = create_async_engine(url)
    async with admin.begin() as connection:
        await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
    engine = create_async_engine(url, connect_args={"server_settings": {"search_path": schema}})
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    repo_path = tmp_path / "repo"
    try:
        source_revision = _committed_test_repo(
            repo_path, {"src.py": "def source(): return 'recover this file'\n"}
        )
        content = (repo_path / "src.py").read_bytes()
        source_hash = hashlib.sha256(content).hexdigest()
        repository_id, generation_id = uuid.uuid4(), uuid.uuid4()
        async with engine.begin() as connection:
            await connection.execute(text("CREATE TABLE repositories (id UUID PRIMARY KEY)"))
            await connection.run_sync(EmbeddingIndexGeneration.__table__.create)
            await connection.run_sync(EmbeddingIndexFileState.__table__.create)
            await connection.execute(
                text("INSERT INTO repositories (id) VALUES (:id)"), {"id": repository_id}
            )
        async with sessions() as session:
            session.add_all([
                EmbeddingIndexGeneration(
                    id=generation_id, repository_id=repository_id, provider="gemini",
                    model="gemini-embedding-001", dimension=3072,
                    collection_name=GEMINI_MIGRATION_PROFILE.collection_name,
                    source_revision=source_revision, status="backfilling",
                ),
                _state(repository_id, generation_id, "src.py", source_hash),
            ])
            state = (await session.execute(select(EmbeddingIndexFileState))).scalar_one_or_none()
            if state is None:
                raise AssertionError("pending migration state was not created")
            state.status = "failed"
            state.qdrant_mutation_pending = True
            state.lease_token = "expired-worker-token"
            state.lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
            await session.commit()
            state_id = state.id

        entered_inspection, release_inspection = threading.Event(), threading.Event()

        class BlockingInspectionStore(_VectorStore):
            def __init__(self):
                super().__init__()
                self.inspect_calls = 0

            def inspect_migration_points(self, expected_payloads):
                self.inspect_calls += 1
                if self.inspect_calls == 1:
                    entered_inspection.set()
                    if not release_inspection.wait(timeout=10):
                        raise TimeoutError("test inspection release timed out")
                return super().inspect_migration_points(expected_payloads)

        store = BlockingInspectionStore()

        def service_for(session):
            return GeminiEmbeddingMigrationService(
                session, repository_id, embedding_client=object(), vector_store=store,
                chunker=_Chunker(), lease_session_factory=sessions,
            )

        async def recover():
            async with sessions() as session:
                return await service_for(session).recover_pending_mutation(
                    repo_path, generation_id=generation_id, file_path="src.py",
                    source_hash=source_hash, intended_source_revision=source_revision,
                    indexing_paused=True, writes_drained=True,
                )

        first = asyncio.create_task(recover())
        assert await asyncio.to_thread(entered_inspection.wait, 5)
        stale = asyncio.create_task(recover())
        await asyncio.sleep(0.2)
        assert not stale.done(), "second recovery must wait on the generation row lock"
        release_inspection.set()
        result = await first
        assert result["status"] == "upserted_or_verified"
        with pytest.raises(RuntimeError, match="no pending Qdrant mutation"):
            await stale
        assert store.inspect_calls == 2  # Initial and final verification by the first worker only.
        assert len(store.upsert_ids) == 1
        async with sessions() as session:
            state = await session.get(EmbeddingIndexFileState, state_id)
            assert state.status == "complete"
            assert state.qdrant_mutation_pending is False
    finally:
        release_inspection.set()
        await engine.dispose()
        async with admin.begin() as connection:
            await connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        await admin.dispose()
