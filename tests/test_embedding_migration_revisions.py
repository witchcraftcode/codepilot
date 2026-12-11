"""PostgreSQL catalog and downgrade checks for revisions 0002 and 0003.

Set TEST_POSTGRES_URL to a local database whose name contains "test" to run.
Each test uses an isolated random schema and drops only that schema afterward.
"""

import importlib.util
import os
import uuid
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy.dialects import postgresql
from sqlalchemy.engine import make_url

MIGRATIONS = Path(__file__).parents[1] / "backend" / "migrations" / "versions"


def _load_revision(filename: str, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, MIGRATIONS / filename)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


revision_0002 = _load_revision(
    "0002_embedding_index_generations.py", "test_revision_0002_embedding_generation"
)
revision_0001 = _load_revision("0001_baseline.py", "test_revision_0001_baseline")
revision_0003 = _load_revision(
    "0003_embedding_mutation_fencing.py", "test_revision_0003_embedding_fencing"
)


def test_postgresql_check_expression_normalization_handles_catalog_output():
    expected = "status IN ('planned', 'backfilling')"
    catalog_expression = (
        "((status)::text = ANY ((ARRAY['planned'::character varying, "
        "'backfilling'::character varying])::text[]))"
    )
    assert revision_0002._normalize_sql(catalog_expression) == revision_0002._normalize_sql(expected)
    array_check = "status::text = ANY (ARRAY['planned'::character varying, 'backfilling'::character varying]::text[])"
    assert revision_0002._normalize_sql(array_check) == revision_0002._normalize_sql(expected)
    assert revision_0002._normalize_sql(
        "length((source_hash)::text) = 64"
    ) == revision_0002._normalize_sql("length(source_hash) = 64")


@pytest.mark.parametrize(
    ("actual", "expected", "matches"),
    [
        (postgresql.INTEGER(), ("integer",), True),
        (sa.Integer(), ("integer",), True),
        (postgresql.BIGINT(), ("integer",), False),
        (postgresql.VARCHAR(32), ("varchar", 32), True),
        (sa.String(32), ("varchar", 32), True),
        (postgresql.VARCHAR(64), ("varchar", 32), False),
        (postgresql.UUID(as_uuid=True), ("uuid",), True),
        (sa.Uuid(native_uuid=True), ("uuid",), True),
        (sa.String(36), ("uuid",), False),
        (postgresql.BOOLEAN(), ("boolean",), True),
        (sa.Boolean(), ("boolean",), True),
        (sa.Integer(), ("boolean",), False),
        (postgresql.TIMESTAMP(timezone=True), ("timestamp_tz",), True),
        (sa.DateTime(timezone=True), ("timestamp_tz",), True),
        (postgresql.TIMESTAMP(timezone=False), ("timestamp_tz",), False),
    ],
)
def test_column_type_comparison_normalizes_equivalent_types_and_rejects_mismatches(
    actual, expected, matches
):
    assert revision_0002._column_type_matches(actual, expected) is matches


@pytest.fixture
def postgres_migration_connection():
    database_url = os.getenv("TEST_POSTGRES_URL")
    if not database_url:
        pytest.skip("TEST_POSTGRES_URL is not configured")
    url = make_url(database_url)
    if url.host not in {"localhost", "127.0.0.1", "::1"} or "test" not in (url.database or "").lower():
        pytest.fail("TEST_POSTGRES_URL must point to localhost and a database name containing 'test'")
    pytest.importorskip("psycopg")
    if url.drivername in {"postgresql", "postgresql+asyncpg"}:
        url = url.set(drivername="postgresql+psycopg")

    schema = f"migration_review_{uuid.uuid4().hex}"
    engine = sa.create_engine(url)
    with engine.begin() as admin:
        admin.exec_driver_sql(f'CREATE SCHEMA "{schema}"')
    connection = engine.connect()
    connection.exec_driver_sql(f'SET search_path TO "{schema}"')
    connection.exec_driver_sql("CREATE TABLE repositories (id UUID PRIMARY KEY)")
    connection.commit()
    try:
        yield connection
    finally:
        connection.close()
        with engine.begin() as admin:
            admin.exec_driver_sql(f'DROP SCHEMA "{schema}" CASCADE')
        engine.dispose()


def _run(connection, revision, function_name: str) -> None:
    with Operations.context(MigrationContext.configure(connection)):
        getattr(revision, function_name)()


def test_fresh_database_migrates_from_0001_through_0003(postgres_migration_connection):
    connection = postgres_migration_connection
    assert revision_0001.down_revision is None
    assert revision_0002.down_revision == revision_0001.revision
    assert revision_0003.down_revision == revision_0002.revision

    _run(connection, revision_0001, "upgrade")
    _run(connection, revision_0002, "upgrade")
    _run(connection, revision_0003, "upgrade")

    inspector = sa.inspect(connection)
    assert inspector.has_table("embedding_index_generations")
    assert inspector.has_table("embedding_index_file_states")
    columns = {
        column["name"]
        for column in inspector.get_columns("embedding_index_file_states")
    }
    assert {"lease_token", "qdrant_mutation_pending"} <= columns


def _insert_repository(connection) -> uuid.UUID:
    repository_id = uuid.uuid4()
    connection.execute(
        sa.text("INSERT INTO repositories (id) VALUES (:repository_id)"),
        {"repository_id": repository_id},
    )
    return repository_id


def test_0002_rejects_existing_column_with_wrong_postgresql_type(postgres_migration_connection):
    connection = postgres_migration_connection
    _run(connection, revision_0002, "upgrade")
    connection.exec_driver_sql(
        "ALTER TABLE embedding_index_generations "
        "ALTER COLUMN provider TYPE INTEGER USING 1"
    )
    with pytest.raises(RuntimeError, match=r"embedding_index_generations\.provider.*type"):
        _run(connection, revision_0002, "upgrade")


def test_0002_accepts_the_later_fencing_column_created_by_baseline_metadata(postgres_migration_connection):
    connection = postgres_migration_connection
    _run(connection, revision_0002, "upgrade")
    connection.exec_driver_sql(
        "ALTER TABLE embedding_index_file_states "
        "ADD COLUMN qdrant_mutation_pending BOOLEAN NOT NULL DEFAULT FALSE"
    )
    _run(connection, revision_0002, "upgrade")


def test_0002_rejects_missing_unique_constraint(postgres_migration_connection):
    connection = postgres_migration_connection
    _run(connection, revision_0002, "upgrade")
    connection.exec_driver_sql(
        "ALTER TABLE embedding_index_file_states "
        "DROP CONSTRAINT uq_embedding_file_generation_version"
    )
    with pytest.raises(RuntimeError, match="unique constraint"):
        _run(connection, revision_0002, "upgrade")


@pytest.mark.parametrize(
    ("ddl", "message"),
    [
        (
            (
                "ALTER TABLE embedding_index_file_states "
                "DROP CONSTRAINT embedding_index_file_states_repository_id_fkey"
            ),
            "foreign key",
        ),
        ("DROP INDEX ix_embedding_file_work", "index"),
    ],
)
def test_0002_rejects_missing_foreign_key_or_required_index(
    postgres_migration_connection, ddl, message
):
    connection = postgres_migration_connection
    _run(connection, revision_0002, "upgrade")
    connection.exec_driver_sql(ddl)
    with pytest.raises(RuntimeError, match=message):
        _run(connection, revision_0002, "upgrade")


def test_0003_upgrades_legacy_0002_schema_missing_fencing_columns(postgres_migration_connection):
    connection = postgres_migration_connection
    _run(connection, revision_0002, "upgrade")
    connection.exec_driver_sql(
        "ALTER TABLE embedding_index_file_states DROP COLUMN lease_token"
    )
    _run(connection, revision_0003, "upgrade")
    columns = {column["name"] for column in sa.inspect(connection).get_columns("embedding_index_file_states")}
    assert {"lease_token", "qdrant_mutation_pending"} <= columns


def test_0002_downgrade_rejects_active_generation(postgres_migration_connection):
    connection = postgres_migration_connection
    _run(connection, revision_0002, "upgrade")
    repository_id = _insert_repository(connection)
    connection.execute(
        sa.text(
            "INSERT INTO embedding_index_generations "
            "(id, repository_id, provider, model, dimension, collection_name, status) "
            "VALUES (:id, :repository_id, 'gemini', 'gemini-embedding-001', 3072, 'target', 'backfilling')"
        ),
        {"id": uuid.uuid4(), "repository_id": repository_id},
    )
    with pytest.raises(RuntimeError, match="generations are active"):
        _run(connection, revision_0002, "downgrade")


def test_0002_downgrade_rejects_processing_file_lease(postgres_migration_connection):
    connection = postgres_migration_connection
    _run(connection, revision_0002, "upgrade")
    repository_id = _insert_repository(connection)
    generation_id = uuid.uuid4()
    connection.execute(
        sa.text(
            "INSERT INTO embedding_index_generations "
            "(id, repository_id, provider, model, dimension, collection_name) "
            "VALUES (:id, :repository_id, 'gemini', 'gemini-embedding-001', 3072, 'target')"
        ),
        {"id": generation_id, "repository_id": repository_id},
    )
    connection.execute(
        sa.text(
            "INSERT INTO embedding_index_file_states "
            "(id, generation_id, repository_id, file_path, provider, model, dimension, "
            "collection_name, source_hash, status, lease_token) "
            "VALUES (:id, :generation_id, :repository_id, 'src.py', 'gemini', "
            "'gemini-embedding-001', 3072, 'target', :source_hash, 'processing', :lease_token)"
        ),
        {
            "id": uuid.uuid4(), "generation_id": generation_id,
            "repository_id": repository_id, "source_hash": "a" * 64,
            "lease_token": str(uuid.uuid4()),
        },
    )
    with pytest.raises(RuntimeError, match="file leases are processing"):
        _run(connection, revision_0002, "downgrade")


def test_0003_downgrade_rejects_pending_qdrant_mutation(postgres_migration_connection):
    connection = postgres_migration_connection
    _run(connection, revision_0002, "upgrade")
    _run(connection, revision_0003, "upgrade")
    repository_id = _insert_repository(connection)
    generation_id = uuid.uuid4()
    connection.execute(
        sa.text(
            "INSERT INTO embedding_index_generations "
            "(id, repository_id, provider, model, dimension, collection_name) "
            "VALUES (:id, :repository_id, 'gemini', 'gemini-embedding-001', 3072, 'target')"
        ),
        {"id": generation_id, "repository_id": repository_id},
    )
    connection.execute(
        sa.text(
            "INSERT INTO embedding_index_file_states "
            "(id, generation_id, repository_id, file_path, provider, model, dimension, "
            "collection_name, source_hash, qdrant_mutation_pending) "
            "VALUES (:id, :generation_id, :repository_id, 'src.py', 'gemini', "
            "'gemini-embedding-001', 3072, 'target', :source_hash, TRUE)"
        ),
        {"id": uuid.uuid4(), "generation_id": generation_id,
         "repository_id": repository_id, "source_hash": "b" * 64},
    )
    with pytest.raises(RuntimeError, match="Qdrant mutations are unresolved"):
        _run(connection, revision_0003, "downgrade")
    with pytest.raises(RuntimeError, match="Qdrant mutations are unresolved"):
        _run(connection, revision_0002, "downgrade")


def test_downgrades_succeed_when_no_migration_work_exists(postgres_migration_connection):
    connection = postgres_migration_connection
    _run(connection, revision_0002, "upgrade")
    _run(connection, revision_0003, "upgrade")
    _run(connection, revision_0003, "downgrade")
    _run(connection, revision_0002, "downgrade")
    inspector = sa.inspect(connection)
    assert not inspector.has_table("embedding_index_file_states")
    assert not inspector.has_table("embedding_index_generations")
