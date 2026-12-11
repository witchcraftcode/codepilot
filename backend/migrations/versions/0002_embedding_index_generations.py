"""Add resumable per-model embedding migration state.

Revision ID: 0002_embedding_index_generations
Revises: 0001_baseline

Downgrading this revision drops all generation and file-state rows. After a
backfill, that destroys resumability metadata while leaving Qdrant untouched.
"""

import re

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0002_embedding_index_generations"
down_revision = "0001_baseline"
branch_labels = None
depends_on = None


def _normalize_sql(value: str | None) -> str | None:
    if value is None:
        return None
    value = re.sub(r"::[a-zA-Z_ ]+(?: varying)?(?:\[\])?", "", value.lower())
    value = re.sub(r"(?<![a-zA-Z0-9_])\(([a-z_][a-z_0-9.]*)\)", r"\1", value)
    value = re.sub(
        r"([a-z_][a-z_0-9.]*)\s*=\s*any\s*\(\s*(?:\(\s*array\[(.*?)\]\s*\)|array\[(.*?)\])\s*\)",
        lambda match: f"{match.group(1)} in ({match.group(2) or match.group(3)})",
        value,
    )
    value = re.sub(r"\s+", " ", value.strip())
    while value.startswith("(") and value.endswith(")"):
        depth = 0
        encloses_all = True
        for index, char in enumerate(value):
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0 and index != len(value) - 1:
                    encloses_all = False
                    break
        if not encloses_all:
            break
        value = value[1:-1].strip()
    return value


def _normalize_default(value: str | None) -> str | None:
    value = _normalize_sql(value)
    if value is not None and len(value) >= 2 and value[0] == value[-1] == "'":
        return value[1:-1]
    return value


def _column_type_matches(actual: sa.types.TypeEngine, expected: tuple) -> bool:
    kind, length = expected[0], expected[1] if len(expected) > 1 else None
    try:
        generic = actual.as_generic()
    except NotImplementedError:
        generic = actual
    if kind == "uuid":
        return isinstance(actual, postgresql.UUID) or (
            isinstance(generic, sa.Uuid) and generic.native_uuid
        )
    if kind == "varchar":
        return type(generic) is sa.String and generic.length == length
    if kind == "integer":
        return type(generic) is sa.Integer
    if kind == "boolean":
        return type(generic) is sa.Boolean
    if kind == "timestamp_tz":
        return type(generic) is sa.DateTime and generic.timezone is True
    return False


def _validate_table(
    table_name: str,
    *,
    columns: dict[str, tuple],
    allowed_extra_columns: tuple[str, ...] = (),
    primary_key: tuple[str, ...],
    unique_constraints: dict[str, tuple[str, ...]],
    check_constraints: dict[str, str],
    foreign_keys: dict[tuple[str, ...], tuple[str, tuple[str, ...], str | None]],
    indexes: dict[str, tuple[str, ...]],
) -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if not inspector.has_table(table_name):
        raise RuntimeError(f"Schema validation failed: required table {table_name!r} is missing")

    actual_columns = {column["name"]: column for column in inspector.get_columns(table_name)}
    unexpected_columns = set(actual_columns) - set(columns) - set(allowed_extra_columns)
    if unexpected_columns:
        raise RuntimeError(
            f"Schema validation failed: {table_name} has unexpected columns {sorted(unexpected_columns)}"
        )
    for name, (type_spec, nullable, default) in columns.items():
        actual = actual_columns.get(name)
        if actual is None:
            raise RuntimeError(f"Schema validation failed: {table_name}.{name} is missing")
        if not _column_type_matches(actual["type"], type_spec):
            raise RuntimeError(
                f"Schema validation failed: {table_name}.{name} has type {actual['type']}; "
                f"expected PostgreSQL {type_spec[0]}"
            )
        if bool(actual["nullable"]) != nullable:
            raise RuntimeError(
                f"Schema validation failed: {table_name}.{name} nullability is incompatible"
            )
        if _normalize_default(actual.get("default")) != _normalize_default(default):
            raise RuntimeError(
                f"Schema validation failed: {table_name}.{name} server default is incompatible"
            )

    actual_pk = tuple(inspector.get_pk_constraint(table_name).get("constrained_columns") or ())
    if actual_pk != primary_key:
        raise RuntimeError(
            f"Schema validation failed: {table_name} primary key is {actual_pk}; expected {primary_key}"
        )

    actual_uniques = {
        constraint.get("name"): tuple(constraint.get("column_names") or ())
        for constraint in inspector.get_unique_constraints(table_name)
    }
    unexpected_uniques = set(actual_uniques) - set(unique_constraints)
    if unexpected_uniques:
        raise RuntimeError(
            f"Schema validation failed: {table_name} has unexpected unique constraints {sorted(unexpected_uniques)}"
        )
    for name, expected_columns in unique_constraints.items():
        if actual_uniques.get(name) != expected_columns:
            raise RuntimeError(
                f"Schema validation failed: {table_name} unique constraint {name!r} "
                f"must cover {expected_columns}"
            )

    actual_checks = {
        constraint.get("name"): _normalize_sql(constraint.get("sqltext"))
        for constraint in inspector.get_check_constraints(table_name)
    }
    unexpected_checks = set(actual_checks) - set(check_constraints)
    if unexpected_checks:
        raise RuntimeError(
            f"Schema validation failed: {table_name} has unexpected check constraints {sorted(unexpected_checks)}"
        )
    for name, expected_sql in check_constraints.items():
        if actual_checks.get(name) != _normalize_sql(expected_sql):
            raise RuntimeError(
                f"Schema validation failed: {table_name} check constraint {name!r} is missing or incompatible"
            )

    actual_fks = {}
    for foreign_key in inspector.get_foreign_keys(table_name):
        local = tuple(foreign_key.get("constrained_columns") or ())
        options = foreign_key.get("options") or {}
        ondelete = options.get("ondelete")
        actual_fks[local] = (
            foreign_key.get("referred_table"),
            tuple(foreign_key.get("referred_columns") or ()),
            ondelete.upper() if ondelete else None,
        )
    for local, expected in foreign_keys.items():
        actual = actual_fks.get(local)
        normalized_expected = (expected[0], expected[1], expected[2].upper() if expected[2] else None)
        if actual != normalized_expected:
            raise RuntimeError(
                f"Schema validation failed: {table_name} foreign key on {local} "
                f"must reference {normalized_expected}"
            )
    unexpected_fks = set(actual_fks) - set(foreign_keys)
    if unexpected_fks:
        raise RuntimeError(
            f"Schema validation failed: {table_name} has unexpected foreign keys on {sorted(unexpected_fks)}"
        )

    actual_indexes = {
        index.get("name"): (tuple(index.get("column_names") or ()), bool(index.get("unique")))
        for index in inspector.get_indexes(table_name)
    }
    for name, expected_columns in indexes.items():
        if actual_indexes.get(name) != (expected_columns, False):
            raise RuntimeError(
                f"Schema validation failed: index {name!r} on {table_name} "
                f"must cover {expected_columns} and be non-unique"
            )
        definition = bind.execute(
            sa.text(
                "SELECT access_method.amname, index_meta.indisvalid, index_meta.indisready, "
                "pg_get_expr(index_meta.indpred, index_meta.indrelid) AS predicate "
                "FROM pg_index AS index_meta "
                "JOIN pg_class AS index_class ON index_class.oid = index_meta.indexrelid "
                "JOIN pg_am AS access_method ON access_method.oid = index_class.relam "
                "WHERE index_class.oid = to_regclass(:index_name)"
            ),
            {"index_name": name},
        ).mappings().one_or_none()
        if (
            definition is None
            or definition["amname"] != "btree"
            or not definition["indisvalid"]
            or not definition["indisready"]
            or definition["predicate"] is not None
        ):
            raise RuntimeError(
                f"Schema validation failed: index {name!r} must be a valid, ready, non-partial PostgreSQL btree index"
            )


def _validate_schema(*, include_fencing: bool = False) -> None:
    _validate_table(
        "embedding_index_generations",
        columns={
            "id": (("uuid",), False, None),
            "repository_id": (("uuid",), False, None),
            "provider": (("varchar", 32), False, None),
            "model": (("varchar", 255), False, None),
            "dimension": (("integer",), False, None),
            "collection_name": (("varchar", 255), False, None),
            "status": (("varchar", 24), False, "'planned'"),
            "source_revision": (("varchar", 128), True, None),
            "eligible_file_count": (("integer",), False, "0"),
            "expected_chunk_count": (("integer",), False, "0"),
            "complete_file_count": (("integer",), False, "0"),
            "verified_point_count": (("integer",), False, "0"),
            "last_error_code": (("varchar", 128), True, None),
            "created_at": (("timestamp_tz",), False, "now()"),
            "started_at": (("timestamp_tz",), True, None),
            "updated_at": (("timestamp_tz",), False, "now()"),
            "completed_at": (("timestamp_tz",), True, None),
            "validated_at": (("timestamp_tz",), True, None),
            "cutover_at": (("timestamp_tz",), True, None),
        },
        primary_key=("id",),
        unique_constraints={},
        check_constraints={
            "ck_embedding_generation_dimension": "dimension > 0",
            "ck_embedding_generation_status": (
                "status IN ('planned', 'backfilling', 'reconciling', 'validated', "
                "'cutover', 'rolled_back', 'failed')"
            ),
        },
        foreign_keys={("repository_id",): ("repositories", ("id",), None)},
        indexes={
            "ix_embedding_generation_profile": ("provider", "model", "dimension", "collection_name"),
            "ix_embedding_generation_repo_status": ("repository_id", "status"),
        },
    )
    file_columns = {
        "id": (("uuid",), False, None),
        "generation_id": (("uuid",), False, None),
        "repository_id": (("uuid",), False, None),
        "file_path": (("varchar", 1024), False, None),
        "provider": (("varchar", 32), False, None),
        "model": (("varchar", 255), False, None),
        "dimension": (("integer",), False, None),
        "collection_name": (("varchar", 255), False, None),
        "source_hash": (("varchar", 64), False, None),
        "status": (("varchar", 24), False, "'pending'"),
        "attempt_count": (("integer",), False, "0"),
        "expected_chunk_count": (("integer",), True, None),
        "verified_chunk_count": (("integer",), True, None),
        "worker_id": (("varchar", 128), True, None),
        "lease_token": (("varchar", 36), True, None),
        "lease_expires_at": (("timestamp_tz",), True, None),
        "last_error_code": (("varchar", 128), True, None),
        "created_at": (("timestamp_tz",), False, "now()"),
        "updated_at": (("timestamp_tz",), False, "now()"),
        "last_attempt_at": (("timestamp_tz",), True, None),
        "started_at": (("timestamp_tz",), True, None),
        "completed_at": (("timestamp_tz",), True, None),
    }
    if include_fencing:
        file_columns["qdrant_mutation_pending"] = (("boolean",), False, "false")
    _validate_table(
        "embedding_index_file_states",
        columns=file_columns,
        allowed_extra_columns=() if include_fencing else ("qdrant_mutation_pending",),
        primary_key=("id",),
        unique_constraints={
            "uq_embedding_file_generation_version": (
                "generation_id", "repository_id", "file_path", "provider", "model",
                "dimension", "collection_name", "source_hash",
            ),
        },
        check_constraints={
            "ck_embedding_file_dimension": "dimension > 0",
            "ck_embedding_file_source_hash_length": "length(source_hash) = 64",
            "ck_embedding_file_attempt_count": "attempt_count >= 0",
            "ck_embedding_file_status": (
                "status IN ('pending', 'processing', 'complete', 'failed', 'superseded', 'deleted')"
            ),
        },
        foreign_keys={
            ("generation_id",): ("embedding_index_generations", ("id",), "CASCADE"),
            ("repository_id",): ("repositories", ("id",), None),
        },
        indexes={
            "ix_embedding_file_work": ("generation_id", "status", "file_path"),
            "ix_embedding_file_profile_path": (
                "repository_id", "file_path", "provider", "model", "dimension",
            ),
        },
    )


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table("embedding_index_generations"):
        op.create_table(
            "embedding_index_generations",
            sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
            sa.Column("repository_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("repositories.id"), nullable=False),
            sa.Column("provider", sa.String(32), nullable=False),
            sa.Column("model", sa.String(255), nullable=False),
            sa.Column("dimension", sa.Integer(), nullable=False),
            sa.Column("collection_name", sa.String(255), nullable=False),
            sa.Column("status", sa.String(24), server_default="planned", nullable=False),
            sa.Column("source_revision", sa.String(128), nullable=True),
            sa.Column("eligible_file_count", sa.Integer(), server_default="0", nullable=False),
            sa.Column("expected_chunk_count", sa.Integer(), server_default="0", nullable=False),
            sa.Column("complete_file_count", sa.Integer(), server_default="0", nullable=False),
            sa.Column("verified_point_count", sa.Integer(), server_default="0", nullable=False),
            sa.Column("last_error_code", sa.String(128), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
            sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
            sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("validated_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("cutover_at", sa.DateTime(timezone=True), nullable=True),
            sa.CheckConstraint("dimension > 0", name="ck_embedding_generation_dimension"),
            sa.CheckConstraint(
                "status IN ('planned', 'backfilling', 'reconciling', 'validated', 'cutover', 'rolled_back', 'failed')",
                name="ck_embedding_generation_status",
            ),
        )
        op.create_index(
            "ix_embedding_generation_profile", "embedding_index_generations",
            ["provider", "model", "dimension", "collection_name"],
        )
        op.create_index(
            "ix_embedding_generation_repo_status", "embedding_index_generations",
            ["repository_id", "status"],
        )

    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table("embedding_index_file_states"):
        op.create_table(
            "embedding_index_file_states",
            sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
            sa.Column(
                "generation_id", postgresql.UUID(as_uuid=True),
                sa.ForeignKey("embedding_index_generations.id", ondelete="CASCADE"), nullable=False,
            ),
            sa.Column("repository_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("repositories.id"), nullable=False),
            sa.Column("file_path", sa.String(1024), nullable=False),
            sa.Column("provider", sa.String(32), nullable=False),
            sa.Column("model", sa.String(255), nullable=False),
            sa.Column("dimension", sa.Integer(), nullable=False),
            sa.Column("collection_name", sa.String(255), nullable=False),
            sa.Column("source_hash", sa.String(64), nullable=False),
            sa.Column("status", sa.String(24), server_default="pending", nullable=False),
            sa.Column("attempt_count", sa.Integer(), server_default="0", nullable=False),
            sa.Column("expected_chunk_count", sa.Integer(), nullable=True),
            sa.Column("verified_chunk_count", sa.Integer(), nullable=True),
            sa.Column("worker_id", sa.String(128), nullable=True),
            sa.Column("lease_token", sa.String(36), nullable=True),
            sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("last_error_code", sa.String(128), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
            sa.Column("last_attempt_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
            sa.UniqueConstraint(
                "generation_id", "repository_id", "file_path", "provider", "model",
                "dimension", "collection_name", "source_hash",
                name="uq_embedding_file_generation_version",
            ),
            sa.CheckConstraint("dimension > 0", name="ck_embedding_file_dimension"),
            sa.CheckConstraint("length(source_hash) = 64", name="ck_embedding_file_source_hash_length"),
            sa.CheckConstraint("attempt_count >= 0", name="ck_embedding_file_attempt_count"),
            sa.CheckConstraint(
                "status IN ('pending', 'processing', 'complete', 'failed', 'superseded', 'deleted')",
                name="ck_embedding_file_status",
            ),
        )
        op.create_index(
            "ix_embedding_file_work", "embedding_index_file_states",
            ["generation_id", "status", "file_path"],
        )
        op.create_index(
            "ix_embedding_file_profile_path", "embedding_index_file_states",
            ["repository_id", "file_path", "provider", "model", "dimension"],
        )

    _validate_schema()


def _assert_safe_downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if not inspector.has_table("embedding_index_generations") or not inspector.has_table(
        "embedding_index_file_states"
    ):
        raise RuntimeError("Cannot downgrade embedding state: one or more state tables are missing")
    active_generation = bind.execute(sa.text(
        "SELECT EXISTS (SELECT 1 FROM embedding_index_generations "
        "WHERE status IN ('planned', 'backfilling', 'reconciling', 'cutover'))"
    )).scalar_one()
    active_file = bind.execute(sa.text(
        "SELECT EXISTS (SELECT 1 FROM embedding_index_file_states WHERE status = 'processing')"
    )).scalar_one()
    file_columns = {column["name"] for column in inspector.get_columns("embedding_index_file_states")}
    pending = False
    if "qdrant_mutation_pending" in file_columns:
        pending = bind.execute(sa.text(
            "SELECT EXISTS (SELECT 1 FROM embedding_index_file_states "
            "WHERE qdrant_mutation_pending IS TRUE)"
        )).scalar_one()
    if active_generation or active_file or pending:
        raise RuntimeError(
            "Cannot downgrade embedding state while generations are active, file leases are processing, "
            "or Qdrant mutations are unresolved"
        )


def downgrade() -> None:
    """Drop migration progress; completed work is intentionally not recoverable."""
    file_columns = {
        column["name"]
        for column in sa.inspect(op.get_bind()).get_columns("embedding_index_file_states")
    }
    _validate_schema(include_fencing="qdrant_mutation_pending" in file_columns)
    _assert_safe_downgrade()
    op.drop_index("ix_embedding_file_profile_path", table_name="embedding_index_file_states")
    op.drop_index("ix_embedding_file_work", table_name="embedding_index_file_states")
    op.drop_table("embedding_index_file_states")
    op.drop_index("ix_embedding_generation_repo_status", table_name="embedding_index_generations")
    op.drop_index("ix_embedding_generation_profile", table_name="embedding_index_generations")
    op.drop_table("embedding_index_generations")
