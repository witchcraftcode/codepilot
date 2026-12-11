"""Add and validate durable fencing metadata for Qdrant mutations.

Revision ID: 0003_embedding_mutation_fencing
Revises: 0002_embedding_index_generations

The lease_token column is retained on downgrade because an earlier form of
revision 0002 may already have created it; its provenance cannot be inferred.
"""

import importlib.util
from pathlib import Path

import sqlalchemy as sa
from alembic import op

revision = "0003_embedding_mutation_fencing"
down_revision = "0002_embedding_index_generations"
branch_labels = None
depends_on = None


def _columns(table_name: str) -> set[str]:
    inspector = sa.inspect(op.get_bind())
    if not inspector.has_table(table_name):
        raise RuntimeError(
            f"Schema validation failed: expected migration state table {table_name!r} is missing"
        )
    return {column["name"] for column in inspector.get_columns(table_name)}


def _validate_complete_schema() -> None:
    """Reuse revision 0002's catalog checks and require the fencing column too."""
    path = Path(__file__).with_name("0002_embedding_index_generations.py")
    spec = importlib.util.spec_from_file_location("_embedding_schema_revision_0002", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load the embedding schema validator from revision 0002")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._validate_schema(include_fencing=True)


def upgrade() -> None:
    columns = _columns("embedding_index_file_states")
    if "lease_token" not in columns:
        op.add_column(
            "embedding_index_file_states",
            sa.Column("lease_token", sa.String(36), nullable=True),
        )
    if "qdrant_mutation_pending" not in columns:
        op.add_column(
            "embedding_index_file_states",
            sa.Column(
                "qdrant_mutation_pending",
                sa.Boolean(),
                server_default=sa.false(),
                nullable=False,
            ),
        )

    # Existing columns with the right names but wrong types/defaults/constraints
    # are rejected. Only the two compatibility columns above are added.
    _validate_complete_schema()


def _assert_safe_downgrade() -> None:
    path = Path(__file__).with_name("0002_embedding_index_generations.py")
    spec = importlib.util.spec_from_file_location("_embedding_schema_revision_0002", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load the embedding downgrade guard from revision 0002")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._assert_safe_downgrade()


def downgrade() -> None:
    # Validate first so an absent or malformed marker cannot be mistaken for a
    # safe state. The shared guard checks active generations, processing files,
    # and unresolved Qdrant mutations before this destructive schema change.
    _validate_complete_schema()
    _assert_safe_downgrade()
    op.drop_column("embedding_index_file_states", "qdrant_mutation_pending")
    # Keep lease_token: we cannot tell whether it predates this revision. A
    # downgrade therefore does not promise to restore an older 0002 variant.
