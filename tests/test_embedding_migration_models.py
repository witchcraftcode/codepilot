from app.models.embedding_index_file_state import EmbeddingIndexFileState
from app.models.embedding_index_generation import EmbeddingIndexGeneration


def test_generation_model_has_profile_and_lifecycle_fields():
    columns = EmbeddingIndexGeneration.__table__.columns
    assert {"repository_id", "provider", "model", "dimension", "collection_name"} <= set(columns.keys())
    assert {"status", "source_revision", "started_at", "completed_at", "validated_at"} <= set(columns.keys())
    assert "ix_embedding_generation_profile" in {
        index.name for index in EmbeddingIndexGeneration.__table__.indexes
    }


def test_file_state_unique_identity_covers_source_generation_profile():
    table = EmbeddingIndexFileState.__table__
    unique = next(
        constraint
        for constraint in table.constraints
        if constraint.name == "uq_embedding_file_generation_version"
    )
    assert {column.name for column in unique.columns} == {
        "generation_id",
        "repository_id",
        "file_path",
        "provider",
        "model",
        "dimension",
        "collection_name",
        "source_hash",
    }
    assert {"attempt_count", "lease_expires_at", "lease_token", "last_error_code", "expected_chunk_count"} <= set(
        table.columns.keys()
    )
    assert "ix_embedding_file_work" in {index.name for index in table.indexes}
