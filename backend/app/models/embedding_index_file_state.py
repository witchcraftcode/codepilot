"""Resumable, source-version-specific embedding migration state."""

import uuid
from datetime import datetime

from sqlalchemy import Boolean, CheckConstraint, DateTime, ForeignKey, Index, Integer, String, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.session import Base


class EmbeddingIndexFileState(Base):
    __tablename__ = "embedding_index_file_states"
    __table_args__ = (
        UniqueConstraint(
            "generation_id", "repository_id", "file_path", "provider", "model",
            "dimension", "collection_name", "source_hash",
            name="uq_embedding_file_generation_version",
        ),
        CheckConstraint("dimension > 0", name="ck_embedding_file_dimension"),
        CheckConstraint("length(source_hash) = 64", name="ck_embedding_file_source_hash_length"),
        CheckConstraint("attempt_count >= 0", name="ck_embedding_file_attempt_count"),
        CheckConstraint(
            "status IN ('pending', 'processing', 'complete', 'failed', 'superseded', 'deleted')",
            name="ck_embedding_file_status",
        ),
        Index("ix_embedding_file_work", "generation_id", "status", "file_path"),
        Index("ix_embedding_file_profile_path", "repository_id", "file_path", "provider", "model", "dimension"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    generation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("embedding_index_generations.id", ondelete="CASCADE"), nullable=False
    )
    repository_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("repositories.id"), nullable=False
    )
    file_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    provider: Mapped[str] = mapped_column(String(32), nullable=False)
    model: Mapped[str] = mapped_column(String(255), nullable=False)
    dimension: Mapped[int] = mapped_column(Integer, nullable=False)
    collection_name: Mapped[str] = mapped_column(String(255), nullable=False)
    source_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="pending", server_default="pending")
    attempt_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    expected_chunk_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    verified_chunk_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    worker_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    lease_token: Mapped[str | None] = mapped_column(String(36), nullable=True)
    qdrant_mutation_pending: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="false"
    )
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_error_code: Mapped[str | None] = mapped_column(String(128), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    last_attempt_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    generation = relationship("EmbeddingIndexGeneration", back_populates="files")
    repository = relationship("Repository")
