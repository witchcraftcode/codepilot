"""A repository's immutable embedding-model/collection generation."""

import uuid
from datetime import datetime

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Index, Integer, String, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.session import Base


class EmbeddingIndexGeneration(Base):
    __tablename__ = "embedding_index_generations"
    __table_args__ = (
        CheckConstraint("dimension > 0", name="ck_embedding_generation_dimension"),
        CheckConstraint(
            "status IN ('planned', 'backfilling', 'reconciling', 'validated', 'cutover', 'rolled_back', 'failed')",
            name="ck_embedding_generation_status",
        ),
        Index("ix_embedding_generation_profile", "provider", "model", "dimension", "collection_name"),
        Index("ix_embedding_generation_repo_status", "repository_id", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    repository_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("repositories.id"), nullable=False
    )
    provider: Mapped[str] = mapped_column(String(32), nullable=False)
    model: Mapped[str] = mapped_column(String(255), nullable=False)
    dimension: Mapped[int] = mapped_column(Integer, nullable=False)
    collection_name: Mapped[str] = mapped_column(String(255), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="planned", server_default="planned")
    source_revision: Mapped[str | None] = mapped_column(String(128), nullable=True)
    eligible_file_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    expected_chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    complete_file_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    verified_point_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    last_error_code: Mapped[str | None] = mapped_column(String(128), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    validated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    cutover_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    repository = relationship("Repository")
    files = relationship("EmbeddingIndexFileState", back_populates="generation", cascade="all, delete-orphan")
