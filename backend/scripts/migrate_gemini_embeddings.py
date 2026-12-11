"""Run/resume a repository embedding generation without changing app settings."""

import argparse
import asyncio
import logging
import os
import sys
import tempfile
from pathlib import Path
from uuid import UUID

from git import Repo
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.config import get_settings
from app.models.repository import Repository
from app.services.embedding_migration_embeddings import EmbeddingProfile
from app.services.gemini_embedding_migration import (
    GEMINI_MIGRATION_PROFILE,
    GeminiEmbeddingMigrationService,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-id", required=True, type=UUID)
    parser.add_argument("--branch")
    parser.add_argument(
        "--mode",
        choices=("backfill", "final-reconcile", "validate", "legacy-catch-up", "recover-pending-mutation"),
        default="backfill",
    )
    parser.add_argument("--generation-id", type=UUID)
    parser.add_argument("--file-path")
    parser.add_argument("--source-hash")
    parser.add_argument("--confirm-qdrant-recovery", action="store_true")
    parser.add_argument(
        "--source-revision",
        help="Explicit full commit SHA selected by the cutover process; never inferred as current by this tool",
    )
    parser.add_argument("--quality-reviewed", action="store_true")
    parser.add_argument("--legacy-profile-config", type=Path)
    parser.add_argument("--confirm-legacy-profile", action="store_true")
    parser.add_argument("--confirm-indexing-paused", action="store_true")
    parser.add_argument("--confirm-writes-drained", action="store_true")
    return parser


def _profile(args: argparse.Namespace) -> tuple[EmbeddingProfile, bool, bool] | tuple[EmbeddingProfile, bool, bool, dict]:
    if args.mode != "legacy-catch-up":
        return GEMINI_MIGRATION_PROFILE, False, False
    raise RuntimeError(
        "Legacy catch-up is disabled pending independent confirmation of the deployed legacy profile"
    )


def _require_legacy_runtime_collection(settings, environ=None) -> str:
    """Require an independently confirmed legacy collection for the CLI run."""
    environment = os.environ if environ is None else environ
    confirmed_collection = environment.get("GEMINI_MIGRATION_LEGACY_COLLECTION", "").strip()
    if not confirmed_collection:
        raise ValueError(
            "Set GEMINI_MIGRATION_LEGACY_COLLECTION to the independently confirmed legacy collection"
        )
    if confirmed_collection == GEMINI_MIGRATION_PROFILE.collection_name:
        raise ValueError("The confirmed legacy collection cannot be the Gemini migration target")
    if settings.qdrant_collection != confirmed_collection:
        raise ValueError(
            "QDRANT_COLLECTION must equal GEMINI_MIGRATION_LEGACY_COLLECTION during migration"
        )
    return confirmed_collection


async def _run(args: argparse.Namespace) -> int:
    settings = get_settings()
    profile_result = _profile(args)
    _require_legacy_runtime_collection(settings)
    profile, legacy_confirmed, _legacy_mode_gate, *review_parts = profile_result
    legacy_review = review_parts[0] if review_parts else None
    if args.mode in {"final-reconcile", "validate"}:
        if not args.source_revision or not args.confirm_indexing_paused or not args.confirm_writes_drained:
            raise ValueError(
                "Final reconciliation and validation require source revision, paused indexing, and drained writes"
            )
    if args.mode == "legacy-catch-up" and not (args.confirm_indexing_paused and args.confirm_writes_drained):
        raise ValueError("Legacy catch-up requires confirmation that indexing is paused and writes are drained")
    if args.mode == "recover-pending-mutation":
        if not all((args.generation_id, args.file_path, args.source_hash, args.source_revision)):
            raise ValueError(
                "Qdrant recovery requires the exact generation, file path, source hash, and source revision"
            )
        if not (
            args.confirm_qdrant_recovery
            and args.confirm_indexing_paused
            and args.confirm_writes_drained
        ):
            raise ValueError(
                "Qdrant recovery requires explicit confirmation, paused indexing, and drained writes"
            )
    engine = create_async_engine(settings.database_url, pool_pre_ping=True)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    try:
        async with session_factory() as session:
            result = await session.execute(
                select(Repository).where(Repository.id == args.repository_id)
            )
            repository = result.scalar_one_or_none()
            if repository is None:
                raise LookupError("Repository record not found")
            with tempfile.TemporaryDirectory(prefix="codepilot-embedding-migration-") as temp_dir:
                clone_kwargs = {"depth": 2}
                if args.branch or repository.default_branch:
                    clone_kwargs["branch"] = args.branch or repository.default_branch
                repo_path = Path(temp_dir)
                cloned_repo = await asyncio.to_thread(
                    Repo.clone_from,
                    repository.github_url,
                    str(repo_path),
                    **clone_kwargs,
                )
                if args.source_revision:
                    await asyncio.to_thread(cloned_repo.git.checkout, args.source_revision)
                checked_out_revision = await asyncio.to_thread(lambda: cloned_repo.head.commit.hexsha)
                if args.source_revision and checked_out_revision != args.source_revision:
                    raise ValueError("Checked-out revision does not match the requested source revision")
                service = GeminiEmbeddingMigrationService(
                    session,
                    repository.id,
                    profile=profile,
                    legacy_profile_confirmed=legacy_confirmed,
                    indexing_paused=args.confirm_indexing_paused,
                    writes_drained=args.confirm_writes_drained,
                    legacy_profile_review=legacy_review,
                )
                if args.mode == "recover-pending-mutation":
                    report = await service.recover_pending_mutation(
                        repo_path,
                        generation_id=args.generation_id,
                        file_path=args.file_path,
                        source_hash=args.source_hash,
                        intended_source_revision=args.source_revision,
                        indexing_paused=args.confirm_indexing_paused,
                        writes_drained=args.confirm_writes_drained,
                    )
                elif args.mode in {"backfill", "legacy-catch-up", "final-reconcile"}:
                    report = await service.backfill(
                        repo_path,
                        intended_source_revision=args.source_revision,
                        indexing_paused=args.confirm_indexing_paused,
                        writes_drained=args.confirm_writes_drained,
                        final_reconciliation=args.mode == "final-reconcile",
                    )
                else:
                    report = await service.validate(
                        repo_path,
                        quality_reviewed=args.quality_reviewed,
                        intended_source_revision=args.source_revision,
                        indexing_paused=args.confirm_indexing_paused,
                        writes_drained=args.confirm_writes_drained,
                    )
            if args.mode == "recover-pending-mutation":
                print(
                    "embedding-migration recovery complete "
                    f"points={report['recovered_points']} status={report['status']}"
                )
            else:
                print(
                    "embedding-generation complete "
                    f"files={report['eligible_files']} points={report['verified_points']}"
                )
        return 0
    except Exception as exc:
        logging.getLogger("codepilot.embedding_migration").error(
            "embedding_migration.command_failed error_type=%s", type(exc).__name__
        )
        print(f"Embedding migration failed ({type(exc).__name__})", file=sys.stderr)
        return 1
    finally:
        await engine.dispose()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    args = _parser().parse_args()
    raise SystemExit(asyncio.run(_run(args)))


if __name__ == "__main__":
    main()
