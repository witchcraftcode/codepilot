"""Production configuration validation and Gemini defaults."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import EmbeddingProvider, LLMProvider, Settings


def valid_production_configuration(**overrides):
    values = {
        "_env_file": None,
        "app_env": "production",
        "debug": False,
        "database_url": "postgresql+asyncpg://user:password@db.example.com/codepilot",
        "redis_url": "redis://redis.example.com:6379/0",
        "qdrant_url": "https://vectors.example.com",
        "qdrant_collection": "confirmed-legacy-test-collection",
        "github_client_id": "test-client-id",
        "github_client_secret": "test-client-secret",
        "github_redirect_uri": "https://codepilot.example.com/api/v1/auth/callback",
        "jwt_secret": "a-test-only-secret-with-more-than-32-characters",
        "google_api_key": "test-google-api-key",
        "llm_provider": LLMProvider.GEMINI,
        "llm_model": "gemini-3.5-flash-lite",
        "embedding_provider": EmbeddingProvider.GEMINI,
        "embedding_model": "gemini-embedding-001",
        "vector_dimension": 3072,
    }
    values.update(overrides)
    return values


def test_production_rejects_the_development_jwt_secret():
    with pytest.raises(ValidationError, match="JWT_SECRET"):
        Settings(**valid_production_configuration(jwt_secret="codepilot-dev-secret"))


def test_production_rejects_local_service_defaults():
    with pytest.raises(ValidationError, match="REDIS_URL"):
        Settings(**valid_production_configuration(redis_url="redis://localhost:6379"))


def test_production_rejects_invalid_database_url():
    with pytest.raises(ValidationError, match="DATABASE_URL"):
        Settings(**valid_production_configuration(database_url="sqlite:///local.db"))


def test_production_rejects_missing_qdrant_collection():
    configuration = valid_production_configuration()
    configuration.pop("qdrant_collection")
    with pytest.raises(
        ValidationError,
        match="QDRANT_COLLECTION must be explicitly configured and non-empty",
    ):
        Settings(**configuration)


@pytest.mark.parametrize("collection", ["", " \t\n "])
def test_production_rejects_empty_or_whitespace_qdrant_collection(collection):
    with pytest.raises(
        ValidationError,
        match="QDRANT_COLLECTION must be explicitly configured and non-empty",
    ):
        Settings(**valid_production_configuration(qdrant_collection=collection))


def test_valid_gemini_production_configuration_is_accepted():
    settings = Settings(**valid_production_configuration())

    assert settings.llm_provider == LLMProvider.GEMINI
    assert settings.llm_model == "gemini-3.5-flash-lite"
    assert settings.embedding_provider == EmbeddingProvider.GEMINI
    assert settings.embedding_model == "gemini-embedding-001"
    assert settings.vector_dimension == 3072
    assert settings.qdrant_collection == "confirmed-legacy-test-collection"
    assert settings.database_url.startswith("postgresql+asyncpg://")


def test_production_trims_qdrant_collection_before_use():
    settings = Settings(
        **valid_production_configuration(qdrant_collection="  confirmed-legacy-test-collection  ")
    )

    assert settings.qdrant_collection == "confirmed-legacy-test-collection"


def test_development_defaults_use_gemini():
    settings = Settings(_env_file=None, app_env="development")

    assert settings.jwt_secret == "codepilot-dev-secret"
    assert settings.llm_provider == LLMProvider.GEMINI
    assert settings.llm_model == "gemini-3.5-flash-lite"
    assert settings.embedding_provider == EmbeddingProvider.GEMINI
    assert settings.embedding_model == "gemini-embedding-001"
    assert settings.vector_dimension == 3072
    assert settings.qdrant_collection == "codepilot_gemini_runtime_3072"
    assert settings.qdrant_collection != "codepilot_gemini_3072"


def test_settings_load_root_and_backend_environment_files(tmp_path, monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("QDRANT_COLLECTION", raising=False)
    root_env = tmp_path / ".env"
    backend_env = tmp_path / "backend" / ".env"
    backend_env.parent.mkdir()
    root_env.write_text(
        "LLM_MODEL=gemini-3.5-flash-lite\nQDRANT_COLLECTION=root-local-test\n",
        encoding="utf-8",
    )
    backend_env.write_text("QDRANT_COLLECTION=backend-local-test\n", encoding="utf-8")

    settings = Settings(_env_file=(backend_env, root_env), app_env="development")

    assert settings.llm_model == "gemini-3.5-flash-lite"
    assert settings.qdrant_collection == "root-local-test"


def test_configured_environment_files_include_root_and_backend_dotenv():
    repository_root = Path(__file__).resolve().parents[1]

    assert Settings.model_config["env_file"] == (
        repository_root / "backend" / ".env",
        repository_root / ".env",
    )


def test_production_requires_google_credentials():
    with pytest.raises(ValidationError, match="GOOGLE_API_KEY"):
        Settings(**valid_production_configuration(google_api_key=""))


@pytest.mark.parametrize(
    "override, message",
    [
        ({"llm_provider": LLMProvider.OPENAI}, "Unsupported LLM_PROVIDER"),
        ({"embedding_provider": EmbeddingProvider.BGE}, "Unsupported EMBEDDING_PROVIDER"),
    ],
)
def test_production_rejects_unsupported_providers(override, message):
    with pytest.raises(ValidationError, match=message):
        Settings(**valid_production_configuration(**override))


def test_production_rejects_unsupported_llm_model():
    with pytest.raises(
        ValidationError,
        match="Unsupported LLM_MODEL; only gemini-3.5-flash-lite is supported",
    ):
        Settings(**valid_production_configuration(llm_model="gemini-1.5-pro"))


def test_production_rejects_embedding_dimension_mismatch():
    with pytest.raises(ValidationError, match="VECTOR_DIMENSION"):
        Settings(**valid_production_configuration(vector_dimension=1536))
