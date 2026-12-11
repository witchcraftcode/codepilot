"""Configurable embedding provider factory."""

from langchain_core.embeddings import Embeddings

from app.config import get_settings


def get_embeddings() -> Embeddings:
    settings = get_settings()

    if not settings.google_api_key:
        raise ValueError("GOOGLE_API_KEY is required to use the Gemini embedding provider")

    from google.genai.types import HttpRetryOptions
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    embeddings = GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        google_api_key=settings.google_api_key,
    )
    # LangChain's current Google adapter does not expose HttpOptions.retry_options.
    # Disable SDK retries so the application's Retry-After-aware policy is the
    # only retry layer for Gemini quota failures.
    api_client = getattr(embeddings.client, "_api_client", None)
    http_options = getattr(api_client, "_http_options", None)
    if http_options is None:
        raise RuntimeError("Unable to configure bounded Gemini embedding retries")
    http_options.retry_options = HttpRetryOptions(attempts=1)
    return embeddings
