"""Configurable embedding provider factory."""

from langchain_core.embeddings import Embeddings

from app.config import get_settings


def get_embeddings() -> Embeddings:
    settings = get_settings()

    if not settings.google_api_key:
        raise ValueError("GOOGLE_API_KEY is required to use the Gemini embedding provider")

    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        google_api_key=settings.google_api_key,
    )
