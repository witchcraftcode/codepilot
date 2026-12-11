"""Configurable LLM provider factory."""

try:
    from langchain_core.language_models.chat_models import BaseChatModel
except Exception:
    # Fallback typing for test environments without langchain
    BaseChatModel = object

from app.config import get_settings


def get_llm(temperature: float | None = None, max_tokens: int | None = None) -> BaseChatModel:
    settings = get_settings()
    temp = temperature if temperature is not None else settings.llm_temperature
    tokens = max_tokens if max_tokens is not None else settings.llm_max_tokens

    if not settings.google_api_key:
        raise ValueError("GOOGLE_API_KEY is required to use the Gemini LLM provider")

    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=settings.llm_model,
        temperature=temp,
        max_output_tokens=tokens,
        google_api_key=settings.google_api_key,
    )
