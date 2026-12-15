"""Normalize JSON objects returned by LangChain chat model integrations."""

import json
import re
from typing import Any


class StructuredOutputError(ValueError):
    """Raised when an LLM response cannot be normalized to a JSON object."""


def _content_text(response: Any, *, source: str) -> str | dict[str, Any]:
    value = getattr(response, "content", response)
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        raise StructuredOutputError(
            f"{source} expected JSON text or an object, received {type(value).__name__}"
        )

    text_parts: list[str] = []
    for index, block in enumerate(value):
        if isinstance(block, str):
            text_parts.append(block)
            continue
        if isinstance(block, dict):
            block_type = block.get("type")
            if block_type in {"json", "output_json"}:
                parsed = block.get("json", block.get("data"))
                if isinstance(parsed, dict) and not text_parts and index == len(value) - 1:
                    return parsed
                raise StructuredOutputError(
                    f"{source} returned a JSON content block in an unsupported position"
                )
            text = block.get("text")
            if isinstance(text, str) and block_type in {None, "text", "output_text"}:
                text_parts.append(text)
                continue
        raise StructuredOutputError(
            f"{source} returned an unsupported content block at index {index}"
        )

    if not text_parts or not any(part.strip() for part in text_parts):
        raise StructuredOutputError(f"{source} returned no textual JSON content")
    return "".join(text_parts).strip()


def normalize_json_object(response: Any, *, source: str) -> dict[str, Any]:
    """Return an LLM response as a JSON object without stringifying structures."""
    value = getattr(response, "content", response)

    # Some structured-output integrations return the parsed object directly.
    if isinstance(value, dict):
        if value.get("type") in {"text", "output_text"} and isinstance(value.get("text"), str):
            value = value["text"]
        elif value.get("type") in {"json", "output_json"}:
            parsed = value.get("json", value.get("data"))
            if isinstance(parsed, dict):
                return parsed
            raise StructuredOutputError(f"{source} returned an invalid JSON content block")
        else:
            return value

    content = _content_text(value, source=source)
    if isinstance(content, dict):
        return content
    text = content.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise StructuredOutputError(
            f"{source} returned invalid JSON at line {exc.lineno}, column {exc.colno}"
        ) from None

    if not isinstance(parsed, dict):
        raise StructuredOutputError(
            f"{source} JSON root must be an object, received {type(parsed).__name__}"
        )
    return parsed
