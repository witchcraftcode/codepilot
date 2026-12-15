import json
from types import SimpleNamespace

import pytest

from agents.structured_output import StructuredOutputError, normalize_json_object


EXPECTED = {"score": 84, "summary": "Reviewed", "findings": []}
JSON_TEXT = json.dumps(EXPECTED)


@pytest.mark.parametrize(
    "response",
    [
        JSON_TEXT,
        f"```json\n{JSON_TEXT}\n```",
        f"Here is the result:\n```json\n{JSON_TEXT}\n```\nDone.",
        [JSON_TEXT],
        [{"type": "text", "text": JSON_TEXT}],
        SimpleNamespace(content=[{"type": "text", "text": JSON_TEXT}]),
        EXPECTED,
        {"type": "json", "json": EXPECTED},
        [{"type": "json", "json": EXPECTED}],
    ],
)
def test_normalize_json_object_supports_gemini_and_parsed_shapes(response):
    assert normalize_json_object(response, source="test output") == EXPECTED


def test_normalize_json_object_joins_text_blocks_without_stringifying_structures():
    first, second = JSON_TEXT[:24], JSON_TEXT[24:]

    assert normalize_json_object(
        [{"type": "text", "text": first}, {"type": "text", "text": second}],
        source="test output",
    ) == EXPECTED


@pytest.mark.parametrize(
    ("response", "message"),
    [
        ("not JSON", "invalid JSON at line 1, column 1"),
        ("[]", "JSON root must be an object"),
        ([{"type": "image", "data": "ignored"}], "unsupported content block at index 0"),
        ([{"type": "text", "text": "   "}], "no textual JSON content"),
    ],
)
def test_normalize_json_object_reports_malformed_shapes(response, message):
    with pytest.raises(StructuredOutputError, match=message):
        normalize_json_object(response, source="test output")
