from types import SimpleNamespace

import pytest

from agents import base as base_module
from agents.base import BaseAgent


class ValidationAgent(BaseAgent):
    name = "validation"

    def get_system_prompt(self):
        return "Analyze code."

    async def retrieve_context(self, state):
        return []


class FakeLLM:
    def __init__(self, content):
        self.content = content

    async def ainvoke(self, messages):
        return SimpleNamespace(content=self.content)


@pytest.fixture
def agent(monkeypatch):
    monkeypatch.setattr(base_module, "VectorStore", lambda: object())
    return ValidationAgent()


@pytest.mark.asyncio
async def test_agent_rejects_empty_or_malformed_model_output(agent):
    agent._llm = FakeLLM("{}")
    with pytest.raises(RuntimeError, match="incomplete analysis"):
        await agent.run({"repository_id": "repo", "repo_metadata": {}})

    agent._llm = FakeLLM("not json")
    with pytest.raises(RuntimeError, match="invalid analysis JSON"):
        await agent.run({"repository_id": "repo", "repo_metadata": {}})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content",
    [
        [{"type": "text", "text": '{"score": 81, "summary": "List response", "findings": []}'}],
        {"score": 82, "summary": "Parsed response", "findings": []},
    ],
)
async def test_agent_accepts_gemini_content_blocks_and_parsed_objects(agent, content):
    agent._llm = FakeLLM(content)

    result = await agent.run({"repository_id": "repo", "repo_metadata": {}})

    assert result["score"] in {81, 82}
    assert result["summary"] in {"List response", "Parsed response"}
    assert result["findings"] == []


@pytest.mark.asyncio
async def test_agent_reports_incomplete_findings_shape(agent):
    agent._llm = FakeLLM('{"score": 81, "summary": "Reviewed", "findings": ["bad"]}')

    with pytest.raises(RuntimeError, match="each finding must be an object"):
        await agent.run({"repository_id": "repo", "repo_metadata": {}})


@pytest.mark.asyncio
async def test_agent_does_not_replace_llm_initialization_failure_with_dummy(agent, monkeypatch):
    def fail_provider_init():
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr(base_module, "get_llm", fail_provider_init)
    with pytest.raises(RuntimeError, match="provider unavailable"):
        await agent._ensure_llm()
