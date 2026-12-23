"""Load the public checker from the sibling agent sources."""

from pathlib import Path

import pytest


@pytest.fixture
def agent_checker(monkeypatch):
    agent_src = Path(__file__).resolve().parents[2] / "llm-agent" / "src"
    if not (agent_src / "awere_ai_llm_agent" / "testing.py").is_file():
        pytest.fail("agent interoperability tests require the sibling llm-agent sources and PromptChecker")
    monkeypatch.syspath_prepend(str(agent_src))

    from awere_ai_llm_agent.testing import PromptChecker

    return PromptChecker
