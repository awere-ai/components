"""Plan the shipped specs against the pinned image and default releases."""

import importlib
import json

import pytest

from examples.llm.support import AGENT, EXAMPLES, Experiment, preset

BINDINGS = importlib.import_module("examples.llm.tool-image.run").BINDINGS


@pytest.fixture(scope="module")
def live_experiment(tmp_path_factory):
    work = tmp_path_factory.mktemp("live-plans")
    with pytest.MonkeyPatch.context() as env:
        for key in ("OPENROUTER_API_KEY", "ANTHROPIC_API_KEY"):
            env.delenv(key, raising=False)
        return Experiment(
            work / "plan", "chat-room", "llm-agent", "examples/llm/tool-image/components/task",
            "examples/llm/tool-image/components/chart", l2=True, bindings=BINDINGS,
        )


@pytest.mark.slow
@pytest.mark.parametrize(("spec_path", "provider", "budget", "agents"), [
    ("discussion/live/discussion.json", "openrouter", 300_000, {"alice", "bob"}),
    ("tool-image/live/chat-completions.json", "openrouter", 300_000, {"agent"}),
    ("tool-image/live/anthropic-messages.json", "anthropic", 120_000, {"agent"}),
])
def test_live_plan(live_experiment, spec_path, provider, budget, agents):
    path = EXAMPLES / spec_path
    spec = json.loads(path.read_text())
    settings = preset(provider)
    host, = settings["route"]
    need = settings["need"]
    assert spec["options"]["isolation"] == "L2"
    assert spec["network"]["routes"] == settings["route"]
    llms = {name: instance for name, instance in spec["instances"].items()
            if instance["component"] == AGENT}
    assert llms.keys() == agents
    for name, instance in llms.items():
        config = instance["config"]
        assert "retry" not in config
        assert config["stream"] is True
        assert "stream_usage" not in (config.get("chat_completions") or {})
        assert config["token_budget"] == budget
        assert config["max_output_tokens"] == 2048
        if spec_path.startswith("discussion/"):
            assert f"You are {name}" in config["system"]
            assert "walking path" in config["system"]
            assert "one or two sentences per post" in config["system"]
        assert instance["network"] == [host]
        assert instance["network_bindings"] == {need: host}
        assert instance["credentials"] == {need: "llm-provider"}
    result = live_experiment.command("awere", "run", path, "--backend", "apptainer", "--plan",
                                     show=True)
    assert "planned: 3 instances, 4 connections" in result
    assert f"key llm-provider → {host}" in result
