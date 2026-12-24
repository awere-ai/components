"""Exercise credential mediation, logical delivery, and reuse of a debug recording."""

import json
import os
import secrets
import shutil
import ssl
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

PROJECT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).with_name("fixtures")
HOST = "provider.test"
EXTRA_HEADER = "x-openrouter-title"

TOOL_SOURCE = """
import awere_sdk as sdk
from .external.awere_ai_messages_tool_call_v1_0 import ToolCall
from .external.awere_ai_messages_tool_result_v1_0 import ToolResult, PartText

from .schemas import TestToolConfig

class Tool(sdk.Component[TestToolConfig, None]):
    deterministic = True
    call = sdk.In(ToolCall)
    result = sdk.Out(ToolResult)

    def initialize(self, ctx, config):
        return None

    @call.handler
    def answer(self, ctx, event):
        ctx.emit(self.result, ToolResult(
            call_id=event.value.call_id, content=[PartText(text="Local result.")],
        ), to=event.sender, after="1/2")
"""

AGENT_SOURCE = f"""
from .agent import Agent

class HeaderAgent(Agent):
    def _endpoint(self, ctx):
        url, headers = super()._endpoint(ctx)
        return url, {{**headers, {EXTRA_HEADER!r}: "Offline fixture"}}
"""


def _run_cli(cwd, env, *args):
    if args[:2] in {("awere", "run"), ("awere", "derive"), ("awere", "rerun")}:
        args += ("--allow-environment-mismatch",)
    return subprocess.run(
        args, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=90,
    )


def _command(cwd, env, *args):
    result = _run_cli(cwd, env, *args)
    assert result.returncode == 0, f"{args}:\n{result.stdout}"
    return result.stdout


def _certificate(root, run):
    run("openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", "ca.key",
        "-out", "ca.pem", "-days", "1", "-subj", "/CN=offline-test-ca",
        "-addext", "basicConstraints=critical,CA:TRUE")
    run("openssl", "req", "-newkey", "rsa:2048", "-nodes", "-keyout", "server.key",
        "-out", "server.csr", "-subj", f"/CN={HOST}")
    (root / "server.ext").write_text(f"subjectAltName=DNS:{HOST}\nextendedKeyUsage=serverAuth\n")
    run("openssl", "x509", "-req", "-in", "server.csr", "-CA", "ca.pem", "-CAkey", "ca.key",
        "-CAcreateserial", "-out", "server.pem", "-days", "1", "-extfile", "server.ext")


def _project(root, run):
    project = root / "project"
    package = project / "src" / "awere_ai_llm_agent"
    shutil.copytree(PROJECT / "src" / "awere_ai_llm_agent", package,
                    ignore=shutil.ignore_patterns("__pycache__"))
    (package / "header_agent.py").write_text(AGENT_SOURCE)
    (package / "tool.py").write_text(TOOL_SOURCE)
    with (package / "schemas.py").open("a") as out:
        out.write("""
@sdk.schema(id="awere-ai.llm-agent.test-tool", version="1.0")
class TestToolConfig(sdk.Struct):
    pass
""")
    settings = (PROJECT / "pyproject.toml").read_text()
    settings = settings.replace(
        'components = ["awere_ai_llm_agent.agent:Agent"]',
        '''components = [
  "awere_ai_llm_agent.agent:Agent",
  "awere_ai_llm_agent.header_agent:HeaderAgent",
  "awere_ai_llm_agent.tool:Tool",
]''',
    )
    (project / "pyproject.toml").write_text(settings)
    schemas = root / "messages"
    shutil.copytree(PROJECT.parent / "messages" / "src", schemas / "src",
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(PROJECT.parent / "messages" / "pyproject.toml", schemas / "pyproject.toml")
    run("awere-sdk", "pack", str(schemas))
    run("awere-sdk", "schema", "sync", "--cache", str(root / "schema-cache"),
        "--from", str(schemas / "build"), directory=project)
    run("awere-sdk", "pack", "--cache", str(root / "schema-cache"), directory=project)
    return schemas / "build", project / "build"


def _spec(port, *, extra_header, plain, api):
    anthropic = api == "anthropic_messages"
    path = "/v1/messages" if anthropic else "/v1/chat/completions"
    agent = "awere-ai.llm-agent.agent" if plain else "awere-ai.llm-agent.header-agent"
    need, auth_header = ("provider_key", "x-api-key") if plain else ("provider", "authorization")
    tool = "awere-ai.llm-agent.tool"
    return {
        "format": "awere.run-spec", "version": 1,
        "components": {agent: "0.1.0", tool: "0.1.0"},
        "instances": {
            "agent": {
                "component": agent,
                "config": {
                    "api": api, "model": "example-model", "max_context_tokens": 16384,
                    "tools": [{"tool": {"name": "lookup", "input_schema": {}}, "instance": "tool"}],
                    "retry": {"waits": []}, "tool_timeout": "1",
                    **({"max_output_tokens": 1024, "stream": True,
                        "anthropic_messages": {"beta": ["first-beta", "second-beta"]}} if anthropic else {}),
                },
                "network": [HOST], "network_bindings": {need: HOST},
                "credentials": {need: "fixture"},
            },
            "tool": {"component": tool, "config": {}},
        },
        "connections": [
            {"from": "agent.tool_call", "to": "tool.call"},
            {"from": "tool.result", "to": "agent.tool_result"},
        ],
        "options": {
            "seed": 3, "isolation": "debug", "timebase": 1000, "end": {"logical_end": "6"},
            "failure_preset": "strict", "checkpoints": ["11/4"] if plain else [],
            "injections": [{
                "at": "1", "instance": "agent", "port": "prompt", "value": {
                    "id": "test", "messages": [
                        {"role": "user", "content": [{"type": "text", "text": "Test."}]},
                    ],
                },
            }],
        },
        "credential_identities": {
            "fixture": {"use": "mediated", "scope": f"{HOST}{path}", "placeholder": "fixture-placeholder"},
        },
        "network": {"routes": {HOST: {
            "target": "real", "scheme": "https", "pin": {"address": "127.0.0.1", "port": port},
            "credentials": ["fixture"], "methods": ["POST"], "paths": [path], "query": [],
            "request_headers": [
                auth_header, "content-type",
                *(["anthropic-version", "anthropic-beta"] if anthropic else []),
                *([EXTRA_HEADER] if extra_header else []),
            ],
            "response_headers": ["content-type", "retry-after"],
            "duration_source": {"kind": "declared", "duration": "3/2"},
            "timeout": "5", "limits": {"requests": 2, "bytes": "none"}, "side_effects": False,
        }}},
    }


@pytest.mark.slow
@pytest.mark.parametrize("api", ["chat_completions", "anthropic_messages"])
def test_debug_recording(tmp_path, api):
    anthropic = api == "anthropic_messages"
    env = os.environ.copy()
    env["AWERE_TEST_DUMMY"] = secrets.token_hex(16)
    env["XDG_CACHE_HOME"] = str(tmp_path / "cache")
    env["TMPDIR"] = str(tmp_path)

    def run(*args, directory=tmp_path):
        return _command(directory, env, *args)

    _certificate(tmp_path, run)
    env["SSL_CERT_FILE"] = str(tmp_path / "ca.pem")
    schemas, release = _project(tmp_path, run)
    experiment = tmp_path / "experiment"
    run("awere", "init", str(experiment))
    run("awere", "install", str(schemas), directory=experiment)
    run("awere", "install", str(release), directory=experiment)

    calls = []

    class Fake(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["content-length"])))
            credential = self.headers["authorization"] or self.headers["x-api-key"]
            calls.append((self.path, credential, self.headers, request))
            if anthropic:
                blocks = request["messages"][-1]["content"]
                result = blocks and blocks[0]["type"] == "tool_result"
                fixture = FIXTURES / "own" / "anthropic" / ("final.sse" if result else "attached.sse")
            elif request["messages"][-1]["role"] == "tool":
                fixture = FIXTURES / "openai-openapi" / "example-default.response.json"
            else:
                fixture = FIXTURES / "own" / "attached-call.json"
            reply = fixture.read_bytes()
            self.send_response(200)
            self.send_header("content-type", "text/event-stream" if anthropic else "application/json")
            self.send_header("content-length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Fake) as server:
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.minimum_version = ssl.TLSVersion.TLSv1_2
        tls.load_cert_chain(tmp_path / "server.pem", tmp_path / "server.key")
        server.socket = tls.wrap_socket(server.socket, server_side=True)
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            runs = [("original", False, True)]
            if not anthropic:
                runs[:0] = [("unlisted", False, False), ("listed", True, False)]
            for name, listed, plain in runs:
                spec = experiment / f"{name}.json"
                spec.write_text(json.dumps(_spec(server.server_port, extra_header=listed, plain=plain, api=api)))
                output = run("awere", "run", spec.name, "--credential", "fixture=AWERE_TEST_DUMMY",
                             directory=experiment)
                assert "succeeded" in output
            checkpoints = json.loads(run("awere", "read", "checkpoints", "original", "--json",
                                         directory=experiment))["checkpoints"]
            checkpoint, = checkpoints
            change = experiment / "model.json"
            change.write_text(json.dumps({
                "format": "awere.change-set", "version": 1,
                "changes": [{"kind": "set_config", "instance": "agent", "set": {"model": "another-model"}}],
            }))
            prior_calls = len(calls)
            derived = run("awere", "derive", "original", checkpoint["name"], "--changes", change.name,
                          "--source", f"{HOST}=live", "--credential", "fixture=AWERE_TEST_DUMMY",
                          "--name", "another-model", directory=experiment)
            assert "succeeded" in derived
            assert [call[3]["model"] for call in calls[prior_calls:]] == ["another-model"]
            del calls[prior_calls:]
        finally:
            server.shutdown()
            worker.join()

    assert len(calls) == (2 if anthropic else 6)
    for path, _, _, request in calls:
        assert path == ("/v1/messages" if anthropic else "/v1/chat/completions")
        assert request["model"] == "example-model"
    dummy = env["AWERE_TEST_DUMMY"]
    if anthropic:
        assert all(row[1] == row[2]["x-api-key"] == dummy for row in calls)
        assert all(row[2]["anthropic-version"] == "2026-10-21" for row in calls)
        assert all(row[2]["anthropic-beta"] == "first-beta,second-beta" for row in calls)
        assert all(row[3]["stream"] is True for row in calls)
        messages = calls[-1][3]["messages"]
        assert messages[-2]["content"][0]["signature"] == "fixture-signature"
        assert messages[-1]["content"][0]["content"] == [{"type": "text", "text": "Local result."}]
    else:
        assert [row[1] for row in calls] == [f"Bearer {dummy}"] * 4 + [dummy] * 2
        assert [row[2][EXTRA_HEADER] for row in calls] == [
            None, None, "Offline fixture", "Offline fixture", None, None,
        ]
        assert calls[-1][3]["messages"][-1]["content"] == "Local result."

    origin = tmp_path / "original.awere-run"
    replay = tmp_path / "replay.awere-run"
    run("awere", "export", "run", "original", "-o", str(origin), directory=experiment)
    output = run("awere", "rerun", "original", "--source", f"{HOST}=recorded",
                 "--name", "replay", directory=experiment)
    assert "succeeded" in output
    run("awere", "export", "run", "replay", "-o", str(replay), directory=experiment)
    assert "Run export: valid" in run("awere-verify", str(origin)).splitlines()
    assert "Run export: valid" in run("awere-verify", str(replay), "--source", str(origin)).splitlines()
    original_trajectory = run("awere", "read", "trajectory", "original", "--digest",
                              directory=experiment)
    replay_trajectory = run("awere", "read", "trajectory", "replay", "--digest",
                            directory=experiment)
    assert original_trajectory == replay_trajectory

    rows = run("awere", "read", "trajectory", "original", "--jsonl", directory=experiment)
    outputs = [row["record"] for line in rows.splitlines()
               if (row := json.loads(line))["part"] == "outputs"]
    assert [(row["port"], row["position"][0]) for row in outputs] == [
        ("tool_call", 2500), ("result", 3000), ("completion", 4500),
    ]
    assert outputs[-1]["value"]["finish"] == "stop"
    if anthropic:
        assert outputs[-1]["value"]["message"]["content"] == [{"type": "text", "text": "Shelf seven."}]
    exchanges = run("awere", "read", "network", "replay", directory=experiment)
    assert [json.loads(row)["record"]["source_mode"] for row in exchanges.splitlines()] == [
        "recorded", "recorded",
    ]

    change = experiment / "budget.json"
    change.write_text(json.dumps({
        "format": "awere.change-set", "version": 1,
        "changes": [{"kind": "set_config", "instance": "agent", "set": {"token_budget": 0}}],
    }))
    derived = run("awere", "derive", "original", checkpoint["name"], "--changes", change.name,
                  "--source", f"{HOST}=recorded", "--name", "derived", directory=experiment)
    assert "succeeded" in derived
    rows = run("awere", "read", "trajectory", "derived", "--jsonl", directory=experiment)
    completion, = [row["record"] for line in rows.splitlines()
                   if (row := json.loads(line))["part"] == "outputs"
                   and row["record"]["port"] == "completion"]
    assert completion["value"]["finish"] == "budget"
    assert completion["position"][0] == 3000
