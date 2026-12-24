"""Run the packed room with echoes and with the packed LLM agent."""

import json
import os
import shutil
import ssl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from debug_support import AGENT, ECHO, PROJECT, command, install, outputs, releases, rows, spec, write_json

HOST = "provider.test"
API_PATH = "/v1/chat/completions"


def evidence(experiment, run, code):
    log = command(experiment, "awere", "read", "evidence", run, "--instance", "room", "--jsonl")
    return [record for line in log.splitlines()
            if (record := json.loads(line)["record"]).get("code") == code]


@pytest.mark.slow
def test_debug_quiescence_rerun_and_derive(tmp_path, releases):
    experiment = install(tmp_path, *releases[:2])
    original_spec = spec(
        {"echo": {"component": ECHO, "config": {}},
         "quiet": {"component": ECHO, "config": {"template": ""}}},
        {"members": ["echo", "quiet"], "channels": [{"name": "general", "members": "all"}],
         "first": ["echo", "quiet"], "latency": "2",
         "opening": [{"sender": "host", "to": {"kind": "channel", "channel": "general"},
                      "text": "Welcome."}]},
        checkpoints=["1"],
    )
    original = write_json(experiment / "original.json", original_spec)
    assert "succeeded" in command(experiment, "awere", "run", original)
    history = rows(experiment, "original")
    posts = outputs(history, "posted")
    assert [row["value"]["id"] for row in posts] == ["#general/1", "#general/2"]
    assert [row["deliveries"] for row in posts] == [[], []]
    assert [row["position"][0] for row in outputs(history, "deliver")] == [2000, 2000, 4000]
    assert evidence(experiment, "original", "end")[0]["outcome"] == "quiescent"
    assert [row["record"]["outcome"] for row in history if row["part"] == "component_ends"] == ["quiescent"]

    origin = tmp_path / "original.awere-run"
    rerun = tmp_path / "rerun.awere-run"
    command(experiment, "awere", "export", "run", "original", "-o", str(origin))
    assert "succeeded" in command(experiment, "awere", "rerun", "original", "--name", "rerun")
    command(experiment, "awere", "export", "run", "rerun", "-o", str(rerun))
    assert "Run export: valid" in command(experiment, "awere-verify", str(origin)).splitlines()
    assert "Run export: valid" in command(experiment, "awere-verify", str(rerun), "--source", str(origin)).splitlines()

    def digest(run):
        return command(experiment, "awere", "read", "trajectory", run, "--digest")

    assert digest("original") == digest("rerun")

    checkpoint, = json.loads(command(experiment, "awere", "read", "checkpoints", "original", "--json"))["checkpoints"]
    change = write_json(experiment / "changes.json", {
        "format": "awere.change-set", "version": 1,
        "changes": [
            {"kind": "set_config", "instance": "room", "set": {"max_turns": 2}},
            {"kind": "set_config", "instance": "echo", "set": {"template": "{you} read {n} post(s)"}},
        ],
    })
    assert "succeeded" in command(
        experiment, "awere", "derive", "original", checkpoint["name"], "--changes", change, "--name", "derived",
    )
    derived = rows(experiment, "derived")
    assert [row["position"][0] for row in outputs(derived, "deliver")] == [2000, 2000]
    echo_post, = [post for post in outputs(derived, "posted") if post["value"]["sender"] == "echo"]
    assert echo_post["value"]["content"] == [{"type": "text", "text": "echo read 1 post(s)"}]
    end, = evidence(experiment, "derived", "end")
    assert (end["outcome"], end["reason"]) == ("limit", "max_turns")


def certificate(root):
    command(root, "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", "ca.key",
            "-out", "ca.pem", "-days", "1", "-subj", "/CN=offline-test-ca",
            "-addext", "basicConstraints=critical,CA:TRUE")
    command(root, "openssl", "req", "-newkey", "rsa:2048", "-nodes", "-keyout", "server.key",
            "-out", "server.csr", "-subj", f"/CN={HOST}")
    (root / "server.ext").write_text(f"subjectAltName=DNS:{HOST}\nextendedKeyUsage=serverAuth\n")
    command(root, "openssl", "x509", "-req", "-in", "server.csr", "-CA", "ca.pem", "-CAkey", "ca.key",
            "-CAcreateserial", "-out", "server.pem", "-days", "1", "-extfile", "server.ext")


def provider_spec(port, *, checkpoints=()):
    definition = spec(
        {"agent": {
            "component": AGENT,
            "config": {"api": "chat_completions", "model": "offline-model",
                       "max_context_tokens": 16384, "retry": {"waits": []}},
            "network": [HOST], "network_bindings": {"provider_key": HOST},
            "credentials": {"provider_key": "fixture"},
         }, "echo": {"component": ECHO, "config": {}}},
        {"members": ["agent", "echo"], "channels": [{"name": "general", "members": "all"}],
         "posting": "tools", "policy": "round_robin", "max_turns": 3, "latency": "1/2"},
        checkpoints=checkpoints,
    )
    definition["credential_identities"] = {
        "fixture": {"use": "mediated", "scope": f"{HOST}{API_PATH}", "placeholder": "test-placeholder"},
    }
    definition["network"] = {"routes": {HOST: {
        "target": "real", "scheme": "https", "pin": {"address": "127.0.0.1", "port": port},
        "credentials": ["fixture"], "methods": ["POST"], "paths": [API_PATH], "query": [],
        "request_headers": ["x-api-key", "content-type"], "response_headers": ["content-type"],
        "duration_source": {"kind": "declared", "duration": "3/2"},
        "timeout": "5", "limits": {"requests": 2, "bytes": "none"}, "side_effects": False,
    }}}
    return definition


@pytest.fixture
def mixed_run(tmp_path, releases):
    assert shutil.which("openssl"), "the loopback HTTPS fixture needs openssl"
    certificate(tmp_path)
    experiment = install(tmp_path, *releases)
    exchanges = []

    class FakeProvider(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["content-length"])))
            exchanges.append((self.path, self.headers["x-api-key"], request))
            if len(exchanges) == 1:
                name, arguments, call_id = "send", {
                    "to": "#general", "text": "From the provider.",
                }, "provider_send"
            else:
                name, arguments, call_id = "pass", {}, "provider_pass"
            reply = json.dumps({
                "id": "offline", "object": "chat.completion", "created": 0, "model": request["model"],
                "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                    "role": "assistant", "content": None, "tool_calls": [{
                        "id": call_id, "type": "function",
                        "function": {"name": name, "arguments": json.dumps(arguments)},
                    }],
                }}],
            }).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), FakeProvider) as server:
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.minimum_version = ssl.TLSVersion.TLSv1_2
        tls.load_cert_chain(tmp_path / "server.pem", tmp_path / "server.key")
        server.socket = tls.wrap_socket(server.socket, server_side=True)
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            original = write_json(experiment / "mixed.json", provider_spec(
                server.server_port, checkpoints=["11/4"],
            ))
            env = dict(os.environ, SSL_CERT_FILE=str(tmp_path / "ca.pem"), AWERE_ROOM_TEST_KEY="offline-fixture")
            assert "succeeded" in command(
                experiment, "awere", "run", original, "--credential", "fixture=AWERE_ROOM_TEST_KEY", env=env,
            )
            yield experiment, exchanges, env
        finally:
            server.shutdown()
            worker.join()


@pytest.mark.slow
def test_debug_packed_agent_receives_room_tool_result(mixed_run):
    experiment, exchanges, _ = mixed_run
    first, second = exchanges
    assert [item[:2] for item in exchanges] == [(API_PATH, "offline-fixture")] * 2
    assert [tool["function"]["name"] for tool in first[2]["tools"]] == ["send", "pass", "leave"]
    assert first[2]["tool_choice"] == "auto"
    assert first[2]["messages"][-1]["content"] == "[room] You are agent in #general.\nNo messages yet."
    messages = second[2]["messages"]
    assert messages[-2] == {"role": "tool", "tool_call_id": "provider_send", "content": "accepted as #general/1"}
    assert "echo heard 1 message(s)" in str(messages[-1]["content"])
    history = rows(experiment, "mixed")
    assert [row["value"]["id"] for row in outputs(history, "posted")] == [
        "#general/1", "#general/2",
    ]
    assert [row["position"][0] for row in outputs(history, "deliver")] == [500, 2500, 3000]
    assert evidence(experiment, "mixed", "end")[0]["reason"] == "max_turns"


@pytest.mark.slow
def test_debug_derive_agent_model_from_readme(tmp_path, mixed_run):
    experiment, exchanges, env = mixed_run
    checkpoint, = json.loads(command(experiment, "awere", "read", "checkpoints", "mixed", "--json"))["checkpoints"]
    readme = (PROJECT / "README.md").read_text().split("## Checkpoints\n", 1)[1]
    example = json.loads(readme.split("```json\n", 1)[1].split("```", 1)[0])
    change = write_json(experiment / "change-model.json", example)
    before = len(exchanges)
    assert "succeeded" in command(
        experiment, "awere", "derive", "mixed", checkpoint["name"], "--changes", change,
        "--name", "another-model", "--source", f"{HOST}=live", "--credential", "fixture=AWERE_ROOM_TEST_KEY", env=env,
    )
    (path, key, request), = exchanges[before:]
    assert (path, key) == (API_PATH, "offline-fixture")
    assert request["model"] == "another-model"
    assert request["messages"][-2:] == exchanges[1][2]["messages"][-2:]
    assert request["messages"][-2]["tool_call_id"] == "provider_send"
    assert evidence(experiment, "another-model", "end")[0]["reason"] == "max_turns"
    source = tmp_path / "source.awere-run"
    derived = tmp_path / "derived.awere-run"
    command(experiment, "awere", "export", "run", "mixed", "-o", str(source))
    command(experiment, "awere", "export", "run", "another-model", "-o", str(derived))
    assert "Run export: valid" in command(experiment, "awere-verify", str(source)).splitlines()
    assert "Run export: valid" in command(
        experiment, "awere-verify", str(derived), "--source", str(source),
    ).splitlines()
