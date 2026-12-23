"""Pack, run and inspect local AWERE debug experiments."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]
ROOM = "awere-ai.chat-room.room"
ECHO = "awere-ai.chat-room.echo"
AGENT = "awere-ai.llm-agent.agent"


def run_cli(directory, *args, env=None):
    if args[:2] in {("awere", "run"), ("awere", "derive"), ("awere", "rerun")}:
        args += ("--allow-environment-mismatch",)
    return subprocess.run(
        args, cwd=directory, env=env, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=90,
    )


def command(directory, *args, env=None):
    operation = run_cli(directory, *args, env=env)
    assert operation.returncode == 0, f"{args}:\n{operation.stdout}"
    return operation.stdout


@pytest.fixture(scope="module")
def releases(tmp_path_factory):
    root = tmp_path_factory.mktemp("releases")
    cache = str(root / "schema-cache")
    schemas = root / "messages"
    room = root / "room"
    agent = root / "agent"
    command(PROJECT.parent, "awere-sdk", "pack", "messages", "-o", str(schemas), "--cache", cache)
    bindings = root / "bindings"
    shutil.copytree(PROJECT / "src", bindings / "src", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(PROJECT / "pyproject.toml", bindings / "pyproject.toml")
    command(bindings, "awere-sdk", "schema", "sync", "--from", str(schemas), "--cache", cache)
    command(PROJECT, "awere-sdk", "schema", "sync", "--check", "--from", str(schemas), "--cache", cache)
    command(PROJECT, "awere-sdk", "pack", "-o", str(room), "--cache", cache)
    command(PROJECT.parent, "awere-sdk", "pack", "llm-agent", "-o", str(agent), "--cache", cache)
    return schemas, room, agent


def install(root, *releases):
    experiment = root / "experiment"
    command(root, "awere", "init", str(experiment))
    for release in releases:
        command(experiment, "awere", "install", str(release))
    return experiment


def write_json(path, value):
    path.write_text(json.dumps(value))
    return path.name


def spec(participants, room_config, *, checkpoints=()):
    components = {ROOM: "0.1.0"}
    components.update({instance["component"]: "0.1.0" for instance in participants.values()})
    return {
        "format": "awere.run-spec", "version": 1, "components": components,
        "instances": {
            "room": {"component": ROOM, "config": room_config, "run_ending": True},
            **participants,
        },
        "connections": [
            connection for name in participants for connection in (
                {"from": "room.deliver", "to": f"{name}.prompt"},
                {"from": f"{name}.completion", "to": "room.inbox"},
            )
        ],
        "options": {
            "seed": 3, "isolation": "debug", "timebase": 1000, "end": {"logical_end": "12"},
            "failure_preset": "strict", "checkpoints": list(checkpoints),
        },
    }


def rows(experiment, run):
    output = command(experiment, "awere", "read", "trajectory", run, "--jsonl")
    return [json.loads(line) for line in output.splitlines()]


def outputs(trajectory, port):
    return [row["record"] for row in trajectory
            if row["part"] == "outputs" and row["record"]["port"] == port]
