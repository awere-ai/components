"""Run the same discussion workflow as the README."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from examples.llm.support import ROOT


@pytest.mark.slow
def test_discussion(tmp_path, readme_block):
    subprocess.run([sys.executable, "-B", "-m", "examples.llm.discussion.run", str(tmp_path)],
                   cwd=ROOT, check=True, timeout=180)
    spec = json.loads((tmp_path / "experiment" / "discussion.json").read_text())
    live = json.loads(Path(__file__).with_name("live").joinpath("discussion.json").read_text())
    for name in ("alice", "bob"):
        instructions = spec["instances"][name]["config"]["system"]
        assert f"You are {name}" in instructions
        assert "one or two sentences per post" in instructions
        assert instructions == live["instances"][name]["config"]["system"]
    transcript = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c",
         readme_block("discussion", "Read the transcript", "bash")],
        cwd=ROOT, env=dict(os.environ, work=str(tmp_path)), check=True, timeout=30,
        capture_output=True, text=True,
    )
    expected = readme_block("discussion", "Read the transcript", "text").splitlines()
    assert [line for line in transcript.stdout.splitlines() if line.startswith("#general/5 ")] == expected
