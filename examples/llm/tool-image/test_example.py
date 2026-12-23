"""Run the README chart workflow for both provider APIs."""

import json
import os
import subprocess
import sys

import pytest

from examples.llm.support import ROOT


@pytest.mark.slow
@pytest.mark.parametrize("api", ["chat_completions", "anthropic_messages"])
def test_tool_image(tmp_path, api, readme_block):
    work = tmp_path / api.replace("_", "-")
    subprocess.run([sys.executable, "-B", "-m", "examples.llm.tool-image.run", str(work),
                    "--api", api], cwd=ROOT, check=True, timeout=180)
    if api == "chat_completions":
        evidence = subprocess.run(
            ["bash", "-e", "-o", "pipefail", "-c",
             readme_block("tool-image", "Read the evidence", "bash")],
            cwd=ROOT, env=dict(os.environ, chart_work=str(tmp_path)), check=True, timeout=30,
            capture_output=True, text=True,
        )
        row, = map(json.loads, evidence.stdout.splitlines())
        assert row["instance"] == "task"
        assert row["record"]["text"] == ["The chart has three bars. The middle bar is tallest."]
