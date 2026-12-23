import argparse
import runpy
import sys
from unittest.mock import Mock, call

import pytest

from examples.llm.support import Experiment, add_run_arguments


@pytest.mark.parametrize(("options", "expected"), [
    ([], ()),
    (["--image", "sha256:test"], ("--backend", "apptainer")),
    (["--image", "sha256:test", "--backend", "apptainer"], ("--backend", "apptainer")),
    (["--image", "sha256:test", "--backend", "bubblewrap"], ("--backend", "bubblewrap")),
])
def test_backend_is_forwarded_to_l2_commands(tmp_path, monkeypatch, options, expected):
    parser = argparse.ArgumentParser()
    add_run_arguments(parser)
    args = parser.parse_args([str(tmp_path), *options])
    command = Mock(return_value="run: succeeded")
    monkeypatch.setattr(Experiment, "command", command)
    experiment = Experiment(args.work, image=args.image, backend=args.backend)
    command.reset_mock()

    experiment.execute("run", "example.json")
    experiment.execute("derive", "example", "cp-1-1")
    experiment.execute("restore", "example", "cp-1-1")

    assert command.call_args_list == [
        call("awere", "run", "example.json", *expected, show=True),
        call("awere", "derive", "example", "cp-1-1", *expected, show=True),
        call("awere", "restore", "example", "cp-1-1", *expected, show=True),
    ]


@pytest.mark.parametrize(("module", "options"), [
    ("examples.llm.discussion.run", []),
    ("examples.llm.tool-image.run", ["--api", "chat_completions"]),
])
def test_runner_passes_backend_to_experiment(module, options, tmp_path, monkeypatch):
    class ExperimentStarted(Exception):
        pass

    def start(experiment, work, *projects, image, backend, **kwargs):
        assert work == tmp_path
        assert image == "sha256:test"
        assert backend == "bubblewrap"
        raise ExperimentStarted

    monkeypatch.setattr(Experiment, "__init__", start)
    monkeypatch.delitem(sys.modules, module, raising=False)
    monkeypatch.setattr(sys, "argv", [module, str(tmp_path), "--image", "sha256:test",
                                     "--backend", "bubblewrap", *options])
    with pytest.raises(ExperimentStarted):
        runpy.run_module(module, run_name="__main__")
