"""Pack SDK projects and run examples against an ephemeral loopback route."""

import json
import os
import shlex
import shutil
import subprocess
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread

EXAMPLES = Path(__file__).resolve().parent
ROOT = EXAMPLES.parents[1]
AGENT = "awere-ai.llm-agent.agent"
HOST = "provider.test"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")
    return path


def preset(name):
    return json.loads((ROOT / "llm-agent" / "presets" / f"{name}.json").read_text())


def loopback(preset_name, port, *models):
    settings = preset(preset_name)
    route, = settings["route"].values()
    route.update(scheme="http", pin={"address": "127.0.0.1", "port": port},
                 credentials=[], timeout="5", side_effects=False)
    agents = [
        {"component": AGENT,
         "config": {**settings["config"], "model": model, "scheme": "http",
                    "max_context_tokens": 16384, "retry": {"waits": []}},
         "network": [HOST], "network_bindings": {"provider_open": HOST}}
        for model in models
    ]
    return {"routes": {HOST: route}}, agents


@contextmanager
def serve(path, reply):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != path:
                self.send_error(404)
                return
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            body = json.dumps(reply(request)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1})
        thread.start()
        try:
            yield server.server_port, requests
        finally:
            server.shutdown()
            thread.join()


def chat_reply(model, message, finish="stop"):
    return {
        "id": "offline-completion", "object": "chat.completion", "created": 0, "model": model,
        "choices": [{"index": 0, "finish_reason": finish, "logprobs": None,
                     "message": {"role": "assistant", **message}}],
        "usage": {"prompt_tokens": 25, "completion_tokens": 12, "total_tokens": 37},
    }


def add_run_arguments(parser):
    parser.add_argument("work", type=Path, help="empty scratch directory")
    parser.add_argument("--image", help="installed OCI manifest digest for L2")
    parser.add_argument("--backend", choices=("apptainer", "bubblewrap"), default="apptainer",
                        help="L2 containment backend (default: apptainer)")


class Experiment:
    def __init__(self, work, *projects, bindings=None, image=None, backend="apptainer"):
        self.work = work.resolve()
        self.directory = self.work / "experiment"
        self.work.mkdir(parents=True, exist_ok=True)
        cache = self.work / "cache"
        self.image = image
        self.backend = backend
        self.environment = dict(os.environ, XDG_CACHE_HOME=str(cache),
                                APPTAINER_CACHEDIR=str(cache / "apptainer"),
                                APPTAINER_TMPDIR=str(self.work), TMPDIR=str(self.work),
                                PYTHONDONTWRITEBYTECODE="1")
        self.command("awere", "init", self.directory, cwd=self.work)
        for project in ("messages", *projects):
            name = Path(project).name
            source = self.work / "projects" / name
            shutil.copytree(ROOT / project / "src", source / "src",
                            ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
            shutil.copyfile(ROOT / project / "pyproject.toml", source / "pyproject.toml")
            release = self.work / "releases" / name
            if name != "messages":
                self.command("awere-sdk", "schema", "sync", *(bindings or {}).get(name, ()),
                             "--from", self.work / "releases" / "messages", "--cache", cache, cwd=source)
            args = ("--image", image) if image and name != "messages" else ()
            self.command("awere-sdk", "pack", source, "-o", release, "--cache", cache, *args)
            self.command("awere", "install", release)

    def command(self, *args, cwd=None, show=False):
        args = tuple(map(str, args))
        result = subprocess.run(args, cwd=cwd or self.directory, env=self.environment,
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, timeout=180)
        if result.returncode:
            raise RuntimeError(f"{shlex.join(args)} (exit {result.returncode})\n{result.stdout}")
        if show:
            print(f"$ {shlex.join(args)}\n{result.stdout}", end="", flush=True)
        return result.stdout

    def execute(self, *args):
        backend = ("--backend", self.backend) if self.image else ()
        result = self.command("awere", *args, *backend, show=True)
        assert ": succeeded" in result, result

    def checkpoint(self, run):
        result = self.command("awere", "read", "checkpoints", run, "--json")
        checkpoint, = json.loads(result)["checkpoints"]
        return checkpoint["name"]

    def export(self, run, *, label=None, source=None):
        export = self.work / f"{label or run}.awere-run"
        self.command("awere", "export", "run", run, "-o", export, show=True)
        args = ("--source", source) if source else ()
        result = self.command("awere-verify", export, *args, show=True)
        assert "Run export: valid" in result.splitlines(), result
        assert "Replay: supported" in result.splitlines(), result
        if source:
            assert "Branch from the source run: checked" in result.splitlines(), result
        return export

    def rows(self, kind, run):
        return [json.loads(line) for line in
                self.command("awere", "read", kind, run, "--jsonl").splitlines()]
