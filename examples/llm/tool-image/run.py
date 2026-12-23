"""Verify one-shot chart runs and compare exported image and text-only records."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from examples.llm.support import HOST, Experiment, add_run_arguments, loopback, write_json

from .fake_provider import CALL_ID, DESCRIPTION, TEXT_ONLY, VALUES, provider

HERE = Path(__file__).resolve().parent
PRESETS = {"chat_completions": "openai", "anthropic_messages": "anthropic"}
BINDINGS = {
    "task": ["awere-ai.messages.prompt@1.0", "awere-ai.messages.completion@1.0"],
    "chart": ["awere-ai.messages.tool-call@1.0", "awere-ai.messages.tool-result@1.0"],
}
TOOL_TEXT = "Bar heights: 3, 7, 5."
TOOL = {
    "name": "chart",
    "description": "Draw three bars.",
    "input_schema": {
        "type": "object",
        "properties": {"values": {
            "type": "array", "minItems": 3, "maxItems": 3,
            "items": {"type": "integer", "minimum": 1, "maximum": 9},
        }},
        "required": ["values"],
    },
}


def check_pair(api, requests, image):
    first, second = requests
    assert "Make a bar chart of these numbers and describe it: 3, 7, 5." in str(first["messages"])
    if api == "chat_completions":
        tool, = first["tools"]
        assert tool["function"]["name"] == "chart"
        assistant, result = second["messages"][1:3]
        assert assistant["role"] == "assistant"
        call, = assistant["tool_calls"]
        assert (call["id"], call["function"]["name"]) == (CALL_ID, "chart")
        assert json.loads(call["function"]["arguments"]) == {"values": VALUES}
        assert result == {"role": "tool", "tool_call_id": CALL_ID, "content": TOOL_TEXT}
        if not image:
            assert len(second["messages"]) == 3
            return None
        follow_up, = second["messages"][3:]
        assert follow_up["role"] == "user"
        part, = follow_up["content"]
        assert part["type"] == "image_url"
        url = part["image_url"]["url"]
        assert part["image_url"]["detail"] == "auto"
        assert url.startswith("data:image/png;base64,")
        return base64.b64decode(url.removeprefix("data:image/png;base64,"), validate=True)

    tool, = first["tools"]
    assert tool["name"] == "chart"
    assistant, user = second["messages"][1:]
    assert (assistant["role"], user["role"]) == ("assistant", "user")
    call, = assistant["content"]
    assert call == {"type": "tool_use", "id": CALL_ID, "name": "chart", "input": {"values": VALUES}}
    result, = user["content"]
    assert (result["type"], result["tool_use_id"]) == ("tool_result", CALL_ID)
    assert not result.get("is_error")
    text, *parts = result["content"]
    assert text == {"type": "text", "text": TOOL_TEXT}
    if not image:
        assert parts == []
        return None
    part, = parts
    assert part["type"] == "image"
    assert (part["source"]["type"], part["source"]["media_type"]) == ("base64", "image/png")
    return base64.b64decode(part["source"]["data"], validate=True)


def sizes(export, png):
    with ZipFile(export) as archive:
        members = archive.infolist()
        records = [entry for entry in members if entry.filename.startswith("run/journals/")]
        objects = [entry for entry in members if entry.filename.startswith("objects/")]
        assert records
        if png is not None:
            member = "objects/sha256-" + hashlib.sha256(png).hexdigest()
            image, = [entry for entry in objects if entry.filename == member]
            assert archive.read(image) == png
        return export.stat().st_size, sum(entry.file_size for entry in records), sum(
            entry.file_size for entry in objects)


def check_completions(experiment, run, attempts, image):
    evidence = [row for row in experiment.rows("evidence", run) if row["instance"] == "task"]
    assert len(evidence) == attempts
    for row in evidence:
        assert row["record"] == {
            "prompt_id": "chart-task", "model": "chart-model", "finish": "stop",
            "text": [DESCRIPTION if image else TEXT_ONLY],
        }


def run(work, api, image_digest=None, backend="apptainer", *, l2=False):
    experiment = Experiment(work, "llm-agent", "examples/llm/tool-image/components/task",
                            "examples/llm/tool-image/components/chart", bindings=BINDINGS,
                            l2=l2, image=image_digest, backend=backend)
    spec = json.loads((HERE / "tool-image.json").read_text())
    spec["options"]["isolation"] = experiment.isolation
    with provider(api) as (port, requests):
        spec["network"], (agent,) = loopback(PRESETS[api], port, "chart-model")
        agent["config"]["tools"] = [{"instance": "chart", "tool": TOOL}]
        spec["instances"]["agent"] = agent
        measurements = {}
        for label, image in (("image", True), ("text", False)):
            spec["instances"]["chart"]["config"] = {"include_image": image}
            definition = write_json(experiment.directory / f"{label}.json", spec)
            start = len(requests)
            experiment.execute("run", definition)
            png = check_pair(api, requests[start:], image)
            if image:
                assert png.startswith(b"\x89PNG\r\n\x1a\n")
                original_png = png
            measurements[label] = sizes(experiment.export(label), png)
            check_completions(experiment, label, 1, image)

        checkpoint = experiment.checkpoint("image")
        for attempt in (2, 3):
            start = len(requests)
            experiment.execute("restore", "image", checkpoint, "--source", f"{HOST}=live")
            assert check_pair(api, requests[start:], True) == original_png
            export = experiment.export("image", label=f"image-attempt-{attempt}")
            measurements[f"image x{attempt}"] = sizes(export, original_png)
            check_completions(experiment, "image", attempt, True)

    print(f"{api} (bytes)")
    print(f"{'result':16}{'export':>10}{'journal':>10}{'objects':>10}")
    for label, counts in measurements.items():
        print(f"{label:16}" + "".join(f"{count:10d}" for count in counts))
    delta = [image - text for image, text in zip(measurements["image"], measurements["text"], strict=True)]
    print(f"{'image delta':16}" + "".join(f"{count:10d}" for count in delta))
    print(f"PNG: {len(original_png)} bytes, one ZIP member across three attempts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_arguments(parser)
    parser.add_argument("--api", choices=PRESETS, required=True)
    args = parser.parse_args()
    run(args.work, args.api, args.image, backend=args.backend, l2=args.l2)
