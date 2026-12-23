import base64
import json
import subprocess
from pathlib import Path

import awere_sdk as sdk
import pytest
from awere_sdk.testing import Driver

from awere_ai_messages.schemas import (
    AudioPart,
    AutoToolChoice,
    ChannelAddress,
    DirectAddress,
    Envelope,
    LinkPart,
    Completion,
    ImagePart,
    Message,
    Prompt,
    TextPart,
    ToolCallPart,
    ToolChoice,
    ToolDefinition,
    ToolResultPart,
    Usage,
)


PROJECT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = "1.0"
ROOTS = {
    "message": "Message",
    "prompt": "Prompt",
    "completion": "Completion",
    "tool": "ToolDefinition",
    "tool-call": "ToolCall",
    "tool-result": "ToolResult",
    "envelope": "Envelope",
}

# A 1×1 RGB PNG.
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGOYcOA/"
    "AAQzAlBapFDUAAAAAElFTkSuQmCC"
)


@pytest.fixture(scope="module")
def examples():
    return {
        "p1": Prompt(
            id="p1",
            messages=[Message(role="user", content=[TextPart(text="Weather in Paris?")])],
            tools=[
                ToolDefinition(
                    name="get_weather",
                    description="Current weather",
                    input_schema={
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                        "additionalProperties": False,
                    },
                )
            ],
            tool_choice=AutoToolChoice(),
        ),
        "completion": Completion(
            prompt_id="p1",
            finish="tool_calls",
            model="example-model",
            usage=Usage(input_tokens=81, output_tokens=17),
            message=Message(
                role="assistant",
                content=[
                    ToolCallPart(
                        id="call_1", name="get_weather", arguments={"city": "Paris"}
                    )
                ],
            ),
        ),
        "p2": Prompt(
            id="p2",
            messages=[
                Message(
                    role="tool",
                    content=[
                        ToolResultPart(
                            call_id="call_1",
                            content=[TextPart(text="14 °C, light rain")],
                            structured={"temp_c": 14, "sky": "rain"},
                        )
                    ],
                )
            ],
        ),
        "p3": Prompt(
            id="p3",
            messages=[
                Message(
                    role="user",
                    content=[
                        TextPart(text="What is in this chart?"),
                        ImagePart(data=sdk.Object(PNG, "image/png"), detail="auto"),
                    ],
                )
            ],
        ),
    }


@sdk.schema(id="awere-ai.messages.test-config", version="1.0")
class EmptyConfig(sdk.Struct):
    pass


class PromptEcho(sdk.Component[EmptyConfig, None]):
    lookahead = "1"
    prompt = sdk.In(Prompt)
    echo = sdk.Out(Prompt)

    def initialize(self, ctx, config):
        return None

    @prompt.handler
    def on_prompt(self, ctx, input):
        ctx.emit(self.echo, input.value, after=1)


@pytest.mark.parametrize("example", ["p1", "completion", "p2"])
def test_text_and_tool_round_trip(examples, example):
    value = examples[example]
    assert type(value).decode(value.encode()) == value


def test_image_round_trip(examples, tmp_path):
    prompt = examples["p3"]
    image = prompt.messages[0].content[1].data
    assert json.loads(prompt.encode())["messages"][0]["content"][1]["data"] == {
        "digest": image.digest,
        "size": len(PNG),
        "media_type": "image/png",
    }
    with Driver(PromptEcho, config=EmptyConfig(), workdir=tmp_path / "driver") as driver:
        driver.inject(PromptEcho.prompt, prompt, at=1)
        driver.run_until(2)
        assert [output.value for output in driver.outputs(PromptEcho.echo)] == [prompt]


def test_optional_json_distinguishes_null_from_absence():
    absent = Prompt(messages=[])
    null = Prompt(messages=[], state=None)
    assert "state" not in json.loads(absent.encode())
    assert json.loads(null.encode())["state"] is None
    assert Prompt.decode(absent.encode()).state is sdk.ABSENT
    assert Prompt.decode(null.encode()).state is None


def test_wide_values_accepted():
    # Values any provider or tool may use must be accepted; consumers narrow them.
    for media_type in ("image/avif", "image/bmp", "image/heic", "image/heif", "image/svg+xml", "image/tiff"):
        ImagePart(data=sdk.Object(b"x", media_type))
    for media_type in ("audio/aac", "audio/aiff", "audio/flac", "audio/mp3", "audio/mp4", "audio/ogg", "audio/webm"):
        AudioPart(data=sdk.Object(b"x", media_type))
    ToolDefinition(name="server.tool-name_" + "x" * 110, input_schema={})
    LinkPart(url="file:///tmp/x.txt", kind="file")
    LinkPart(url="mcp://server/resource", kind="file")
    long_name = "member-" + "x" * 200
    Envelope(
        id="@" + "+".join(f"m{i:02d}-" + "x" * 60 for i in range(64)) + "/1",
        sender=long_name,
        to=DirectAddress(members=[long_name, "group-12"]),
        time="7/2",
        content=[TextPart(text="x" * (2 * 1024 * 1024))],
    )


@pytest.mark.parametrize(
    ("make_value", "pointer"),
    [
        pytest.param(
            lambda: ImagePart(data=sdk.Object(b"placeholder", "image/x-icon")),
            "/data/media_type",
            id="image-media-type",
        ),
        pytest.param(
            lambda: ToolDefinition(name="bad name", input_schema={}),
            "/name",
            id="tool-name",
        ),
        pytest.param(
            lambda: ToolChoice.from_json({"mode": "unknown"}),
            "/mode",
            id="tool-choice",
        ),
        pytest.param(
            lambda: Message.decode(b'{"role":"user","content":[],"extra":false}'),
            "/extra",
            id="unknown-field",
        ),
        pytest.param(
            lambda: ToolDefinition(name="x" * 129, input_schema={}),
            "/name",
            id="tool-name-length",
        ),
        pytest.param(
            lambda: LinkPart(url="no-scheme.example/a", kind="file"),
            "/url",
            id="link-not-absolute",
        ),
        pytest.param(
            lambda: Usage(input_tokens=1, output_tokens=1, reasoning_tokens=-1),
            "/reasoning_tokens",
            id="usage-negative",
        ),
        pytest.param(
            lambda: Prompt(id=""),
            "/id",
            id="prompt-id-empty",
        ),
        pytest.param(
            lambda: Completion(prompt_id="", message=Message(role="assistant", content=[]), finish="stop"),
            "/prompt_id",
            id="completion-prompt-id-empty",
        ),
        pytest.param(
            lambda: Envelope(id="", sender="a", to=ChannelAddress(channel="c"), time="1", content=[]),
            "/id",
            id="envelope-id-empty",
        ),
        pytest.param(
            lambda: Envelope(id="#c/1", sender="a", to=ChannelAddress(channel="c"), time="1.5", content=[]),
            "/time",
            id="envelope-time-decimal",
        ),
        pytest.param(
            lambda: Envelope(
                id="#c/1", sender="a", to=ChannelAddress(channel="c"), time="1", content=[], reply_to=""
            ),
            "/reply_to",
            id="envelope-reply-to-empty",
        ),
    ],
)
def test_invalid_values(make_value, pointer):
    with pytest.raises(sdk.SchemaError) as error:
        make_value()
    assert error.value.pointer == pointer


def run_cli(directory, *args):
    result = subprocess.run(args, cwd=directory, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


@pytest.fixture(scope="module")
def packed(tmp_path_factory):
    directory = tmp_path_factory.mktemp("messages-release")
    release = directory / "build"
    run_cli(directory, "awere-sdk", "pack", PROJECT, "--cache", "cache", "-o", "build")
    return release


def test_release_contents_and_digests(packed):
    directory = packed.parent
    run_cli(directory, "awere", "release", "check", "build")
    descriptor = json.loads((packed / "awere-release.json").read_bytes())
    assert descriptor["name"] == "awere-ai.messages"
    assert descriptor["release_version"] == "0.1.0"
    assert descriptor["components"] == {}
    assert not (packed / "components").exists()

    expected = {
        (f"awere-ai.messages.{suffix}", SCHEMA_VERSION): root
        for suffix, root in ROOTS.items()
    }
    paths = {
        path.relative_to(packed)
        for path in (packed / "schemas").rglob("*")
        if path.is_file()
    }
    assert paths == {Path("schemas", id_, f"{version}.json") for id_, version in expected}
    for (id_, version), root in expected.items():
        document = json.loads((packed / "schemas" / id_ / f"{version}.json").read_bytes())
        assert (document["id"], document["version"], document["root"]) == (
            id_,
            version,
            {"type": root},
        )

    run_cli(directory, "awere-sdk", "pack", PROJECT, "--cache", "cache", "-o", "repacked")
    repacked = json.loads((directory / "repacked" / "awere-release.json").read_bytes())
    digests = descriptor["schemas"]
    assert {(entry["id"], entry["version"]) for entry in digests} == expected.keys()
    assert len(digests) == len(expected)
    assert digests == repacked["schemas"]


def test_cli_validates_worked_examples(packed, examples, tmp_path):
    args = []
    for name, value in examples.items():
        path = tmp_path / f"{name}.json"
        path.write_bytes(value.encode())
        suffix = "completion" if isinstance(value, Completion) else "prompt"
        args.extend([f"awere-ai.messages.{suffix}", SCHEMA_VERSION, path])
    output = run_cli(tmp_path, "awere", "schema", "validate", "--json", packed, *args)
    assert json.loads(output)["ok"] is True
