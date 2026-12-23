"""Run the externally supplied Anthropic request and reply examples through the codec."""

import base64
import binascii
import json
import os
import re
from pathlib import Path

import awere_sdk as sdk
import pytest

from awere_ai_llm_agent import sse
from awere_ai_llm_agent.history import Entry
from awere_ai_llm_agent.schemas import Reasoning
from awere_ai_llm_agent.wire import anthropic_messages as wire
from test_anthropic import an_config, p


@pytest.fixture
def archive():
    location = os.environ.get("AWERE_LLM_PRIVATE_FIXTURES")
    if not location:
        pytest.skip("set AWERE_LLM_PRIVATE_FIXTURES to the archived fixture directory")
    folder = Path(location) / "anthropic"
    assert folder.is_dir()
    return folder


def _example(path):
    data = json.loads(path.read_bytes())
    if "example" in data:
        return data["example"]
    text = data["example_text"].removeprefix("```json\n")
    # The archived tool-result excerpt includes JavaScript comments.
    text = re.sub(r"\s+//[^\n]*", "", text)
    text = re.sub(r"/\*.*?\*/", "", text)
    return json.JSONDecoder().raw_decode(text.lstrip())[0]


def _part(block):
    if block["type"] == "text":
        return p.PartText(text=block["text"])
    if block["type"] == "tool_result":
        return p.PartToolResult(
            call_id=block["tool_use_id"], content=_parts(block.get("content", [])),
            is_error=block.get("is_error", False),
        )
    source = block["source"]
    is_image = block["type"] == "image"
    assert is_image or block["type"] == "document"
    if source["type"] == "url":
        return p.PartLink(kind="image" if is_image else "file", url=source["url"])
    if source["type"] == "base64":
        try:
            data = base64.b64decode(source["data"], validate=True)
        except binascii.Error:
            # The image examples use placeholders for their binary bodies.
            data = b"fixture image"
            source["data"] = base64.b64encode(data).decode()
    else:
        assert source["type"] == "text"
        data = source["data"].encode()
    obj = sdk.Object(data, source["media_type"])
    if is_image:
        return p.PartImage(data=obj)
    block.setdefault("title", "fixture-document")
    return p.PartFile(data=obj, filename=block["title"])


def _parts(content):
    if isinstance(content, str):
        return [p.PartText(text=content)]
    return [_part(block) for block in content]


def _blocks(content):
    return [{"type": "text", "text": content}] if isinstance(content, str) else content


@pytest.mark.private
def test_anthropic_archive_requests(archive):
    examples = {}
    for path in sorted(archive.glob("*.curl.txt")):
        text = path.read_text()
        # The shell example escapes an apostrophe in the JSON string.
        examples[path.name] = json.JSONDecoder().raw_decode(text[text.index("{"):].replace("\\'", "'"))[0]
    assert len(examples) >= 8
    for name in ("request-prompt-caching-block-level.json", "request-tool-definition.json"):
        examples[name] = _example(archive / name)
    tool_definition = examples.pop("request-tool-definition.json")
    examples["request-tool-definition.json"] = {"tools": [tool_definition], "messages": []}
    for path in sorted(archive.glob("request-tool-result-*.json")):
        examples[path.name] = {"messages": [_example(path)]}

    for name, sample in examples.items():
        system = _blocks(sample.get("system", []))
        entries = [Entry(p.Message(role="system", content=_parts(system)))] if system else []
        for message in sample["messages"]:
            blocks = _blocks(message["content"])
            role = "tool" if blocks and all(b["type"] == "tool_result" for b in blocks) else message["role"]
            if blocks and blocks[0]["type"] == "tool_result" and role == "user":
                results = [b for b in blocks if b["type"] == "tool_result"]
                entries.append(Entry(p.Message(role="tool", content=_parts(results))))
                blocks = blocks[len(results):]
            entries.append(Entry(p.Message(role=role, content=_parts(blocks))))

        tool_fields = ("name", "input_schema", "description")
        tools = [{key: row[key] for key in tool_fields if key in row} for row in sample.get("tools", [])]
        choice = sample.get("tool_choice")
        format = sample.get("output_config", {}).get("format")
        auto = "cache_control" in sample
        breakpoint = next((b["cache_control"] for b in system if "cache_control" in b), None)
        conf = an_config(
            model=sample.get("model", "example-model"), max_output_tokens=sample.get("max_tokens", 1024),
            stream=sample.get("stream", False), allow_links=True,
            reasoning=Reasoning(effort="medium") if "thinking" in sample else None,
            anthropic_messages={"cache": {"system": breakpoint is not None, "auto": auto}}
            if breakpoint or auto else None,
        )
        body, _ = wire.request(entries, p.Prompt(
            tools=[p.ToolDefinition(**tool) for tool in tools],
            tool_choice=p.ToolChoiceTool(name=choice["name"]) if choice else None,
            response_format=p.ResponseFormat(kind=format["type"], schema=format["schema"]) if format else None,
        ), conf)
        for key in ("model", "max_tokens", "stream", "thinking", "cache_control", "tool_choice"):
            if key in sample:
                assert body[key] == sample[key], (name, key)
        if system:
            assert body["system"] == system, name
        if tools:
            assert body["tools"] == tools, name
        if format:
            assert body["output_config"]["format"] == format, name
        expected = []
        for message in sample["messages"]:
            blocks = _blocks(message["content"])
            for block in blocks:
                if block["type"] == "tool_result":
                    block.setdefault("is_error", False)
                    if "content" in block:
                        block["content"] = _blocks(block["content"])
            expected.append({"role": message["role"], "content": blocks})
        assert body["messages"] == expected, name


def _event(value):
    return f'event: {value["type"]}\ndata: {json.dumps(value)}\n\n'.encode()


@pytest.mark.private
def test_anthropic_archive_replies(archive):
    for name, finish in [
        ("messages-response-example.json", "stop"), ("response-document.json", "stop"),
        ("response-tool-use.json", "tool_calls"), ("response-thinking-block.json", "stop"),
    ]:
        example = _example(archive / name)
        example.setdefault("stop_reason", "end_turn")  # The thinking excerpt contains only content.
        reply = wire.parse(json.dumps(example).encode())
        assert reply.finish == finish and reply.raw == example["content"], name
    for path in sorted(archive.glob("error-envelope*.json")):
        with pytest.raises(sse.StreamError, match="provider_error"):
            wire.parse(json.dumps(_example(path)).encode())

    for name, finish, block in [
        ("stream-basic.sse", "stop", "text"), ("stream-tool-use.sse", "tool_calls", "tool_use"),
        ("stream-thinking.sse", "stop", "thinking"),
    ]:
        reply = wire.parse_stream((archive / name).read_bytes())
        assert reply.finish == finish and any(row["type"] == block for row in reply.raw)
    with pytest.raises(sse.StreamError, match="stream_error"):
        wire.parse_stream((archive / "stream-error-event.sse").read_bytes())

    for path in sorted(archive.glob("stream-delta-*.sse")):
        event_data = path.read_bytes()
        (event, data), = sse.events(event_data)
        if path.name == "stream-delta-input-json.sse":
            # The archived excerpt has one extra closing brace.
            value = json.loads(data[:-1])
            event_data = _event(value)
        else:
            value = json.loads(data)
        assert event == value["type"] == "content_block_delta"
        index = value["index"]
        delta = value["delta"]
        kind, key = {
            "input_json_delta": ("tool_use", "partial_json"),
            "text_delta": ("text", "text"),
            "thinking_delta": ("thinking", "thinking"),
            "signature_delta": ("thinking", "signature"),
        }[delta["type"]]
        block = {"type": kind}
        extra = b""
        if kind == "thinking":
            block.update(thinking="", signature="")
        if kind == "tool_use":
            block.update(id="archive-call", name="lookup", input={})
            # Complete the isolated JSON fragment independently of its key or value.
            suffix = '"}'
            extra = _event({**value, "delta": {**delta, key: suffix}})
            expected = json.loads(delta[key] + suffix)
        start = _event({"type": "message_start", "message": {
            "role": "assistant", "content": [{"type": "text", "text": "Fixture prefix."}] * index,
        }})
        stop_reason = "tool_use" if kind == "tool_use" else "max_tokens"
        stream = (start + _event({"type": "content_block_start", "index": index, "content_block": block})
                  + event_data.rstrip() + b"\n\n" + extra
                  + _event({"type": "content_block_stop", "index": index})
                  + _event({"type": "message_delta", "delta": {"stop_reason": stop_reason}})
                  + _event({"type": "message_stop"}))
        reply = wire.parse_stream(stream)
        assert reply.raw[index]["input" if kind == "tool_use" else key] == (
            expected if kind == "tool_use" else delta[key]
        )
