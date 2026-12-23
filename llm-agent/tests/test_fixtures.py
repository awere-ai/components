"""Check provider excerpts and the opt-in external archive."""

import json
import os
import re
from pathlib import Path

import pytest

from awere_ai_llm_agent import sse
from awere_ai_llm_agent.wire import chat_completions

FIXTURES = Path(__file__).with_name("fixtures")


def test_verbatim_openai_stream():
    body = (FIXTURES / "openai-openapi/example-streaming.response.sse").read_bytes()
    reply = chat_completions.parse_stream(body)
    assert reply.finish == "stop"
    assert reply.raw["content"] == "Hello"


def test_openrouter_stream_merges_b2_shape():
    body = (FIXTURES / "own/openrouter-reasoning.sse").read_bytes()
    reply = chat_completions.parse_stream(body)
    text = "Check the latch.\n"
    details = [{"type": "reasoning.text", "text": text, "format": "unknown", "index": 0}]
    assert reply.raw["reasoning_details"] == details
    assert reply.raw["reasoning"] == text
    assert reply.message.content[0].opaque == details
    assert reply.usage.input_tokens == 8


def reasoning_stream(*batches):
    frames = [{"choices": [{"delta": {"reasoning_details": batch}}]} for batch in batches]
    frames.append({"choices": [{"delta": {"content": "Done."}, "finish_reason": "stop"}]})
    body = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n"
    return chat_completions.parse_stream(body.encode()).raw["reasoning_details"]


def test_openrouter_stream_groups_interleaved_indices_types_and_formats():
    text = {"type": "reasoning.text", "format": "unknown", "index": 2}
    other_index = {**text, "index": 0}
    other_format = {**text, "format": "fixture-format"}
    summary = {"type": "reasoning.summary", "index": 2, "format": "unknown", "id": "summary-fixture"}
    encrypted = {"type": "reasoning.encrypted", "index": 2, "format": "unknown", "data": "opaque-A"}
    second_encrypted = {**encrypted, "data": "opaque-B"}
    assert reasoning_stream(
        [{**text, "text": "Check"}, {**other_index, "text": "Hold"}, {**summary, "summary": "Two"}],
        [{**other_format, "text": "Extra"}, encrypted, {**text, "text": " latch"}],
        [{**other_index, "text": " door"}, {**summary, "summary": " steps"}, second_encrypted],
    ) == [
        {**text, "text": "Check latch"}, {**other_index, "text": "Hold door"},
        {**summary, "summary": "Two steps"}, {**other_format, "text": "Extra"},
        encrypted, second_encrypted,
    ]


@pytest.mark.parametrize("ambiguous", [
    {"id": "other-id"}, {"signature": "other-signature"}, {"extra": None}, {"text": ["malformed"]},
])
def test_openrouter_stream_preserves_ambiguous_group(ambiguous):
    block = {"type": "reasoning.text", "index": 0, "text": "A", "id": "fixture-id", "signature": "fixture-signature"}
    fragments = [block, {**block, "text": "B"}, {**block, **ambiguous}]
    control = [{"type": "reasoning.text", "index": 1, "text": piece} for piece in ("C", "D")]
    assert reasoning_stream(fragments, control) == [*fragments, {**control[0], "text": "CD"}]


def test_openrouter_stream_keeps_unindexed_details_and_distinguishes_null_format():
    unindexed = [{"type": "reasoning.text", "text": piece} for piece in ("A", "B")]
    missing_format = [{**entry, "index": 0} for entry in unindexed]
    null_format = [{**entry, "format": None} for entry in missing_format]
    assert reasoning_stream(unindexed, missing_format, null_format) == [
        *unindexed, {**missing_format[0], "text": "AB"}, {**null_format[0], "text": "AB"},
    ]


def test_vllm_documented_reasoning_delta():
    source = (FIXTURES / "vllm/vllm-reasoning-stream-delta.md").read_text()
    # The archived excerpt ends after the choices array in the middle of the code fence.
    first_brace = source.index("{")
    last_array = source.rindex("]")
    sample = source[first_brace:last_array + 1] + "}"
    sample = re.sub(r",(?=\s*[}\]])", "", sample)
    tail = json.dumps({"choices": [{"delta": {"content": "Four."}, "finish_reason": "stop"}]})
    stream = f"data: {json.dumps(json.loads(sample))}\n\ndata: {tail}\n\ndata: [DONE]\n\n"
    reply = chat_completions.parse_stream(stream.encode())
    assert reply.raw["reasoning"] == "is"


def test_ollama_documented_compatibility_fields():
    from awere_ai_llm_agent.external.awere_ai_messages_prompt_v1_0 import Prompt
    from awere_ai_llm_agent.schemas import Config

    source = (FIXTURES / "ollama/ollama-chat-completions-supported-fields.md").read_text()
    preset = json.loads((FIXTURES.parents[1] / "presets/ollama.json").read_text())
    config = Config.from_json(preset["config"] | {"max_context_tokens": 4096, "stream": True})
    wire, _ = chat_completions.request([], Prompt(), config)
    for field in wire.keys() - {"messages"}:
        assert f"[x] `{field}`" in source
    assert "[x] `include_usage`" in source


@pytest.mark.private
def test_external_verbatim_archive():
    location = os.environ.get("AWERE_LLM_PRIVATE_FIXTURES")
    if not location:
        pytest.skip("set AWERE_LLM_PRIVATE_FIXTURES to the archived fixture directory")
    root = Path(location)
    files = sorted(path for path in root.rglob("*") if path.is_file())
    assert files and (root / "chat-completions").is_dir()
    checked_responses = 0
    for path in files:
        body = path.read_bytes()
        assert body.strip(), path.relative_to(root)
        # Decode the entire archive and check the syntax of structured fixtures.
        # Complete Chat Completions exchanges also exercise the current codec.
        body.decode("utf-8")
        if path.suffix == ".json":
            json.loads(body)
        if path.suffix == ".sse":
            stream = body
            if path.name == "deepseek-stream-example.sse":
                # The HTML-to-text archival step collapsed the empty separator lines.
                stream = b"\n\n".join(line for line in body.splitlines() if line.strip()) + b"\n\n"
            frames = list(sse.events(stream))
            for _, data in frames:
                if data.strip() == "[DONE]":
                    continue
                try:
                    json.loads(data)
                except json.JSONDecodeError:
                    # This published Anthropic delta has a documented extra closing brace.
                    if path.name != "stream-delta-input-json.sse" or not data.endswith("}"):
                        raise
                    assert json.loads(data[:-1])["delta"]["type"] == "input_json_delta"
            if path.parent.name in ("chat-completions", "providers") and any(
                data.strip() == "[DONE]" for _, data in frames
            ):
                assert chat_completions.parse_stream(stream).message.role == "assistant"
                checked_responses += 1
        if path.parent.name == "chat-completions" and (
            path.name.endswith(".response.json") or path.name == "object-completion-example.json"
        ):
            assert chat_completions.parse(body).message.role == "assistant"
            checked_responses += 1
    assert checked_responses
