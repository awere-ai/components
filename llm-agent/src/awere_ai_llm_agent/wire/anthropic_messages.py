"""Anthropic Messages requests, replies and buffered event assembly."""

import base64
import json
import re
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import date

import awere_sdk as sdk

from .. import sse
from ..external.awere_ai_messages_completion_v1_0 import Usage
from ..external.awere_ai_messages_prompt_v1_0 import (
    Message, PartFile, PartImage, PartJson, PartLink, PartReasoning, PartRefusal, PartText,
    PartToolCall, PartToolResult, ToolChoiceAuto, ToolChoiceNone, ToolChoiceRequired, ToolChoiceTool,
)
from ..history import INSTRUCTIONS, THINKING_BLOCKS
from ..jsonschema_subset import loads
from . import Reply, fill_call_ids, tool_input_schema

API = "anthropic_messages"
VERSION_2026_10_21 = date(2026, 10, 21)
THINKING_BINDING_BETA = "thinking-binding-controls-2026-08-01"
reserved = frozenset({
    "model", "messages", "system", "max_tokens", "stream", "tools", "tool_choice",
    "thinking", "output_config", "cache_control", "temperature", "top_p", "stop_sequences",
})
TOOL_NAME = re.compile(r"[A-Za-z0-9_-]{1,128}")
CALL_ID = re.compile(r"[A-Za-z0-9_-]+")
IMAGE_TYPES = frozenset({"image/jpeg", "image/png", "image/gif", "image/webp"})
DOCUMENT_TYPES = frozenset({"application/pdf", "text/plain"})


def check_config(config):
    version = config.anthropic_settings.version
    try:
        parsed_version = date.fromisoformat(version)
        if parsed_version.isoformat() != version:
            raise ValueError
    except ValueError:
        raise sdk.Invalid("/anthropic_messages/version", "use a date in YYYY-MM-DD format") from None
    if parsed_version >= VERSION_2026_10_21:
        for setting in ("temperature", "top_p"):
            if getattr(config, setting) is not None:
                raise sdk.Invalid(f"/{setting}", f"unsupported_for_version: {setting} is unavailable in {version}")
        if "top_k" in config.extra_body:
            raise sdk.Invalid("/extra_body/top_k", f"unsupported_for_version: top_k is unavailable in {version}")


def drop_mismatched_thinking(config):
    reasoning = config.reasoning
    return config.anthropic_settings.drop_mismatched_thinking and reasoning is not None and (
        reasoning.effort is not None or reasoning.budget_tokens is not None
    )


def allows_inline_system(config):
    return config.anthropic_settings.system_messages == "inline"


def headers(config):
    dialect = config.anthropic_settings
    result = {
        "content-type": "application/json",
        "anthropic-version": dialect.version,
    }
    betas = list(dialect.beta)
    if drop_mismatched_thinking(config) and THINKING_BINDING_BETA not in betas:
        betas.append(THINKING_BINDING_BETA)
    beta = ",".join(betas)
    if beta:
        result["anthropic-beta"] = beta
    return result


def check_call_id(call_id):
    if not CALL_ID.fullmatch(call_id):
        raise sdk.Fail(f"Invalid Anthropic tool-use ID {call_id!r}", code="invalid_call_id")


def _check_tool_name(name):
    if not TOOL_NAME.fullmatch(name):
        raise sdk.Fail(f"Invalid Anthropic tool name {name!r}", code="invalid_tool_name")


def _text(text):
    return {"type": "text", "text": text}


def _json_text(value):
    return _text(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False))


def _base64_source(data, media_type):
    return {"type": "base64", "media_type": media_type, "data": base64.b64encode(data).decode("ascii")}


def _media(part, config, losses):
    if isinstance(part, PartImage) and part.data.media_type in IMAGE_TYPES:
        if part.detail is not None:
            losses.append("image_detail")
        return {"type": "image", "source": _base64_source(part.data.data, part.data.media_type)}
    if isinstance(part, PartFile):
        media_type = part.media_type or part.data.media_type
        if media_type == "application/pdf":
            source = _base64_source(part.data.data, media_type)
        elif media_type == "text/plain":
            try:
                source = {"type": "text", "media_type": media_type, "data": part.data.data.decode("utf-8")}
            except UnicodeDecodeError:
                raise sdk.Fail("Plain text documents must be UTF-8", code="unsupported_part") from None
        else:
            raise sdk.Fail("Anthropic documents must be PDF or plain text", code="unsupported_part")
        return {"type": "document", "source": source, "title": part.filename}
    if isinstance(part, PartLink):
        if not config.allow_links:
            raise sdk.Fail("Link parts require allow_links", code="link_not_allowed")
        if part.kind == "file" and part.media_type not in (None, "application/pdf"):
            raise sdk.Fail("Anthropic document URLs must point to a PDF", code="unsupported_part")
        losses.append("external_link")
        return {
            "type": "image" if part.kind == "image" else "document",
            "source": {"type": "url", "url": part.url},
        }
    raise sdk.Fail("Anthropic Messages does not support this content part", code="unsupported_part")


def _tool_result(part, config, losses):
    check_call_id(part.call_id)
    content = _blocks(part.content, config, losses)
    if part.structured is not sdk.ABSENT:
        if any(block["type"] == "text" for block in content):
            losses.append("tool_structured_omitted")
        else:
            content.append(_json_text(part.structured))
            losses.append("tool_structured_as_text")
    result = {"type": "tool_result", "tool_use_id": part.call_id, "is_error": part.is_error}
    if content:
        result["content"] = content
    return result


def _block(part, config, losses):
    if isinstance(part, PartText):
        return _text(part.text) if part.text else None
    if isinstance(part, PartJson):
        return _json_text(part.value)
    if isinstance(part, PartToolCall):
        check_call_id(part.id)
        if part.arguments is None:
            raise sdk.Fail("Anthropic tool inputs must be objects", code="invalid_tool_arguments")
        return {"type": "tool_use", "id": part.id, "name": part.name, "input": part.arguments}
    if isinstance(part, PartToolResult):
        return _tool_result(part, config, losses)
    if isinstance(part, PartReasoning):
        if part.opaque is not sdk.ABSENT:
            losses.append("opaque_reasoning")
        if part.text is not None:
            losses.append("reasoning")
        return None
    if isinstance(part, PartRefusal):
        losses.append("refusal_as_text")
        return _text(part.text) if part.text else None
    return _media(part, config, losses)


def _blocks(parts, config, losses):
    return [block for part in parts if (block := _block(part, config, losses)) is not None]


def _empty_assistant(blocks):
    return not any(block["type"] != "text" or block["text"].strip() for block in blocks)


def _inline_system_folds(history, config, removed_pause):
    entries, _ = history.request_entries(config)
    previous_role = None
    inline = []
    empty_boundary = False
    for index in range(history.instructions, len(entries)):
        entry = entries[index]
        role = entry.message.role
        if role in INSTRUCTIONS:
            if previous_role in ("user", "tool"):
                inline.append(index)
            continue
        if role == "assistant":
            if entry.replays_raw(API, config.model):
                empty = _empty_assistant(entry.raw)
            else:
                # Neutral reasoning has no Anthropic wire block.
                empty = all(isinstance(part, PartReasoning) or
                            isinstance(part, (PartText, PartRefusal)) and not part.text.strip()
                            for part in entry.message.content)
            if empty:
                empty_boundary = bool(inline)
                continue
        if role in ("user", "tool"):
            yield from inline
        inline.clear()
        empty_boundary = False
        previous_role = role
    if empty_boundary or removed_pause:
        yield from inline


def fold_inline_system(history, config, *, removed_pause=False):
    if not allows_inline_system(config) or not any(
        entry.message.role in INSTRUCTIONS for entry in history.entries[history.instructions:]
    ):
        return
    if next(_inline_system_folds(history, config, removed_pause), None) is None:
        return
    history.raise_thinking_floor("system_folded")
    # Raising the floor can leave more assistant entries empty.
    for index in list(_inline_system_folds(history, config, removed_pause)):
        entry = history.entries[index]
        blocks = _blocks(entry.message.content, config, [])
        content = [PartText(text=f"[system] {block['text']}") for block in blocks]
        # Anthropic merges adjacent user entries, including tool-result turns.
        # Keep the original entry index for active rounds and rollback.
        history.entries[index] = replace(entry, message=replace(entry.message, role="user", content=content),
                                         system_folded=True)
    history.last_input = None
    history.accounted = 0


def _history(entries, config, losses, leading_instructions):
    inline_system = allows_inline_system(config)
    system, messages = [], []
    leading = True
    for index, entry in enumerate(entries):
        message = entry.message
        if entry.system_folded:
            losses.append("inline_instructions_as_user_text")
        if message.name is not None:
            losses.append("message_name")
        role = message.role
        if role in INSTRUCTIONS:
            if role == "developer":
                losses.append("developer_as_system")
            top_level = leading if leading_instructions is None else index < leading_instructions
            if top_level:
                system.extend(_blocks(message.content, config, losses))
                continue
            if not inline_system:
                raise sdk.Fail("System and developer messages must come first", code="system_position")
            role = "system"
        leading = False
        if role == "tool":
            role = "user"
        if entry.replays_raw(API, config.model):
            ids = entry.call_ids()
            blocks = []
            for block in entry.raw:
                if block["type"] == "tool_use":
                    call_id = next(ids)
                    check_call_id(call_id)
                    block = {**block, "id": call_id}
                blocks.append(block)
        else:
            blocks = _blocks(message.content, config, losses)
        if role == "assistant" and _empty_assistant(blocks):
            losses.append("empty_assistant_omitted")
            continue
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"].extend(blocks)
        else:
            messages.append({"role": role, "content": list(blocks)})
    for index, message in enumerate(messages):
        if message["role"] == "system" and (
            index == 0 or messages[index - 1]["role"] != "user"
            or index + 1 < len(messages) and messages[index + 1]["role"] != "assistant"
        ):
            raise sdk.Fail("Inline instructions must follow a user turn and precede an assistant turn or end",
                           code="system_position")
    return system, messages


def _tools(tools, losses):
    result = []
    for tool in tools:
        _check_tool_name(tool.name)
        schema = tool_input_schema(tool.input_schema)
        if isinstance(schema["type"], list):
            schema = {**schema, "type": "object"}
            losses.append("tool_schema_narrowed")
        wire = {"name": tool.name, "input_schema": schema}
        if tool.description is not None:
            wire["description"] = tool.description
        if tool.strict is not None:
            wire["strict"] = tool.strict
        if tool.title is not None or tool.output_schema is not None or tool.annotations is not sdk.ABSENT:
            losses.append("tool_metadata")
        result.append(wire)
    return result


def _tool_choice(choice, parallel):
    if isinstance(choice, ToolChoiceNone):
        return {"type": "none"}
    if isinstance(choice, ToolChoiceTool):
        _check_tool_name(choice.name)
        result = {"type": "tool", "name": choice.name}
    elif isinstance(choice, ToolChoiceRequired):
        result = {"type": "any"}
    elif isinstance(choice, ToolChoiceAuto) or parallel is False:
        result = {"type": "auto"}
    else:
        return None
    if parallel is False:
        result["disable_parallel_tool_use"] = True
    return result


def _add_cache(body, cache):
    control = {"type": "ephemeral"}
    if cache.ttl != "5m":
        control["ttl"] = cache.ttl
    if cache.auto:
        body["cache_control"] = control
    for key in ("system", "tools"):
        if getattr(cache, key) and body.get(key):
            body[key][-1]["cache_control"] = control


def _is_cited_text(block):
    if not isinstance(block, dict) or block.get("type") != "text":
        return False
    citations = block.get("citations")
    return isinstance(citations, list) and bool(citations)


def _check_versioned_message_blocks(messages, config):
    if date.fromisoformat(config.anthropic_settings.version) < VERSION_2026_10_21:
        return
    for message in messages:
        role, blocks = message["role"], message["content"]
        if role == "assistant" and any(block["type"] == "document" for block in blocks):
            raise sdk.Fail("Assistant messages cannot contain a top-level document block",
                           code="document_in_assistant")
        if role == "user":
            for block in blocks:
                nested = block.get("content") if block["type"] == "search_result" else None
                if _is_cited_text(block) or isinstance(nested, list) and any(map(_is_cited_text, nested)):
                    raise sdk.Fail("User text blocks cannot carry non-empty citations", code="citations_in_user")


def request(history, prompt, config, *, leading_instructions=None):
    losses = []
    system, messages = _history(history, config, losses, leading_instructions)
    _check_versioned_message_blocks(messages, config)
    body = {
        **config.extra_body,
        "model": config.model,
        "messages": messages,
        "max_tokens": prompt.max_output_tokens or config.max_output_tokens,
        "stream": config.stream,
    }
    if system:
        body["system"] = system
    if prompt.tools:
        body["tools"] = _tools(prompt.tools, losses)
    choice = _tool_choice(prompt.tool_choice, prompt.parallel_tool_calls)
    if choice is not None:
        body["tool_choice"] = choice
    for key in ("temperature", "top_p"):
        if (value := getattr(config, key)) is not None:
            body[key] = value
    if config.stop is not sdk.ABSENT and config.stop is not None:
        body["stop_sequences"] = [config.stop] if isinstance(config.stop, str) else config.stop
    reasoning = config.reasoning
    output = {}
    if reasoning is not None:
        if reasoning.effort is not None:
            body["thinking"] = {"type": "adaptive"}
            output["effort"] = reasoning.effort
        elif reasoning.budget_tokens is not None:
            body["thinking"] = {"type": "enabled", "budget_tokens": reasoning.budget_tokens}
        if drop_mismatched_thinking(config):
            body["thinking"]["block_binding"] = {"prefix_mismatch_behavior": "drop_block"}
    format = prompt.response_format or config.response_format
    if format is not None:
        if format.kind != "json_schema":
            raise sdk.Fail("Anthropic Messages requires a JSON schema", code="invalid_response_format")
        output["format"] = {"type": "json_schema", "schema": format.schema}
    if output:
        body["output_config"] = output
    cache = config.anthropic_settings.cache
    if cache is not None:
        _add_cache(body, cache)
    return body, losses


FINISHES = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "tool_use": "tool_calls",
    "refusal": "refusal",
    "schema_enforcement_failed": "invalid_output",
    "pause_turn": "stop",
}


def _tokens(value):
    if type(value) is not int or value < 0:
        raise ValueError("invalid token count")
    return value


def _usage(usage):
    if usage is None:
        return None
    rows = usage.get("iterations")
    if rows is None:
        rows = [usage]
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected nonempty usage iterations")
    input_tokens = output_tokens = 0
    read = write = None
    for row in rows:
        input_tokens += _tokens(row["input_tokens"])
        output_tokens += _tokens(row["output_tokens"])
        if (tokens := row.get("cache_read_input_tokens")) is not None:
            read = (read or 0) + _tokens(tokens)
        if (tokens := row.get("cache_creation_input_tokens")) is not None:
            write = (write or 0) + _tokens(tokens)
    return Usage(input_tokens=input_tokens + (read or 0) + (write or 0), output_tokens=output_tokens,
                 cached_input_tokens=read, cache_write_tokens=write)


def _string(block, key):
    value = block[key]
    if not isinstance(value, str):
        raise ValueError(f"expected a string for {key}")
    return value


def _parse_message(payload, used_ids, call_id_count, stream_notes=()):
    if payload.get("role", "assistant") != "assistant":
        raise ValueError("expected an assistant message")
    stop = _string(payload, "stop_reason")
    raw = payload["content"]
    if not isinstance(raw, list):
        raise ValueError("expected a content block list")
    notes = list(stream_notes)
    thinking_prefix_edited = False
    if stop == "schema_enforcement_failed":
        kinds = [_string(block, "type") for block in raw]
        if "tool_use" in kinds:
            thinking_prefix_edited = any(kind in THINKING_BLOCKS for kind in kinds[kinds.index("tool_use") + 1:])
        kept = [block for block, kind in zip(raw, kinds, strict=True) if kind != "tool_use"]
        if len(kept) != len(raw):
            notes.append("tool_calls_discarded")
        raw = kept
    ids = [block.get("id") for block in raw if _string(block, "type") == "tool_use"]
    if any(call_id is not None and (not isinstance(call_id, str) or call_id and not CALL_ID.fullmatch(call_id))
           for call_id in ids):
        raise ValueError("invalid tool call ID")
    call_ids, count, filled = fill_call_ids(ids, used_ids, call_id_count)
    provider_finish = stop if stop not in FINISHES else None
    finish = FINISHES.get(stop, "tool_calls" if call_ids else "stop")
    normalized_ids = iter(call_ids)
    parts = []
    unknown = False
    for block in raw:
        kind = _string(block, "type")
        if kind == "text":
            parts.append(PartText(text=block["text"]))
        elif kind == "tool_use":
            if not isinstance(block["input"], dict):
                raise ValueError("invalid tool input")
            parts.append(PartToolCall(id=next(normalized_ids), name=block["name"], arguments=deepcopy(block["input"])))
        elif kind == "thinking":
            parts.append(PartReasoning(
                text=_string(block, "thinking"), opaque={"signature": _string(block, "signature")}, origin=API,
            ))
        elif kind == "redacted_thinking":
            parts.append(PartReasoning(opaque={"data": _string(block, "data")}, origin=API))
        else:
            unknown = True
            notes.append(f"unknown_content_block:{kind}")
    if finish == "tool_calls" and not call_ids:
        raise ValueError("tool finish without tool calls")
    if finish == "stop" and stop != "pause_turn" and not unknown and not any(
        isinstance(part, PartToolCall) or isinstance(part, PartText) and part.text.strip()
        for part in parts
    ):
        raise ValueError("empty assistant reply")
    model = payload.get("model")
    if model is not None and not isinstance(model, str):
        raise ValueError("invalid model")
    raw_usage = payload.get("usage")
    try:
        usage = _usage(raw_usage)
    except (AttributeError, KeyError, TypeError, ValueError, sdk.SchemaError):
        usage = None
    transformations = payload.get("input_transformations")
    return Reply(
        Message(role="assistant", content=parts), finish, usage, model, raw,
        invalid_usage=raw_usage is not None and usage is None, continue_turn=stop == "pause_turn",
        wire_notes=tuple(notes),
        call_id_count=count, filled_call_ids=filled,
        provider_finish=provider_finish,
        input_transformations=transformations if isinstance(transformations, list) else None,
        thinking_prefix_edited=thinking_prefix_edited,
    )


def parse(body: bytes, *, used_ids=(), call_id_count=0) -> Reply:
    payload = loads(body)
    if payload.get("type") == "error":
        raise sse.StreamError("provider_error")
    return _parse_message(payload, used_ids, call_id_count)


FRAGMENTS = {
    "text_delta": ("text", "text"),
    "thinking_delta": ("thinking", "thinking"),
    "signature_delta": ("thinking", "signature"),
}


@dataclass
class _Block:
    raw: dict
    partial_json: list[str] = field(default_factory=list)

    def add(self, delta, notes):
        kind = _string(delta, "type")
        if kind == "citations_delta":
            if self.raw.get("citations") is None:
                self.raw["citations"] = []
            self.raw["citations"].append(delta["citation"])
        elif kind == "input_json_delta":
            if self.raw["type"] in ("text", "thinking", "redacted_thinking") and "input" not in self.raw:
                raise ValueError("delta does not match the content block")
            self.partial_json.append(_string(delta, "partial_json"))
        elif kind in FRAGMENTS:
            block_type, key = FRAGMENTS[kind]
            if self.raw["type"] != block_type:
                raise ValueError("delta does not match the content block")
            self.raw[key] = self.raw.get(key, "") + _string(delta, key)
        else:
            notes.append(f"unknown_content_delta:{kind}")

    def finish(self):
        if self.partial_json or "input" in self.raw or self.raw["type"] in ("tool_use", "server_tool_use"):
            text = "".join(self.partial_json)
            self.raw["input"] = loads(text) if text.strip() else (self.raw.get("input") or {})
        return self.raw


@dataclass
class _Stream:
    message: dict | None = None
    open_blocks: dict[int, _Block] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def _index(self, payload):
        index = payload["index"]
        if type(index) is not int or index < 0:
            raise ValueError("invalid content block index")
        return index

    def _message_delta(self, payload):
        for key, value in payload["delta"].items():
            if value is None:
                continue
            if key in ("content", "usage", "model", "role"):
                continue
            previous = self.message.get(key)
            if key not in ("stop_reason", "stop_sequence") and isinstance(previous, str) and isinstance(value, str):
                value = previous + value
            self.message[key] = value
        usage = payload.get("usage")
        if isinstance(usage, dict):
            previous = self.message.get("usage")
            previous = previous if isinstance(previous, dict) else {}
            # Each key is cumulative. Delta-only streams can omit the counts
            # already provided by message_start.
            self.message["usage"] = {**previous, **{k: v for k, v in usage.items() if v is not None}}
        elif usage is not None:
            self.message["usage"] = usage
        if "input_transformations" in payload:
            self.message["input_transformations"] = payload["input_transformations"]

    def add(self, event, payload):
        if event == "message_start":
            if self.message is not None or not isinstance(payload["message"]["content"], list):
                raise ValueError("invalid message start")
            self.message = payload["message"]
            return
        if self.message is None:
            raise ValueError("stream content before message_start")
        content = self.message["content"]
        if event == "content_block_start":
            index = self._index(payload)
            if index != len(content):
                raise ValueError("unexpected content block index")
            raw = payload["content_block"]
            _string(raw, "type")
            self.open_blocks[index] = _Block(raw)
            content.append(None)
        elif event == "content_block_delta":
            self.open_blocks[self._index(payload)].add(payload["delta"], self.notes)
        elif event == "content_block_stop":
            index = self._index(payload)
            content[index] = self.open_blocks.pop(index).finish()
        elif event == "message_delta":
            self._message_delta(payload)

    def reply(self, payload, used_ids, call_id_count):
        if self.message is None or self.open_blocks:
            raise sse.StreamError("missing_stream_end")
        if "input_transformations" in payload:
            self.message["input_transformations"] = payload["input_transformations"]
        return _parse_message(self.message, used_ids, call_id_count, self.notes)


def parse_stream(body: bytes, *, used_ids=(), call_id_count=0) -> Reply:
    stream = _Stream()
    for event, data in sse.events(body):
        if event == "error":
            raise sse.StreamError("stream_error")
        if event == "ping":
            continue
        payload = loads(data)
        if event == "message":
            event = payload["type"]
            if event == "error":
                raise sse.StreamError("stream_error")
            if event == "ping":
                continue
        if event == "message_stop":
            return stream.reply(payload, used_ids, call_id_count)
        stream.add(event, payload)
    raise sse.StreamError("missing_stream_end")
