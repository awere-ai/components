"""Chat Completions conversion, including provider-specific assistant fields."""

import base64
import json
import re
from copy import deepcopy
from dataclasses import dataclass, field

import awere_sdk as sdk

from .. import sse
from ..external.awere_ai_messages_completion_v1_0 import Usage
from ..external.awere_ai_messages_prompt_v1_0 import (
    Message, PartAudio, PartFile, PartImage, PartJson, PartLink, PartReasoning,
    PartRefusal, PartText, PartToolCall, PartToolResult, ToolChoiceTool,
)
from ..jsonschema_subset import loads
from . import Reply, fill_call_ids, tool_input_schema

API = "chat_completions"
reserved = frozenset({
    "model", "messages", "stream", "stream_options", "response_format", "max_tokens",
    "max_completion_tokens", "tools", "tool_choice", "parallel_tool_calls", "n",
    "temperature", "top_p", "seed", "stop", "reasoning_effort",
})
TOOL_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
CALL_ID = None  # The shared non-empty ID is sufficient for Chat Completions.
AUDIO_FORMAT = {
    "audio/wav": "wav", "audio/wave": "wav", "audio/x-wav": "wav",
    "audio/mpeg": "mp3", "audio/mp3": "mp3",
}


def check_tool_result_image(config):
    if config.chat_settings.tool_images == "refuse":
        raise sdk.Fail("Tool result images are disabled", code="unsupported_part")


def headers(config):
    return {"content-type": "application/json"}

def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _base64(data):
    return base64.b64encode(data.data).decode("ascii")


def _data_url(data, media_type=None):
    return f"data:{media_type or data.media_type};base64,{_base64(data)}"


def _content_part(part, losses):
    if isinstance(part, PartText):
        return {"type": "text", "text": part.text}
    if isinstance(part, PartJson):
        return {"type": "text", "text": _json(part.value)}
    if isinstance(part, PartImage):
        image = {"url": _data_url(part.data)}
        if part.detail is not None:
            image["detail"] = part.detail
        return {"type": "image_url", "image_url": image}
    if isinstance(part, PartAudio):
        return {"type": "input_audio", "input_audio": {
            "data": _base64(part.data), "format": AUDIO_FORMAT[part.data.media_type],
        }}
    if isinstance(part, PartFile):
        return {"type": "file", "file": {
            "file_data": _data_url(part.data, part.media_type), "filename": part.filename,
        }}
    if isinstance(part, PartLink):
        if part.kind == "image":
            losses.append("external_link")
            return {"type": "image_url", "image_url": {"url": part.url}}
    raise sdk.Fail("This part cannot be sent in Chat Completions", code="unsupported_part")


def _function_call(part):
    arguments = part.invalid_arguments if part.arguments is None else _json(part.arguments)
    return {
        "id": part.id, "type": "function",
        "function": {"name": part.name, "arguments": arguments},
    }


def _message(message, losses):
    result = {"role": message.role}
    if message.name is not None:
        result["name"] = message.name
    content, calls, refusals = [], [], []
    for part in message.content:
        if isinstance(part, PartToolCall):
            calls.append(_function_call(part))
        elif isinstance(part, PartRefusal):
            refusals.append(part.text)
        elif isinstance(part, PartReasoning):
            if part.text is not None:
                losses.append("reasoning")
            if part.opaque is not sdk.ABSENT:
                losses.append("opaque_reasoning")
        else:
            content.append(_content_part(part, losses))
    if all(part["type"] == "text" for part in content):
        result["content"] = "\n".join(part["text"] for part in content)
    else:
        result["content"] = content
    if calls:
        result["tool_calls"] = calls
        if content:
            losses.append("tool_call_part_order")
        else:
            result["content"] = None
    if refusals:
        result["refusal"] = "\n".join(refusals)
    return result


def _tool_message(part, images, losses):
    text = []
    for child in part.content:
        if isinstance(child, PartRefusal):
            text.append(child.text)
            losses.append("tool_refusal_as_text")
            continue
        wire = _content_part(child, losses)
        if wire["type"] == "image_url":
            images.append(wire)
            losses.append("tool_image_follow_up")
        elif wire["type"] == "text":
            text.append(wire["text"])
        else:
            raise sdk.Fail("Chat Completions tool messages carry text and follow-up images",
                           code="unsupported_part")
    if part.structured is not sdk.ABSENT:
        if not any(text):
            text.append(_json(part.structured))
            losses.append("tool_structured_as_text")
        else:
            losses.append("tool_structured_omitted")
    if part.is_error:
        text.insert(0, "[error]")
        losses.append("tool_error_as_text")
    return {"role": "tool", "tool_call_id": part.call_id, "content": "\n".join(text)}


def _replay(entry):
    raw = entry.raw
    content = raw.get("content")
    if isinstance(content, list) and all(part["type"] in ("text", "refusal") for part in content):
        raw = {**raw, "content": "\n".join(
            part.text for part in entry.message.content if isinstance(part, PartText)
        )}
        refusals = [part.text for part in entry.message.content if isinstance(part, PartRefusal)]
        if refusals:
            raw["refusal"] = "\n".join(refusals)
    calls = raw.get("tool_calls") or []
    if not calls and raw.get("function_call") is not None:
        raw = {key: value for key, value in raw.items() if key != "function_call"}
        calls = [{"function": entry.raw["function_call"]}]
    if calls:
        raw = {**raw, "tool_calls": [
            {**call, "id": call_id, "type": "function"}
            for call, call_id in zip(calls, entry.call_ids(), strict=True)
        ]}
    return raw


def _history(entries, model, losses):
    messages = []
    images = []
    for entry in entries:
        message = entry.message
        if message.role == "tool":
            if message.name is not None:
                losses.append("tool_message_name")
            for part in message.content:
                if not isinstance(part, PartToolResult):
                    raise sdk.Fail("A wire tool message needs a tool result", code="unsupported_part")
                messages.append(_tool_message(part, images, losses))
            continue
        if images:
            messages.append({"role": "user", "content": images})
            images = []
        if entry.replays_raw(API, model):
            messages.append(_replay(entry))
        else:
            messages.append(_message(message, losses))
    if images:
        messages.append({"role": "user", "content": images})
    return messages


def _tools(tools, losses):
    output = []
    for tool in tools:
        function = {"name": tool.name, "parameters": tool_input_schema(tool.input_schema)}
        if tool.description is not None:
            function["description"] = tool.description
        if tool.strict is not None:
            function["strict"] = tool.strict
        if tool.title is not None or tool.output_schema is not None or tool.annotations is not sdk.ABSENT:
            losses.append("tool_metadata")
        output.append({"type": "function", "function": function})
    return output


def request(history, prompt, config, *, leading_instructions=None):
    dialect = config.chat_settings
    losses = []
    body = {
        **config.extra_body,
        "model": config.model,
        "messages": _history(history, config.model, losses),
        "stream": config.stream,
    }
    limit = prompt.max_output_tokens or config.max_output_tokens
    if limit is not None:
        body[dialect.token_field] = limit
    for key in ("temperature", "top_p"):
        if (value := getattr(config, key)) is not None:
            body[key] = value
    if dialect.seed is not None:
        body["seed"] = dialect.seed
    if config.stop is not sdk.ABSENT and config.stop is not None:
        body["stop"] = config.stop
    if config.reasoning is not None and config.reasoning.effort is not None:
        body["reasoning_effort"] = config.reasoning.effort
    if prompt.tools:
        body["tools"] = _tools(prompt.tools, losses)
    if prompt.tool_choice is not None:
        choice = prompt.tool_choice
        body["tool_choice"] = (
            {"type": "function", "function": {"name": choice.name}}
            if isinstance(choice, ToolChoiceTool) else json.loads(choice.encode())["mode"]
        )
    if prompt.parallel_tool_calls is not None:
        body["parallel_tool_calls"] = prompt.parallel_tool_calls
    format = prompt.response_format or config.response_format
    if format is not None:
        body["response_format"] = {"type": format.kind}
        if format.kind == "json_schema":
            body["response_format"]["json_schema"] = {
                "name": format.name or "response", "schema": format.schema, "strict": format.strict,
            }
    if config.stream and dialect.stream_usage:
        body["stream_options"] = {"include_usage": True}
    return body, losses


FINISHES = {
    "stop": "stop", "length": "length", "tool_calls": "tool_calls",
    "function_call": "tool_calls", "content_filter": "content_filter",
}


def _call(wire, call_id):
    if wire.get("type") not in (None, "function"):
        raise ValueError("unsupported provider tool call type")
    function = wire["function"]
    arguments = function["arguments"]
    if not isinstance(arguments, str):
        raise ValueError("tool arguments must be a string")
    try:
        value = loads(arguments) if arguments.strip() else {}
    except (ValueError, RecursionError):
        value = None
    return PartToolCall(
        id=call_id, name=function["name"], arguments=value if isinstance(value, dict) else None,
        invalid_arguments=None if isinstance(value, dict) else arguments,
    )


def _tool_calls(message):
    calls = message.get("tool_calls")
    if calls is None:
        return []
    if not isinstance(calls, list) or not all(isinstance(call, dict) for call in calls):
        raise ValueError("expected an array of tool calls")
    return calls


def _usage_details(usage, key):
    details = usage.get(key)
    if details is None:
        return {}
    if not isinstance(details, dict):
        raise ValueError("expected a usage details object")
    return details


def _usage(usage):
    if usage is None:
        return None
    if not isinstance(usage, dict):
        raise ValueError("expected a usage object")
    prompt_details = _usage_details(usage, "prompt_tokens_details")
    completion_details = _usage_details(usage, "completion_tokens_details")
    return Usage(
        input_tokens=usage["prompt_tokens"],
        output_tokens=usage["completion_tokens"],
        cached_input_tokens=prompt_details.get("cached_tokens"),
        cache_write_tokens=prompt_details.get("cache_write_tokens", prompt_details.get("created_cache_tokens")),
        reasoning_tokens=completion_details.get("reasoning_tokens"),
    )


def _parse_message(raw, finish, usage, model, used_ids, call_id_count):
    if not isinstance(raw, dict) or raw.get("role", "assistant") != "assistant":
        raise ValueError("expected an assistant message")
    if not isinstance(finish, str):
        raise ValueError("expected a string finish reason")
    provider_finish = finish if finish not in FINISHES else None
    finish = FINISHES.get(finish)
    content = []
    reasoning = raw.get("reasoning_content") or raw.get("reasoning")
    opaque = raw.get("reasoning_details", sdk.ABSENT)
    if isinstance(reasoning, str) or opaque is not sdk.ABSENT:
        content.append(PartReasoning(
            text=reasoning if isinstance(reasoning, str) else None,
            opaque=deepcopy(opaque) if opaque is not sdk.ABSENT else opaque, origin=API,
        ))
    text = raw.get("content")
    if isinstance(text, list):
        for part in text:
            if part["type"] == "text":
                content.append(PartText(text=part["text"]))
            elif part["type"] == "refusal":
                content.append(PartRefusal(text=part["refusal"]))
    elif isinstance(text, str) and text:
        content.append(PartText(text=text))
    elif text is not None and not isinstance(text, str):
        raise ValueError("invalid assistant content")
    refusal = raw.get("refusal")
    if refusal:
        content.append(PartRefusal(text=refusal))
    if finish == "stop" and any(isinstance(part, PartRefusal) for part in content):
        finish = "refusal"
    calls = _tool_calls(raw)
    if raw.get("function_call") is not None:
        legacy = {"function": raw["function_call"]}
        if calls:
            _call(legacy, "legacy-function-call")
        else:
            calls = [legacy]
    ids = [call.get("id") for call in calls]
    if any(call_id is not None and not isinstance(call_id, str) for call_id in ids):
        raise ValueError("invalid tool call ID")
    call_ids, count, filled = fill_call_ids(ids, used_ids, call_id_count)
    content.extend(_call(call, call_id) for call, call_id in zip(calls, call_ids, strict=True))
    if provider_finish is not None:
        finish = "tool_calls" if call_ids else "stop"
    if finish == "tool_calls" and not call_ids:
        raise ValueError("tool finish without tool calls")
    if finish == "stop" and not any(
        not isinstance(part, PartReasoning) and (
            not isinstance(part, PartText) or part.text.strip()
        ) for part in content
    ):
        raise ValueError("empty assistant reply")
    if model is not None and not isinstance(model, str):
        raise ValueError("invalid model")
    try:
        reported_usage = _usage(usage)
    except (ValueError, KeyError, TypeError, sdk.SchemaError):
        reported_usage = None
    return Reply(
        Message(role="assistant", name=raw.get("name"), content=content),
        finish, reported_usage, model, raw, invalid_usage=usage is not None and reported_usage is None,
        call_id_count=count, filled_call_ids=filled,
        provider_finish=provider_finish,
    )


def parse(body: bytes, *, used_ids=(), call_id_count=0) -> Reply:
    payload = loads(body)
    if payload.get("error") is not None:
        raise sse.StreamError("provider_error")
    choice, = payload["choices"]
    if choice.get("error") is not None or choice.get("finish_reason") == "error":
        raise sse.StreamError("provider_error")
    return _parse_message(
        choice["message"], choice["finish_reason"], payload.get("usage"), payload.get("model"),
        used_ids, call_id_count,
    )


def _merge_delta(target, delta, *, stable=(), concatenate=(), append_details=False):
    if not isinstance(delta, dict):
        raise ValueError("expected a delta object")
    for key, value in delta.items():
        previous = target.get(key)
        if key in stable:
            if value is None or value == "":
                if key == "id":
                    target.setdefault(key, value)
                continue
            if not isinstance(value, str) or previous not in (None, "", value):
                raise ValueError(f"conflicting or malformed {key} in stream delta")
        elif value is None:
            target.setdefault(key, None)
            continue
        elif append_details and key == "reasoning_details":
            if not isinstance(value, list):
                raise ValueError("expected an array of reasoning details")
            if previous is None:
                target[key] = list(value)
            else:
                previous.extend(value)
            continue
        elif concatenate is None or key in concatenate:
            if concatenate is not None and not isinstance(value, str):
                raise ValueError(f"expected a string fragment for {key}")
            if isinstance(previous, str) and isinstance(value, str):
                value = previous + value
        target[key] = value


def _join_reasoning_detail(fragments, payload):
    detail = {}
    pieces = []
    metadata = ("id", "signature") if payload == "text" else ("id",)
    for fragment in fragments:
        for field, value in fragment.items():
            previous = detail.setdefault(field, value)
            if field == payload:
                if isinstance(value, str):
                    pieces.append(value)
                elif value is not None or payload == "summary":
                    return None
            elif field in metadata:
                if value is not None:
                    if not isinstance(value, str) or previous not in (None, value):
                        return None
                    detail[field] = value
            elif field not in ("type", "index", "format"):
                return None
    if pieces:
        detail[payload] = "".join(pieces)
    return detail


def _assemble_reasoning_details(details):
    payloads = {"reasoning.text": "text", "reasoning.summary": "summary"}
    groups = {}
    for position, detail in enumerate(details):
        if not isinstance(detail, dict):
            continue
        kind, index, format = detail.get("type"), detail.get("index"), detail.get("format", sdk.ABSENT)
        if (isinstance(kind, str) and kind in payloads and type(index) is int and index >= 0
                and (format is sdk.ABSENT or format is None or isinstance(format, str))):
            groups.setdefault((kind, index, format), []).append(position)

    assembled = dict(enumerate(details))
    for (kind, _, _), positions in groups.items():
        if len(positions) == 1:
            continue
        merged = _join_reasoning_detail((details[position] for position in positions), payloads[kind])
        if merged is not None:
            # Keep the first occurrence's place even if other blocks arrived between fragments.
            first, *rest = positions
            assembled[first] = merged
            for position in rest:
                del assembled[position]
    return list(assembled.values())


@dataclass
class _Stream:
    raw: dict = field(default_factory=dict)
    calls: dict[int, dict] = field(default_factory=dict)
    finish: str | None = None
    model: str | None = None
    usage: sdk.JsonValue = None

    def add(self, chunk):
        if chunk.get("error") is not None:
            raise sse.StreamError("stream_error")
        if chunk.get("model") is not None:
            self.model = chunk["model"]
        if chunk.get("usage") is not None:
            self.usage = chunk["usage"]
        choices = chunk["choices"]
        if not choices:
            return
        choice, = choices
        if choice.get("error") is not None or choice.get("finish_reason") == "error":
            raise sse.StreamError("stream_error")
        if (finish := choice.get("finish_reason")) is not None:
            if not isinstance(finish, str):
                raise ValueError("expected a string finish reason")
            if self.finish is not None and finish != self.finish:
                raise ValueError("conflicting stream finish reasons")
            self.finish = finish
        delta = choice.get("delta")
        if delta is None:
            return
        for call in _tool_calls(delta):
            index = call["index"]
            if type(index) is not int or index < 0:
                raise ValueError("invalid streamed tool call index")
            target = self.calls.setdefault(index, {})
            _merge_delta(target, {k: v for k, v in call.items() if k not in ("index", "function")},
                         stable=("id", "type"))
            if call.get("function") is not None:
                _merge_delta(target.setdefault("function", {}), call["function"],
                             stable=("name",), concatenate=("arguments",))
        if delta.get("function_call") is not None:
            _merge_delta(self.raw.setdefault("function_call", {}), delta["function_call"],
                         stable=("name",), concatenate=("arguments",))
        _merge_delta(
            self.raw, {k: v for k, v in delta.items() if k not in ("tool_calls", "function_call")},
            stable=("role",), concatenate=None, append_details=True,
        )

    def reply(self, used_ids, call_id_count):
        if self.finish is None:
            raise sse.StreamError("missing_stream_end")
        if self.calls:
            self.raw["tool_calls"] = [self.calls[index] for index in sorted(self.calls)]
        if (details := self.raw.get("reasoning_details")):
            self.raw["reasoning_details"] = _assemble_reasoning_details(details)
        self.raw.setdefault("role", "assistant")
        return _parse_message(self.raw, self.finish, self.usage, self.model, used_ids, call_id_count)


def parse_stream(body: bytes, *, used_ids=(), call_id_count=0) -> Reply:
    stream = _Stream()
    for event, data in sse.events(body):
        if event == "error":
            raise sse.StreamError("stream_error")
        if data.strip() == "[DONE]":
            return stream.reply(used_ids, call_id_count)
        stream.add(loads(data))
    raise sse.StreamError("missing_stream_end")
