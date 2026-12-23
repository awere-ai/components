"""Shared helpers for dialect regression tests."""

import json

import awere_sdk as sdk

from test_agent import answer as chat_answer, p, stream_reply, tool, turn, user
from test_anthropic import CALL, REDACTED, TEXT, THINKING, answer as anthropic_answer, result_message


def response_stream(reason, blocks, *, stop_extra=None):
    events = [("message_start", {"message": {"content": []}})]
    for index, block in enumerate(blocks):
        events.extend([
            ("content_block_start", {"index": index, "content_block": block}),
            ("content_block_stop", {"index": index}),
        ])
    events.extend([("message_delta", {"delta": {"stop_reason": reason}}), ("message_stop", stop_extra or {})])
    payload = "".join(f"event: {event}\ndata: {json.dumps(value)}\n\n" for event, value in events)
    return sdk.Fetched(200, (), payload.encode())


def text(value):
    return {"type": "text", "text": value}


def row(role, *blocks):
    return {"role": role, "content": list(blocks)}


def body(*messages, **extra):
    return {"model": "example-model", "messages": list(messages), "max_tokens": 1024, "stream": False, **extra}


def request(requests):
    return json.loads(requests[-1].body)


def tool_wire(name="lookup", **extra):
    return {"name": name, "input_schema": {"type": "object"}, **extra}


CHAT = "chat_completions"
ANTHROPIC = "anthropic_messages"
APIS = [CHAT, ANTHROPIC]


def options(api):
    return {"api": api, **({"max_output_tokens": 1024} if api == ANTHROPIC else {})}


def answer_for(api):
    return anthropic_answer() if api == ANTHROPIC else chat_answer()


def request_at(requests, index=-1):
    return json.loads(requests[index].body)


def calls_reply(api, *ids, stream=False, reasoning=False):
    # None explicitly represents an omitted ID in the fixture.
    if api == CHAT:
        calls = [{"type": "function", "function": {"name": "lookup", "arguments": "{}"},
                  **({"id": id} if id is not None else {})} for id in ids]
        message = {"tool_calls": calls}
        if reasoning:
            message.update(reasoning_content="Check the label.", reasoning_details=[{"data": "fixture" * 1000}])
        if not stream:
            return chat_answer(text=None, finish="tool_calls", **message)
        message["tool_calls"] = [{"index": i, **call} for i, call in enumerate(calls)]
        return stream_reply({"choices": [{"delta": message, "finish_reason": "tool_calls"}]})
    blocks = [dict(CALL, id=id) if id is not None else {k: v for k, v in CALL.items() if k != "id"}
              for id in ids]
    if reasoning:
        blocks[:0] = [THINKING, dict(REDACTED, data="Zml4" * 1000), TEXT]
    if not stream:
        return anthropic_answer("tool_use", blocks=blocks)
    events = [("message_start", {"message": {"role": "assistant", "content": []}})]
    for i, block in enumerate(blocks):
        events.extend([("content_block_start", {"index": i, "content_block": block}),
                       ("content_block_stop", {"index": i})])
    events.extend([("message_delta", {"delta": {"stop_reason": "tool_use"}}), ("message_stop", {})])
    body = "".join(f"event: {event}\ndata: {json.dumps(dict(payload, type=event))}\n\n"
                   for event, payload in events)
    return sdk.Fetched(200, (), body.encode())


def begin_calls(driver):
    turn(driver, p.Prompt(messages=[user("Find it.")], tools=[tool("lookup")]))


def follow_up(driver, *ids, at):
    turn(driver, p.Prompt(messages=[result_message(id, content=[p.PartText(text="Found it.")])
                                    for id in ids] + [user("Continue.")]), at=at)


def few_shot(call_id):
    return [
        user("Example question."),
        p.Message(role="assistant", content=[p.PartToolCall(id=call_id, name="lookup", arguments={})]),
        result_message(call_id, content=[p.PartText(text="Found it.")]),
        user("New question."),
    ]


def assert_pairing(body, api, expected):
    if api == CHAT:
        ids = [call["id"] for msg in body["messages"] for call in msg.get("tool_calls", [])]
        results = [msg["tool_call_id"] for msg in body["messages"] if msg["role"] == "tool"]
    else:
        blocks = [block for msg in body["messages"] for block in msg["content"]]
        ids = [block["id"] for block in blocks if block["type"] == "tool_use"]
        results = [block["tool_use_id"] for block in blocks if block["type"] == "tool_result"]
    assert ids == results == expected


def both_apis(api):
    return {"api": api, "max_output_tokens": 1024}
