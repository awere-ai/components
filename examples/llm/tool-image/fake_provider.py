"""Loopback Chat Completions and Messages providers for the chart task."""

import json

from examples.llm.support import chat_reply, serve

CALL_ID = "chart_1"
VALUES = [3, 7, 5]
DESCRIPTION = "The chart has three bars. The middle bar is tallest."
TEXT_ONLY = "The middle value is largest."


def chat_completions(request):
    messages = request["messages"]
    last = messages[-1]
    if last["role"] == "tool":
        return chat_reply(request["model"], {"content": TEXT_ONLY})
    if isinstance(last["content"], list):
        return chat_reply(request["model"], {"content": DESCRIPTION})
    return chat_reply(request["model"], {"content": None, "tool_calls": [{
        "id": CALL_ID, "type": "function",
        "function": {"name": "chart", "arguments": json.dumps({"values": VALUES})},
    }]}, "tool_calls")


def anthropic_messages(request):
    last = request["messages"][-1]["content"]
    if last[0]["type"] == "tool_result":
        parts = last[0]["content"]
        description = DESCRIPTION if any(part["type"] == "image" for part in parts) else TEXT_ONLY
        stop, content = "end_turn", [{"type": "text", "text": description}]
    else:
        stop, content = "tool_use", [{
            "type": "tool_use", "id": CALL_ID, "name": "chart", "input": {"values": VALUES},
        }]
    return {
        "id": "offline-message", "type": "message", "role": "assistant", "model": request["model"],
        "content": content, "stop_reason": stop, "stop_sequence": None,
        "usage": {"input_tokens": 25, "output_tokens": 12},
    }


def provider(api):
    if api == "chat_completions":
        return serve("/v1/chat/completions", chat_completions)
    return serve("/v1/messages", anthropic_messages)
