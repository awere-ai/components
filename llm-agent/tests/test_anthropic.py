"""Native Messages requests and round trips through the neutral agent."""

import json

import awere_sdk as sdk
import pytest

from awere_ai_llm_agent.agent import Agent, PROVIDER_KEY, PROVIDER_TOKEN
from awere_ai_llm_agent.history import Entry
from awere_ai_llm_agent.schemas import Reasoning, Retry
from awere_ai_llm_agent.wire import anthropic_messages as wire
from test_agent import (
    FIXTURES, attached, bind_open, config, driver_for, fixture, output, p, send_result,
    tool, turn, user, waits,
)

OWN = FIXTURES / "own" / "anthropic"
TEXT = {"type": "text", "text": "Shelf seven."}
CALL = {"type": "tool_use", "id": "call-label", "name": "lookup", "input": {"label": "B7"}}
THINKING = {"type": "thinking", "thinking": "Check the label.", "signature": "fixture-signature"}
REDACTED = {"type": "redacted_thinking", "data": "Zml4dHVyZQ=="}


def an_config(**options):
    return config(api=wire.API, **({"max_output_tokens": 1024} | options))


def an_driver(*replies, **options):
    return driver_for(*replies, api=wire.API, **({"max_output_tokens": 1024} | options))


def answer(reason="end_turn", *, blocks=(TEXT,), usage=None):
    body = {"role": "assistant", "model": "example-model", "stop_reason": reason, "content": blocks}
    if usage is not None:
        body["usage"] = usage
    return sdk.Fetched(200, (), json.dumps(body).encode())


def call_message(call_id="call-label", name="lookup"):
    return p.Message(role="assistant", content=[p.PartToolCall(id=call_id, name=name, arguments={})])


def result_message(call_id="call-label", **options):
    return p.Message(role="tool", content=[p.PartToolResult(call_id=call_id, **options)])


def test_anthropic_parts_and_leading_instructions():
    driver, requests = an_driver(answer(), system="Opening", allow_links=True)
    parts = [
        p.PartText(text="Inspect the shelf."),
        p.PartJson(value={"label": 7}),
        p.PartImage(data=sdk.Object(b"png", "image/png"), detail="high"),
        p.PartFile(data=sdk.Object(b"pdf", "application/pdf"), filename="shelf.pdf"),
        p.PartFile(data=sdk.Object("café".encode(), "text/plain"), filename="tag.txt"),
        p.PartLink(url="https://assets.example/tag.png", kind="image"),
        p.PartLink(url="https://assets.example/shelf.pdf", kind="file", media_type="application/pdf"),
    ]
    with driver:
        turn(driver, p.Prompt(messages=[
            user("System", role="system", name="setup"),
            user("Developer", role="developer"),
            p.Message(role="user", content=parts),
        ]))
        body = json.loads(requests[0].body)
        assert [block["text"] for block in body["system"]] == ["Opening", "System", "Developer"]
        assert body["max_tokens"] == 1024
        assert body["messages"] == [{"role": "user", "content": [
            {"type": "text", "text": "Inspect the shelf."},
            {"type": "text", "text": '{"label":7}'},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "cG5n"}},
            {"type": "document", "title": "shelf.pdf",
             "source": {"type": "base64", "media_type": "application/pdf", "data": "cGRm"}},
            {"type": "document", "title": "tag.txt",
             "source": {"type": "text", "media_type": "text/plain", "data": "café"}},
            {"type": "image", "source": {"type": "url", "url": "https://assets.example/tag.png"}},
            {"type": "document", "source": {"type": "url", "url": "https://assets.example/shelf.pdf"}},
        ]}]
        assert driver.evidence[0]["wire_losses"] == [
            "message_name", "developer_as_system", "image_detail", "external_link", "external_link",
        ]


@pytest.mark.parametrize(("part", "options", "code"), [
    (p.PartAudio(data=sdk.Object(b"audio", "audio/wav")), {}, "unsupported_part"),
    (p.PartFile(data=sdk.Object(b"csv", "text/csv"), filename="tag.csv"), {}, "unsupported_part"),
    (p.PartFile(data=sdk.Object(b"\xff", "text/plain"), filename="tag.txt"), {}, "unsupported_part"),
    (p.PartImage(data=sdk.Object(b"tif", "image/tiff")), {}, "unsupported_part"),
    (p.PartLink(url="https://assets.example/shelf.pdf", kind="file"), {}, "link_not_allowed"),
    (p.PartLink(url="http://assets.example/tag.png", kind="image"), {"allow_links": True}, "link_not_allowed"),
    (p.PartLink(url="https://assets.example/tag.txt", kind="file", media_type="text/plain"),
     {"allow_links": True}, "unsupported_part"),
])
def test_anthropic_refuses_unsupported_parts(part, options, code):
    driver, requests = an_driver(**options)
    with driver, pytest.raises(sdk.Fail) as error:
        turn(driver, p.Prompt(messages=[p.Message(role="user", content=[part])]))
    assert error.value.code == code
    assert requests == []


@pytest.mark.parametrize("role", ["system", "developer"])
@pytest.mark.parametrize(("previous_turn", "mode"), [(True, "inline"), (False, "refuse"), (True, "refuse")])
def test_anthropic_system_position(role, previous_turn, mode):
    driver, requests = an_driver(answer(), anthropic_messages={"system_messages": mode})
    with driver:
        if previous_turn:
            turn(driver)
        messages = [] if previous_turn else [user("Question")]
        with pytest.raises(sdk.Fail) as error:
            turn(driver, p.Prompt(messages=[*messages, user("Late instruction", role=role)]), at=2)
        assert error.value.code == "system_position"
        assert len(requests) == int(previous_turn)


def test_anthropic_merges_adjacent_roles_and_tool_results():
    driver, requests = an_driver(answer())
    photo = p.PartImage(data=sdk.Object(b"pic", "image/png"))
    with driver:
        turn(driver, p.Prompt(messages=[
            user("First question."), user("More context."), user("First reply.", role="assistant"),
            p.Message(role="assistant", content=[
                p.PartToolCall(id="a", name="lookup", arguments={"n": 1}),
                p.PartToolCall(id="b", name="lookup", arguments={"n": 2}),
            ]),
            result_message("a", content=[p.PartText(text="No label."), photo], is_error=True),
            result_message("b", content=[], structured={"label": 2}),
            user("Show the result."), user("Use one line."),
        ]))
        messages = json.loads(requests[0].body)["messages"]
        assert [message["role"] for message in messages] == ["user", "assistant", "user"]
        assert [block["text"] for block in messages[0]["content"]] == ["First question.", "More context."]
        assert [block["type"] for block in messages[1]["content"]] == ["text", "tool_use", "tool_use"]
        assert messages[2]["content"] == [
            {"type": "tool_result", "tool_use_id": "a", "is_error": True, "content": [
                {"type": "text", "text": "No label."},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "cGlj"}},
            ]},
            {"type": "tool_result", "tool_use_id": "b", "is_error": False,
             "content": [{"type": "text", "text": '{"label":2}'}]},
            {"type": "text", "text": "Show the result."},
            {"type": "text", "text": "Use one line."},
        ]


@pytest.mark.parametrize("api", ["chat_completions", wire.API])
@pytest.mark.parametrize("role", ["user", "assistant", "system", "developer"])
def test_prompt_tool_result_must_immediately_follow_its_assistant(api, role):
    driver, requests = driver_for(api=api, max_output_tokens=1024,
                                  anthropic_messages={"system_messages": "refuse"} if api == wire.API else None)
    if role == "assistant":
        intervening = [call_message("other-call"), result_message("other-call", content=[])]
    else:
        intervening = [user("Intervening message", role=role)]
    with driver, pytest.raises(sdk.Fail) as error:
        turn(driver, p.Prompt(messages=[
            user("Example"), call_message(), *intervening,
            result_message(content=[]),
        ]))
    expected = "system_position" if api == wire.API and role in ("system", "developer") else "tool_result_order"
    assert error.value.code == expected
    assert requests == []


@pytest.mark.parametrize(("choice", "parallel", "expected"), [
    (p.ToolChoiceAuto(), None, {"type": "auto"}),
    (p.ToolChoiceRequired(), False, {"type": "any", "disable_parallel_tool_use": True}),
    (p.ToolChoiceTool(name="lookup"), False, {"type": "tool", "name": "lookup", "disable_parallel_tool_use": True}),
    (p.ToolChoiceNone(), False, {"type": "none"}),
    (None, False, {"type": "auto", "disable_parallel_tool_use": True}),
    (None, True, None),
])
def test_anthropic_tool_choice(choice, parallel, expected):
    definition = p.ToolDefinition(name="lookup", description="Find a shelf.", input_schema={"type": "object"})
    body, _ = wire.request([], p.Prompt(tools=[definition], tool_choice=choice, parallel_tool_calls=parallel),
                           an_config())
    assert body.get("tool_choice") == expected
    assert body["tools"] == [{"name": "lookup", "description": "Find a shelf.", "input_schema": {"type": "object"}}]


def test_anthropic_reasoning_and_output_format_share_output_config():
    schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    format = p.ResponseFormat(kind="json_schema", name="shelf", schema=schema)
    driver, requests = an_driver(answer(blocks=[{"type": "text", "text": '{"n":7}'}]),
                                 reasoning=Reasoning(effort="max"), stop="END")
    with driver:
        turn(driver, p.Prompt(messages=[user("Read the tag.")], max_output_tokens=2048, response_format=format))
        body = json.loads(requests[0].body)
        assert body["output_config"] == {"effort": "max", "format": {"type": "json_schema", "schema": schema}}
        assert body["thinking"] == {"type": "adaptive"}
        assert body["stop_sequences"] == ["END"]
        assert body["max_tokens"] == 2048
        assert output(driver).parsed == {"n": 7}

    body, _ = wire.request([], p.Prompt(), an_config(
        reasoning=Reasoning(budget_tokens=1024), max_output_tokens=2048,
        response_format=format, stop=["END", "DONE"],
    ))
    assert body["thinking"] == {"type": "enabled", "budget_tokens": 1024}
    assert body["max_tokens"] == 2048
    assert body["output_config"] == {"format": {"type": "json_schema", "schema": schema}}
    assert body["stop_sequences"] == ["END", "DONE"]


@pytest.mark.parametrize(("changes", "pointer"), [
    ({"reasoning": Reasoning(effort="max", budget_tokens=1024)}, "/reasoning/budget_tokens"),
    ({"tools": [attached("invalid.name")]}, "/tools/0/tool/name"),
    *[({"extra_body": {key: None}}, "/extra_body") for key in sorted(wire.reserved)],
])
def test_anthropic_config_refusals(changes, pointer):
    with pytest.raises(sdk.Invalid) as error:
        Agent().check_config(an_config(**changes))
    assert error.value.pointer == pointer


def test_effort_is_open_for_both_apis():
    assert an_config(reasoning=Reasoning(effort="future")).reasoning.effort == "future"
    with pytest.raises(sdk.SchemaError):
        Reasoning(effort="very-high")
    from awere_ai_llm_agent.wire import chat_completions
    body, _ = chat_completions.request([], p.Prompt(), config(reasoning=Reasoning(effort="xhigh")))
    assert body["reasoning_effort"] == "xhigh"


@pytest.mark.parametrize(("prompt", "code"), [
    (p.Prompt(messages=[call_message("bad.id"), result_message("bad.id", content=[])]), "invalid_call_id"),
    (p.Prompt(messages=[result_message("bad:id", content=[])]), "invalid_call_id"),
    (p.Prompt(tools=[tool("invalid.name")]), "invalid_tool_name"),
    (p.Prompt(tool_choice=p.ToolChoiceTool(name="invalid.name")), "invalid_tool_name"),
    (p.Prompt(response_format=p.ResponseFormat(kind="json_object")), "invalid_response_format"),
])
def test_anthropic_refuses_invalid_prompt_before_fetch(prompt, code):
    driver, requests = an_driver()
    with driver, pytest.raises(sdk.Fail) as error:
        turn(driver, prompt)
    assert error.value.code == code
    assert requests == []


def test_anthropic_accepts_long_tool_name_and_receive_uses_neutral_name():
    name = "a" * 128
    request, _ = wire.request([], p.Prompt(tools=[tool(name)]), an_config())
    assert request["tools"][0]["name"] == name
    reply = wire.parse(answer("tool_use", blocks=[{**CALL, "name": "neutral.name"}]).body)
    assert reply.message.content[0].name == "neutral.name"


@pytest.mark.parametrize(("ttl", "control"), [
    ("5m", {"type": "ephemeral"}), ("1h", {"type": "ephemeral", "ttl": "1h"}),
])
def test_anthropic_cache_control_placement(ttl, control):
    history = [
        Entry(user("First", role="system")), Entry(user("Last", role="developer")),
        Entry(user("Question")),
        Entry(p.Message(role="assistant", content=[]), [THINKING, REDACTED], wire.API, "example-model"),
    ]
    conf = an_config(anthropic_messages={"cache": {"system": True, "tools": True, "auto": True, "ttl": ttl}})
    body, _ = wire.request(history, p.Prompt(tools=[tool("one"), tool("two")]), conf)
    assert body["cache_control"] == control
    for blocks in (body["system"], body["tools"]):
        assert "cache_control" not in blocks[0]
        assert blocks[-1]["cache_control"] == control
    assert body["messages"][-1]["content"] == [THINKING, REDACTED]
    assert all("cache_control" not in block for block in body["messages"][-1]["content"])
    empty, _ = wire.request([], p.Prompt(), conf)
    assert "system" not in empty and "tools" not in empty
    assert empty["cache_control"] == control


@pytest.mark.parametrize(("need", "header", "variable", "value"), [
    ("provider_key", "x-api-key", PROVIDER_KEY, "fixture"),
    ("provider", "authorization", PROVIDER_TOKEN, "Bearer fixture"),
])
def test_anthropic_preset_covers_both_credentials(monkeypatch, need, header, variable, value):
    preset = json.loads((FIXTURES.parents[1] / "presets" / "anthropic.json").read_text())
    host, = preset["route"]
    monkeypatch.setenv(variable, "fixture")
    monkeypatch.setenv("AWERE_NETWORK_BINDINGS", json.dumps({need: host}))
    options = {**preset["config"], "anthropic_messages": {
        **preset["config"]["anthropic_messages"], "beta": ["first-beta", "second-beta"],
    }}
    driver, requests = driver_for(answer(), max_context_tokens=8192, **options)
    with driver:
        turn(driver)
    assert requests[0].route == host
    assert requests[0].path in preset["route"][host]["paths"]
    headers = dict(requests[0].headers)
    headers.pop("host", None)
    assert headers == {
        "content-type": "application/json", "anthropic-version": preset["config"]["anthropic_messages"]["version"],
        "anthropic-beta": "first-beta,second-beta", header: value,
    }
    assert set(headers) <= set(preset["route"][host]["request_headers"])
    assert wire.headers(an_config(anthropic_messages={"beta": []})) == {
        "content-type": "application/json", "anthropic-version": "2026-10-21",
    }


@pytest.mark.parametrize(("reason", "finish"), [
    ("end_turn", "stop"), ("stop_sequence", "stop"), ("max_tokens", "length"),
    ("model_context_window_exceeded", "length"), ("tool_use", "tool_calls"),
    ("refusal", "refusal"), ("schema_enforcement_failed", "invalid_output"), ("pause_turn", "stop"),
])
def test_anthropic_stop_reasons(reason, finish):
    reply = wire.parse(answer(reason, blocks=[CALL] if reason == "tool_use" else [TEXT]).body)
    assert reply.finish == finish
    assert reply.continue_turn is (reason == "pause_turn")
    if reason == "tool_use":
        assert reply.message.content == [p.PartToolCall(id="call-label", name="lookup", arguments={"label": "B7"})]


def test_anthropic_usage_and_iterations():
    reply = wire.parse(answer(usage={
        "input_tokens": 11, "output_tokens": 7, "cache_creation_input_tokens": 3, "cache_read_input_tokens": 5,
    }).body)
    assert (reply.usage.input_tokens, reply.usage.output_tokens, reply.usage.cached_input_tokens,
            reply.usage.cache_write_tokens) == (19, 7, 5, 3)
    reply = wire.parse((OWN / "iterations.json").read_bytes())
    assert (reply.usage.input_tokens, reply.usage.output_tokens, reply.usage.cached_input_tokens,
            reply.usage.cache_write_tokens) == (22, 9, 9, 3)
    assert not reply.invalid_usage
    malformed = wire.parse(answer(usage={"iterations": [{"input_tokens": True}]}).body)
    assert malformed.usage is None and malformed.invalid_usage


def test_anthropic_stream_assembly():
    reply = wire.parse_stream((OWN / "attached.sse").read_bytes())
    assert reply.raw == [THINKING, REDACTED, CALL]
    assert reply.message.content[:2] == [
        p.PartReasoning(text=THINKING["thinking"], opaque={"signature": THINKING["signature"]}, origin=wire.API),
        p.PartReasoning(opaque={"data": REDACTED["data"]}, origin=wire.API),
    ]
    assert reply.message.content[2].arguments == {"label": "B7"}
    assert reply.finish == "tool_calls"
    assert (reply.usage.input_tokens, reply.usage.output_tokens, reply.usage.cached_input_tokens) == (16, 13, 5)
    final = wire.parse_stream((OWN / "final.sse").read_bytes())
    assert final.raw == [TEXT]
    assert final.finish == "stop"


@pytest.mark.parametrize(("replies", "stream", "status", "fault"), [
    ([fixture("own/anthropic/error.json"), answer()], False, 200, "provider_error"),
    ([sdk.Fetched(529, (), b""), answer()], False, 529, "http_error"),
    ([fixture("own/anthropic/error.sse"), fixture("own/anthropic/final.sse")], True, 200, "stream_error"),
    ([sdk.Fetched(200, (), (OWN / "final.sse").read_bytes().split(b"event: message_stop")[0]),
      fixture("own/anthropic/final.sse")], True, 200, "missing_stream_end"),
    ([answer(None), answer()], False, 200, "invalid_reply"),
    ([answer("tool_use", blocks=[{**CALL, "input": []}]), answer()], False, 200, "invalid_reply"),
    ([answer("tool_use", blocks=[{**CALL, "name": "no space"}]), answer()], False, 200, "invalid_reply"),
])
def test_anthropic_retries_identically(replies, stream, status, fault, waits):
    driver, requests = an_driver(*replies, stream=stream, retry=Retry(waits=["1"]))
    with driver:
        turn(driver)
        attempt = driver.evidence[0]["attempts"][0]
        assert (attempt["status"], attempt["fault"]) == (status, fault)
        assert requests[0].body == requests[1].body
        assert waits == [1]
        assert output(driver).finish == "stop"


@pytest.mark.parametrize("status", [502, 504])
@pytest.mark.parametrize("resolved", [False, True, None])
def test_anthropic_mediator_fault_evidence(status, resolved, waits):
    driver, requests = an_driver(sdk.NetworkError("fixture_condition", status, resolved=resolved),
                                 answer(), retry=Retry(waits=["1"], uncertain=resolved is not True))
    with driver:
        turn(driver)
        attempt = driver.evidence[0]["attempts"][0]
        assert attempt == {"status": status, "fault": "fixture_condition", "resolved": resolved,
                           "outcome": "failed" if resolved else "uncertain"}
        assert requests[0].body == requests[1].body
        assert waits == [1]
        assert output(driver).finish == "stop"


@pytest.mark.parametrize(("limit", "finish", "count"), [(0, "tool_rounds", 1), (1, "stop", 2)])
def test_anthropic_pause_turn_replays_unknown_blocks(limit, finish, count):
    blocks = [{"type": "future_block", "fixture_data": {"phase": 1}}]
    driver, requests = an_driver(answer("pause_turn", blocks=blocks), answer(), max_tool_rounds=limit)
    with driver:
        turn(driver, p.Prompt(messages=[user("Question.")], tools=[tool("lookup")],
                              tool_choice=p.ToolChoiceRequired()))
        assert output(driver).finish == finish
        assert len(requests) == count
        assert driver.evidence[0]["wire_losses"] == ["unknown_content_block:future_block"]
        if count == 2:
            body = json.loads(requests[1].body)
            assert body["messages"][-1] == {"role": "assistant", "content": blocks}
            assert body["tool_choice"] == {"type": "auto"}
            assert driver.evidence[1]["round"] == 1


def test_anthropic_attached_round_replays_thinking_bytes():
    driver, requests = an_driver(fixture("own/anthropic/attached.sse"), fixture("own/anthropic/final.sse"),
                                 stream=True, tools=[attached()],
                                 anthropic_messages={"cache": {"system": True, "tools": True}})
    with driver:
        turn(driver)
        call = driver.outputs(Agent.tool_call)[0].value
        assert (call.call_id, call.name, call.arguments) == ("call-label", "lookup", {"label": "B7"})
        send_result(driver, id=call.call_id)
        completion = output(driver)
        assert completion.finish == "stop"
        assert completion.message.content[0].text == "Shelf seven."
        assert [step.role for step in completion.steps] == ["assistant", "tool"]
        assert (completion.usage.input_tokens, completion.usage.output_tokens) == (37, 17)
        encoded = json.dumps([THINKING, REDACTED, CALL], separators=(",", ":")).encode()
        assert b'"content":' + encoded in requests[1].body
        assert json.loads(requests[1].body)["messages"][-1]["content"] == [
            {"type": "tool_result", "tool_use_id": "call-label", "is_error": False,
             "content": [{"type": "text", "text": "Local result."}]},
        ]


def test_anthropic_uses_neutral_form_for_foreign_history():
    entry = Entry(p.Message(role="assistant", content=[
        p.PartReasoning(opaque={"signature": "different-wire"}, origin="chat_completions"),
        p.PartRefusal(text="Declined."),
    ]), {"role": "assistant", "content": "foreign"}, "chat_completions")
    body, losses = wire.request([entry], p.Prompt(), an_config())
    assert body["messages"] == [{"role": "assistant", "content": [{"type": "text", "text": "Declined."}]}]
    assert losses == ["opaque_reasoning", "refusal_as_text"]


def test_derive_can_switch_to_anthropic_with_empty_history():
    driver, requests = driver_for(answer())
    with driver, driver.restored(driver.capture(), config=an_config()) as derived:
        turn(derived)
        assert requests[0].path == "/v1/messages"
        assert output(derived).finish == "stop"


def test_anthropic_skip_rolls_back_but_preserves_prior_tool_pair(waits):
    driver, requests = an_driver(answer("tool_use", blocks=[CALL]), answer(None),
                                 answer(None), answer(),
                                 retry=Retry(waits=["1"]), on_failure="skip")
    with driver:
        turn(driver, p.Prompt(messages=[user("Original.")], tools=[tool("lookup")]))
        turn(driver, p.Prompt(messages=[
            result_message(content=[p.PartText(text="Discard result detail.")], structured={"private": True}),
            user("Discard the follow-up."),
        ], tools=[]), at=2)
        assert output(driver).finish == "failed"
        assert output(driver).meta == {"error": "provider_unavailable"}
        assert len(requests) == 3 and waits == [1]
        turn(driver, p.Prompt(messages=[user("New question.")]), at=3)
        body = json.loads(requests[-1].body)
        assert [item["name"] for item in body["tools"]] == ["lookup"]
        assert body["messages"][1]["content"] == [CALL]
        assert body["messages"][2]["content"] == [
            {"type": "tool_result", "tool_use_id": "call-label", "is_error": False,
             "content": [{"type": "text", "text": "[omitted after a provider failure]"}]},
            {"type": "text", "text": "New question."},
        ]
        assert b"Discard" not in requests[-1].body
