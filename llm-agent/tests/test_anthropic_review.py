"""Regression cases for Anthropic request validation and replay."""

import json

import awere_sdk as sdk
import pytest

from awere_ai_llm_agent.agent import Agent
from awere_ai_llm_agent.schemas import AttachedTool, Reasoning
from test_agent import answer as chat_answer
from test_agent import attached, bind_open, config, driver_for, output, p, turn, user
from test_anthropic import CALL, TEXT, THINKING, an_config, an_driver, answer, call_message, result_message, wire


def stream_block(block, *deltas, reason):
    events = [
        ("message_start", {"message": {"role": "assistant", "content": []}}),
        ("content_block_start", {"index": 0, "content_block": block}),
        *(("content_block_delta", {"index": 0, "delta": delta}) for delta in deltas),
        ("content_block_stop", {"index": 0}),
        ("message_delta", {"delta": {"stop_reason": reason}}),
        ("message_stop", {}),
    ]
    return b"".join(f"event: {event}\ndata: {json.dumps(payload)}\n\n".encode() for event, payload in events)


def input_delta(fragment):
    return {"type": "input_json_delta", "partial_json": fragment}


@pytest.mark.parametrize("deltas", [(), (input_delta(""),)], ids=["absent", "empty"])
def test_stream_empty_tool_input(deltas):
    block = {key: value for key, value in CALL.items() if key != "input"}
    reply = wire.parse_stream(stream_block(block, *deltas, reason="tool_use"))
    assert reply.message.content[0].arguments == {}
    assert reply.raw == [{**block, "input": {}}]


@pytest.mark.parametrize("deltas", [(), (input_delta(" \t"),)], ids=["absent", "blank"])
def test_stream_replays_input_from_block_start(deltas):
    block = {"type": "mcp_tool_use", "id": "remote-1", "name": "read_index", "input": {"page": 3}}
    driver, requests = an_driver(
        sdk.Fetched(200, (), stream_block(block, *deltas, reason="pause_turn")),
        sdk.Fetched(200, (), stream_block(TEXT, reason="end_turn")),
        stream=True,
    )
    with driver:
        turn(driver)
        assert output(driver).finish == "stop"
        assert json.loads(requests[1].body)["messages"][-1] == {
            "role": "assistant", "content": [block],
        }


@pytest.mark.parametrize("block", [TEXT, THINKING], ids=["text", "thinking"])
def test_stream_rejects_input_delta_on_non_input_block(block):
    body = stream_block(block, input_delta('{"page": 3}'), reason="max_tokens")
    with pytest.raises(ValueError, match="delta does not match the content block"):
        wire.parse_stream(body)


@pytest.mark.parametrize("attached_tool", [False, True])
def test_schema_failure_discards_calls_from_completion_and_history(attached_tool):
    driver, requests = an_driver(
        answer("schema_enforcement_failed", blocks=[THINKING, CALL, TEXT]), answer(),
        tools=[attached()] if attached_tool else [],
    )
    with driver:
        turn(driver, p.Prompt(
            messages=[user("Read the tag.")],
            tools=None if attached_tool else [p.ToolDefinition(name=CALL["name"], input_schema={"type": "object"})],
            response_format=p.ResponseFormat(kind="json_schema", schema={"type": "object"}),
        ))
        assert driver.outputs(Agent.tool_call) == []
        completion = output(driver)
        assert completion.finish == "invalid_output"
        assert [part.text for part in completion.message.content] == [THINKING["thinking"], TEXT["text"]]
        assert completion.parsed is sdk.ABSENT
        entry = driver.state.history.entries[-1]
        assert entry.raw == [THINKING, TEXT]
        assert [part.text for part in entry.message.content] == [THINKING["thinking"], TEXT["text"]]
        assert "tool_calls_discarded" in driver.evidence[0]["wire_losses"]
        turn(driver, p.Prompt(messages=[user("Continue.")]), at=2)
        assert json.loads(requests[1].body)["messages"][1]["content"] == [THINKING, TEXT]


@pytest.mark.parametrize(("budget", "output_limit"), [(1023, 2048), (1024, 1024), (2048, 1024)])
def test_thinking_budget_config_rejects_invalid_range(budget, output_limit):
    with pytest.raises(sdk.Invalid) as error:
        Agent().check_config(an_config(reasoning=Reasoning(budget_tokens=budget), max_output_tokens=output_limit))
    assert error.value.pointer == "/reasoning/budget_tokens"


@pytest.mark.parametrize("override", [1024, 1000])
def test_thinking_budget_checks_effective_prompt_cap(override):
    driver, requests = an_driver(answer(), reasoning=Reasoning(budget_tokens=1024), max_output_tokens=2048)
    with driver, pytest.raises(sdk.Fail) as error:
        turn(driver, p.Prompt(messages=[user("Read the tag.")], max_output_tokens=override))
    assert error.value.code == "invalid_reasoning_budget"
    assert requests == []


def test_call_checks_queued_prompt_cap_after_thinking_budget_derive():
    driver, requests = an_driver(answer(), max_output_tokens=2048)
    with driver:
        driver.inject(Agent.prompt, p.Prompt(messages=[user("Read the tag.")], max_output_tokens=1024), at=1)
        driver.step()
        assert len(driver.state.queue) == 1
        assert requests == []
        derived_config = an_config(reasoning=Reasoning(budget_tokens=1024), max_output_tokens=2048)
        with driver.restored(driver.capture(), config=derived_config) as derived:
            with pytest.raises(sdk.Fail) as error:
                derived.run_until(1)
            assert error.value.code == "invalid_reasoning_budget"
        assert requests == []


def test_raw_replay_keeps_received_tool_name():
    call = {**CALL, "name": "local.lookup"}
    driver, requests = an_driver(answer("tool_use", blocks=[call]), answer())
    with driver:
        turn(driver)
        assert output(driver).message.content[0].name == call["name"]
        turn(driver, p.Prompt(messages=[result_message(content=[])]), at=2)
        assert json.loads(requests[1].body)["messages"][1]["content"] == [call]


def test_anthropic_neutral_history_accepts_call_name_outside_definition_pattern():
    driver, requests = an_driver(answer())
    with driver:
        turn(driver, p.Prompt(messages=[user("Example."), call_message(name="local.lookup"),
                                       result_message(content=[])]))
        assert json.loads(requests[0].body)["messages"][1]["content"][0]["name"] == "local.lookup"


def both_apis(api):
    return {"api": api, "max_output_tokens": 1024}


@pytest.mark.parametrize("api", ["chat_completions", wire.API])
def test_both_apis_default_tool_schema_to_object(api):
    reply = answer() if api == wire.API else chat_answer()
    schema = {"properties": {"tag": {"type": "string"}}}
    definitions = [p.ToolDefinition(name=name, input_schema=schema) for name in ("local", "remote")]
    driver, requests = driver_for(
        reply, tools=[AttachedTool(tool=definitions[0], instance="local-tool")], **both_apis(api),
    )
    with driver:
        turn(driver, p.Prompt(messages=[user("Read the tag.")], tools=definitions[1:]))
    tools = json.loads(requests[0].body)["tools"]
    sent = ([tool["input_schema"] for tool in tools] if api == wire.API
            else [tool["function"]["parameters"] for tool in tools])
    assert sent == [{**schema, "type": "object"}] * 2
    assert "type" not in definitions[0].input_schema and "type" not in definitions[1].input_schema


@pytest.mark.parametrize("api", ["chat_completions", wire.API])
@pytest.mark.parametrize("source", ["attached", "environment"])
@pytest.mark.parametrize("schema_type", [["null", "object"], ["object"]])
def test_tool_schema_type_list_on_the_wire(api, source, schema_type):
    reply = answer() if api == wire.API else chat_answer()
    properties = {"tag": {"type": ["string", "null"]}}
    definition = p.ToolDefinition(name="lookup", input_schema={"type": schema_type, "properties": properties})
    attached_tools = [AttachedTool(tool=definition, instance="local-tool")] if source == "attached" else []
    environment_tools = [definition] if source == "environment" else None
    driver, requests = driver_for(reply, tools=attached_tools, **both_apis(api))
    with driver:
        turn(driver, p.Prompt(messages=[user("Read the tag.")], tools=environment_tools))
        sent, = json.loads(requests[0].body)["tools"]
        if api == wire.API:
            assert sent["input_schema"] == {"type": "object", "properties": properties}
            assert driver.evidence[0]["wire_losses"] == ["tool_schema_narrowed"]
        else:
            assert sent["function"]["parameters"] == {"type": schema_type, "properties": properties}
            assert driver.evidence[0]["wire_losses"] == []
        assert definition.input_schema == {"type": schema_type, "properties": properties}


@pytest.mark.parametrize("api", ["chat_completions", wire.API])
@pytest.mark.parametrize("schema_type", ["array", None, ["array", "null"]])
def test_both_apis_reject_non_object_tool_schemas_in_config(api, schema_type):
    tool = p.ToolDefinition(name="lookup", input_schema={"type": schema_type})
    with pytest.raises(sdk.Invalid, match="invalid_tool_schema") as config_error:
        Agent().check_config(config(tools=[AttachedTool(tool=tool, instance="local-tool")], **both_apis(api)))
    assert config_error.value.pointer == "/tools/0/tool/input_schema/type"


@pytest.mark.parametrize("api", ["chat_completions", wire.API])
@pytest.mark.parametrize("schema_type", ["array", None, ["array", "null"]])
def test_both_apis_reject_non_object_tool_schemas_at_prompt(api, schema_type):
    tool = p.ToolDefinition(name="lookup", input_schema={"type": schema_type})
    driver, requests = driver_for(**both_apis(api))
    with driver, pytest.raises(sdk.Fail) as prompt_error:
        turn(driver, p.Prompt(messages=[user("Read the tag.")], tools=[tool]))
    assert prompt_error.value.code == "invalid_tool_schema"
    assert requests == []


@pytest.mark.parametrize("api", ["chat_completions", wire.API])
@pytest.mark.parametrize("role", ["user", "system", "developer"])
@pytest.mark.parametrize("content", [[], [p.PartText(text="")], [p.PartText(text=" \n ")]])
def test_both_apis_reject_empty_prompt_messages(api, role, content):
    driver, requests = driver_for(token_budget=0, **both_apis(api))
    with driver, pytest.raises(sdk.Fail) as error:
        turn(driver, p.Prompt(messages=[p.Message(role=role, content=content), user("Read the tag.")]))
    assert error.value.code == "empty_message"
    assert requests == []


@pytest.mark.parametrize("api", ["chat_completions", wire.API])
def test_both_apis_reject_tool_message_without_parts(api):
    reply = answer() if api == wire.API else chat_answer()
    driver, requests = driver_for(reply, reply, **both_apis(api))
    with driver:
        turn(driver)
        with pytest.raises(sdk.Fail) as error:
            turn(driver, p.Prompt(messages=[p.Message(role="tool", content=[])]), at=2)
        assert error.value.code == "empty_message"
        assert len(requests) == 1


def test_empty_anthropic_assistant_history_is_omitted():
    driver, requests = an_driver(answer("max_tokens", blocks=[]), answer())
    with driver:
        turn(driver)
        assert output(driver).finish == "length"
        turn(driver, p.Prompt(messages=[p.Message(role="assistant", content=[]), user("Next.")]), at=2)
        assert json.loads(requests[1].body)["messages"] == [{"role": "user", "content": [
            {"type": "text", "text": "Test."}, {"type": "text", "text": "Next."},
        ]}]
        assert driver.evidence[-1]["wire_losses"].count("empty_assistant_omitted") == 2


@pytest.mark.parametrize("kind", ["server_tool_use", "future_tool_use"])
def test_stream_assembles_non_client_tool_input(kind):
    block = {"type": kind, "id": "server-1", "name": "read_index", "input": {"page": 1}}
    response = stream_block(block, input_delta(""), input_delta('{"page":'), input_delta("3}"), reason="pause_turn")
    driver, requests = an_driver(
        sdk.Fetched(200, (), response),
        sdk.Fetched(200, (), stream_block(TEXT, reason="end_turn")),
        stream=True,
    )
    with driver:
        turn(driver)
        assert output(driver).finish == "stop"
        assert driver.outputs(Agent.tool_call) == []
        assert json.loads(requests[1].body)["messages"][-1] == {
            "role": "assistant", "content": [{**block, "input": {"page": 3}}],
        }


@pytest.mark.parametrize("reason", ["tool_rounds", "budget"])
def test_cut_short_pause_removes_all_paused_entries(reason):
    blocks = [{"type": "server_tool_use", "id": "server-1", "name": "read_index", "input": {}}, TEXT]
    reply = answer("pause_turn", blocks=blocks, usage={"input_tokens": 4, "output_tokens": 1})
    options = {"max_tool_rounds": 1} if reason == "tool_rounds" else {"token_budget": 10}
    driver, requests = an_driver(reply, reply, answer(), **options)
    with driver:
        turn(driver)
        assert output(driver).finish == reason
        assert output(driver).message.content[0].text == TEXT["text"]
        assert output(driver).usage.output_tokens == 2
        assert [entry.message.role for entry in driver.state.history.entries] == ["user"]
        evidence = driver.evidence[-1]
        assert (evidence["event"], evidence["count"], evidence["finish"]) == ("paused_assistant_removed", 2, reason)
        changes = {**options, "token_budget": 20} if reason == "budget" else options
        with driver.restored(driver.capture(), config=an_config(**changes)) as resumed:
            turn(resumed, p.Prompt(messages=[user("Next.")]), at=2)
            assert output(resumed).finish == "stop"
        assert json.loads(requests[2].body)["messages"] == [{"role": "user", "content": [
            {"type": "text", "text": "Test."}, {"type": "text", "text": "Next."},
        ]}]


def test_pause_keeps_completion_content_when_derive_exhausts_budget():
    reply = answer("pause_turn", blocks=[TEXT], usage={"input_tokens": 4, "output_tokens": 1})
    driver, requests = an_driver(reply, answer(), token_budget=10)
    with driver:
        driver.inject(Agent.prompt, p.Prompt(messages=[user("Read the tag.")]), at=1)
        driver.step()
        driver.step()
        assert driver.state.active.pause_start is not None
        assert driver.outputs(Agent.completion) == []
        with driver.restored(driver.capture(), config=an_config(token_budget=5)) as derived:
            derived.run_until(1)
            completion = output(derived)
            assert completion.finish == "budget"
            assert [part.text for part in completion.message.content] == [TEXT["text"]]
            assert completion.usage.output_tokens == 1
            assert [entry.message.role for entry in derived.state.history.entries] == ["user"]
            evidence = derived.evidence[-1]
            assert (evidence["event"], evidence["count"], evidence["finish"]) == ("paused_assistant_removed", 1, "budget")
        assert len(requests) == 1


@pytest.mark.parametrize("choice", [p.ToolChoiceRequired(), p.ToolChoiceTool(name="lookup")])
def test_anthropic_prompt_rejects_forced_choice_with_manual_thinking(choice):
    driver, requests = an_driver(answer(), reasoning=Reasoning(budget_tokens=1024), max_output_tokens=2048)
    with driver, pytest.raises(sdk.Fail) as error:
        turn(driver, p.Prompt(messages=[user("Read the tag.")], tool_choice=choice))
    assert error.value.code == "tool_choice_with_thinking"
    assert requests == []


@pytest.mark.parametrize("choice", [{"type": "any"}, {"type": "tool", "name": "lookup"}])
def test_anthropic_config_rejects_forced_choice_with_manual_thinking(choice):
    with pytest.raises(sdk.Invalid, match="tool_choice_with_thinking") as error:
        Agent().check_config(an_config(reasoning=Reasoning(budget_tokens=1024), max_output_tokens=2048,
                                       extra_body={"tool_choice": choice}))
    assert error.value.pointer == "/extra_body/tool_choice"


def test_anthropic_adaptive_tool_choice_in_extra_body_is_reserved():
    with pytest.raises(sdk.Invalid, match="reserved request fields") as error:
        Agent().check_config(an_config(reasoning=Reasoning(effort="medium"), extra_body={"tool_choice": {"type": "any"}}))
    assert error.value.pointer == "/extra_body"


@pytest.mark.parametrize("existing_history", [False, True])
def test_anthropic_prompt_rejects_assistant_last(existing_history):
    driver, requests = an_driver(answer(), answer())
    with driver:
        if existing_history:
            turn(driver)
        messages = [] if existing_history else [user("Read the tag."), user("Tag", role="assistant")]
        with pytest.raises(sdk.Fail) as error:
            turn(driver, p.Prompt(messages=messages), at=2)
        assert error.value.code == "assistant_last"
        assert len(requests) == int(existing_history)


def test_null_usage_iterations_use_top_level_usage():
    reply = wire.parse(answer(usage={"input_tokens": 3, "output_tokens": 2, "iterations": None}).body)
    assert not reply.invalid_usage
    assert (reply.usage.input_tokens, reply.usage.output_tokens) == (3, 2)


def test_stream_citations_delta_after_null_starts_a_list():
    citation = {"type": "custom_location", "cited_text": "Shelf notes"}
    reply = wire.parse_stream(stream_block(
        {**TEXT, "citations": None}, {"type": "citations_delta", "citation": citation}, reason="end_turn",
    ))
    assert reply.raw == [{**TEXT, "citations": [citation]}]


@pytest.mark.parametrize("part", [
    p.PartImage(data=sdk.Object(b"png", "image/png")),
    p.PartFile(data=sdk.Object(b"pdf", "application/pdf"), filename="shelf.pdf"),
    p.PartAudio(data=sdk.Object(b"wav", "audio/wav")),
])
def test_anthropic_prompt_rejects_assistant_media(part):
    driver, requests = an_driver(answer())
    with driver, pytest.raises(sdk.Fail, match="media in assistant messages") as error:
        turn(driver, p.Prompt(messages=[user("Read it."), p.Message(role="assistant", content=[part]), user("Next.")]))
    assert error.value.code == "unsupported_part"
    assert requests == []


@pytest.mark.parametrize("part", [
    p.PartFile(data=sdk.Object(b"csv", "text/csv"), filename="shelf.csv"),
    p.PartFile(data=sdk.Object(b"pdf", "application/pdf"), filename="shelf.csv", media_type="text/csv"),
    p.PartLink(url="https://assets.example/shelf.txt", kind="file", media_type="text/plain"),
])
def test_anthropic_prompt_rejects_file_type_before_trimming_or_request(part):
    driver, requests = an_driver(token_budget=0, allow_links=True)
    with driver, pytest.raises(sdk.Fail) as error:
        turn(driver, p.Prompt(messages=[p.Message(role="user", content=[part])]))
    assert error.value.code == "unsupported_part"
    assert requests == []
