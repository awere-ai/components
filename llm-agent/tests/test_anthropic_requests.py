"""Anthropic request validation, placement of instructions and response handling."""

import json
from dataclasses import replace

import awere_sdk as sdk
import pytest

from awere_ai_llm_agent.agent import Agent
from awere_ai_llm_agent.schemas import AnthropicMessages, Retry
from awere_ai_llm_agent.wire.anthropic_messages import API
from dialect_support import (
    ANTHROPIC,
    APIS,
    answer_for,
    body,
    both_apis,
    options,
    request,
    response_stream,
    row,
    text,
    tool_wire,
)
from test_agent import (
    answer as chat_answer,
    attached,
    bind_open,
    config,
    driver_for,
    fixture,
    output,
    p,
    stream_reply,
    tool,
    turn,
    user,
    waits,
)
from test_anthropic import (
    CALL,
    TEXT,
    THINKING,
    an_config,
    an_driver,
    answer,
    call_message,
    result_message,
    wire,
)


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


def test_inline_system_placement_is_append_only():
    driver, requests = an_driver(answer(blocks=[THINKING, TEXT]), answer())
    with driver:
        turn(driver, p.Prompt(messages=[user("Opening", "system"), user("First")]))
        turn(driver, p.Prompt(messages=[
            user("Red", "developer"), user("Second"), user("Blue", "system"), user("Third"),
        ]), at=2)
        assert request(requests) == body(
            row("user", text("First")), row("assistant", THINKING, TEXT),
            row("user", text("Second"), text("Third")), row("system", text("Red"), text("Blue")),
            system=[text("Opening")],
        )
        assert driver.evidence[-1]["system_moved"] == 2
        assert "developer_as_system" in driver.evidence[-1]["wire_losses"]
        assert "thinking_omitted" not in driver.evidence[-1]


def test_inline_system_moves_after_tool_results():
    driver, requests = an_driver(answer("tool_use", blocks=[THINKING, CALL]), answer())
    with driver:
        turn(driver, p.Prompt(messages=[user("Find it")]))
        turn(driver, p.Prompt(messages=[user("Update", "system"), result_message(content=[])]), at=2)
        assert request(requests) == body(
            row("user", text("Find it")), row("assistant", THINKING, CALL),
            row("user", {"type": "tool_result", "tool_use_id": CALL["id"], "is_error": False}),
            row("system", text("Update")),
        )


@pytest.mark.parametrize("version", [None, "2026-10-21", "2027-01-01"])
@pytest.mark.parametrize(("setting", "pointer"), [
    ({"temperature": 0.0}, "/temperature"), ({"top_p": 1.0}, "/top_p"),
    ({"extra_body": {"top_k": 1}}, "/extra_body/top_k"),
])
def test_version_rejects_sampling_parameters(version, setting, pointer):
    with pytest.raises(sdk.Invalid, match="unsupported_for_version") as error:
        Agent().check_config(an_config(anthropic_messages={"version": version} if version is not None else None,
                                       **setting))
    assert error.value.pointer == pointer


def test_anthropic_version_requires_calendar_date():
    with pytest.raises(sdk.Invalid) as error:
        Agent().check_config(an_config(anthropic_messages=AnthropicMessages(version="20261021")))
    assert error.value.pointer == "/anthropic_messages/version"
    assert error.value.message == "use a date in YYYY-MM-DD format"


def test_older_anthropic_version_sends_sampling_parameters():
    driver, requests = an_driver(answer(), anthropic_messages={"version": "2023-06-01"},
                                 temperature=0.25, top_p=0.8, extra_body={"top_k": 3})
    with driver:
        turn(driver, p.Prompt(messages=[user("Question")]))
        assert request(requests) == body(row("user", text("Question")), temperature=0.25, top_p=0.8, top_k=3)
        assert dict(requests[-1].headers)["anthropic-version"] == "2023-06-01"


@pytest.mark.parametrize("anthropic", [False, True])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("with_calls", [False, True])
def test_unknown_finish_is_used_without_retry(anthropic, stream, with_calls, waits):
    finish = "future_reason"
    if anthropic:
        blocks = [CALL] if with_calls else [TEXT]
        reply = response_stream(finish, blocks) if stream else answer(finish, blocks=blocks)
    else:
        reply = chat_answer(finish=finish, text=None if with_calls else "Answer",
                            calls=[("call-label", "lookup", "{}")] if with_calls else None)
        if stream:
            wire = json.loads(reply.body)["choices"][0]["message"]
            if with_calls:
                wire["tool_calls"][0]["index"] = 0
            reply = stream_reply({"choices": [{"delta": wire, "finish_reason": finish}]})
    factory = an_driver if anthropic else driver_for
    driver, requests = factory(reply, reply, stream=stream, retry=Retry(waits=["1"]), on_failure="skip")
    with driver:
        turn(driver)
        completion = output(driver)
        assert len(requests) == 1 and waits == []
        assert completion.finish == ("tool_calls" if with_calls else "stop")
        assert completion.meta["provider_finish"] == finish
        assert driver.evidence[-1]["unknown_finish"] == finish


def test_inline_after_few_shot_tool_call_moves_past_its_result():
    driver, requests = an_driver(answer())
    with driver:
        turn(driver, p.Prompt(messages=[
            user("Example"), call_message(), user("Update", "system"), result_message(content=[]),
        ]))
        assert request(requests) == body(
            row("user", text("Example")), row("assistant", {**CALL, "input": {}}),
            row("user", {"type": "tool_result", "tool_use_id": CALL["id"], "is_error": False}),
            row("system", text("Update")),
        )


@pytest.mark.parametrize(("reply", "tools"), [
    (answer("refusal", blocks=[]), None),
    (answer("max_tokens", blocks=[THINKING]), [tool("lookup")]),
])
def test_inline_instruction_folds_when_assistant_boundary_disappears(reply, tools):
    driver, requests = an_driver(answer(blocks=[THINKING, TEXT]), reply, answer())
    with driver:
        turn(driver, p.Prompt(messages=[user("Opening")]))
        turn(driver, p.Prompt(messages=[user("First"), user("Update", "system")]), at=2)
        turn(driver, p.Prompt(messages=[user("Second")], tools=tools), at=3)
        assert request(requests) == body(
            row("user", text("Opening")), row("assistant", TEXT),
            row("user", text("First"), text("[system] Update"), text("Second")),
            **({"tools": [tool_wire()]} if tools else {}),
        )
        history = driver.state.history
        assert any(entry.message.role == "user" and p.PartText(text="[system] Update") in entry.message.content
                   for entry in history.entries)
        assert not any(entry.message.role == "system" for entry in history.entries)
        assert driver.evidence[-1]["thinking_omitted"] == {"count": 1 if tools is None else 2, "reason": "system_folded"}
        assert "empty_assistant_omitted" in driver.evidence[-1]["wire_losses"]
        assert "inline_instructions_as_user_text" in driver.evidence[-1]["wire_losses"]


def test_inline_instruction_folds_before_new_user_after_api_switch():
    driver, requests = driver_for(
        chat_answer(text=None, finish="length", reasoning_content="Working"), answer(),
        max_output_tokens=1024,
    )
    with driver:
        turn(driver, p.Prompt(messages=[user("First"), user("Update", "system")]))
        config = replace(driver.component.config, api=API)
        with driver.restored(driver.capture(), config=config) as restored:
            turn(restored, p.Prompt(messages=[user("Second")]), at=2)
            assert output(restored).finish == "stop"
            assert request(requests) == body(
                row("user", text("First"), text("[system] Update"), text("Second")),
            )
            call, = [event for event in restored.evidence if event["event"] == "provider_call"]
            assert "inline_instructions_as_user_text" in call["wire_losses"]


def test_fold_after_tool_result_preserves_pairing_and_folds_earlier_lost_boundary():
    driver, requests = an_driver(answer("max_tokens", blocks=[THINKING]), answer("tool_use", blocks=[CALL]),
                                 answer("refusal", blocks=[]), answer())
    with driver:
        turn(driver, p.Prompt(messages=[user("First"), user("Older update", "system")]))
        turn(driver, p.Prompt(messages=[user("Find it")]), at=2)
        turn(driver, p.Prompt(messages=[result_message(content=[]), user("Latest update", "system")]), at=3)
        turn(driver, p.Prompt(messages=[user("Next")]), at=4)
        assert request(requests) == body(
            row("user", text("First"), text("[system] Older update"), text("Find it")),
            row("assistant", CALL),
            row("user", {"type": "tool_result", "tool_use_id": CALL["id"], "is_error": False},
                text("[system] Latest update"), text("Next")),
        )
        assert driver.evidence[-1]["thinking_omitted"] == {"count": 1, "reason": "system_folded"}


@pytest.mark.parametrize("finish", ["budget", "tool_rounds"])
def test_paused_inline_instruction_folds_in_history_and_next_prompt_succeeds(finish):
    usage = {"input_tokens": 2, "output_tokens": 1}
    driver, requests = an_driver(answer(blocks=[THINKING, TEXT], usage=usage),
                                 answer("pause_turn", usage=usage), answer(),
                                 max_tool_rounds=0, token_budget=6 if finish == "budget" else None)
    with driver:
        turn(driver, p.Prompt(messages=[user("Opening")]))
        turn(driver, p.Prompt(messages=[
            user("First"), user("Update", "system"), user("Keep the labels", "developer"),
        ]), at=2)
        assert request(requests)["messages"][-1] == row("system", text("Update"), text("Keep the labels"))
        assert output(driver).finish == finish
        assert driver.state.history.thinking_floor == 1
        assert driver.state.history.thinking_floor_reason == "system_folded"
        # A restore with stricter placement accepts the already folded history.
        config = replace(driver.component.config, token_budget=None,
                         anthropic_messages=AnthropicMessages(system_messages="refuse"))
        with driver.restored(driver.capture(), config=config) as restored:
            turn(restored, p.Prompt(messages=[
                user("Second"), p.Message(role="assistant", content=[p.PartText(text="Example")]), user("Third"),
            ]), at=3)
            assert output(restored).finish == "stop"
            assert request(requests) == body(
                row("user", text("Opening")), row("assistant", TEXT),
                row("user", text("First"), text("[system] Update"), text("[system] Keep the labels"), text("Second")),
                row("assistant", text("Example")), row("user", text("Third")),
            )
            assert restored.evidence[-1]["thinking_omitted"] == {"count": 1, "reason": "system_folded"}


def test_empty_trailing_reply_folds_instruction_before_derive():
    driver, requests = an_driver(answer("refusal", blocks=[]), answer())
    with driver:
        turn(driver, p.Prompt(messages=[user("First"), user("Update", "system")]))
        assert request(requests) == body(row("user", text("First")), row("system", text("Update")))
        config = replace(driver.component.config, anthropic_messages=AnthropicMessages(system_messages="refuse"))
        with driver.restored(driver.capture(), config=config) as restored:
            assert restored.state.history.entries[1].system_folded
            turn(restored, p.Prompt(messages=[user("Second")]), at=2)
            assert request(requests) == body(row("user", text("First"), text("[system] Update"), text("Second")))


@pytest.mark.parametrize("version", ["2023-06-01", "2026-10-21", "2027-01-01"])
def test_direct_assistant_document_is_refused_when_replayed(version):
    document = {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "The label."}}
    driver, requests = an_driver(answer(blocks=[TEXT, document]), answer(), anthropic_messages={"version": version})
    with driver:
        turn(driver)
        with driver.restored(driver.capture()) as restored:
            prompt = p.Prompt(messages=[user("Continue the answer.", "assistant"), user("Next question.")])
            if version == "2023-06-01":
                turn(restored, prompt, at=2)
                assert request(requests)["messages"][1] == row("assistant", TEXT, document, text("Continue the answer."))
            else:
                with pytest.raises(sdk.Fail) as error:
                    turn(restored, prompt, at=2)
                assert error.value.code == "document_in_assistant"
                assert len(requests) == 1


@pytest.mark.parametrize("search_result", [False, True])
@pytest.mark.parametrize("version", ["2023-06-01", "2026-10-21", "2027-01-01"])
def test_user_citations_are_refused_in_replayed_blocks(search_result, version):
    cited = {**text("The label."), "citations": [{"type": "search_result_location", "cited_text": "The label."}]}
    block = {"type": "search_result", "source": "index", "title": "Label", "content": [cited]} if search_result else cited
    driver, requests = an_driver(answer("refusal", blocks=[]), answer(), anthropic_messages={"version": version})
    with driver:
        turn(driver, p.Prompt(messages=[user("First"), user("Update", "system")]))
        # Provider replies are assistant entries. Model a snapshot carrying user-side raw.
        history = driver.state.history
        history.entries[0] = replace(history.entries[0], api=API, raw=[block])
        assert history.entries[1].system_folded
        with driver.restored(driver.capture()) as restored:
            prompt = p.Prompt(messages=[user("Next question.")])
            if version == "2023-06-01":
                turn(restored, prompt, at=2)
                assert request(requests)["messages"] == [row("user", block, text("[system] Update"),
                                                             text("Next question."))]
            else:
                with pytest.raises(sdk.Fail) as error:
                    turn(restored, prompt, at=2)
                assert error.value.code == "citations_in_user"
                assert len(requests) == 1


def test_assistant_citations_and_nested_document_survive_fold_and_role_merges():
    cited = {**TEXT, "citations": [{"type": "search_result_location", "cited_text": "The label."}]}
    result = {"type": "web_fetch_tool_result", "tool_use_id": "fetch-1", "content": {
        "type": "web_fetch_result", "content": {"type": "document", "source": {
            "type": "text", "media_type": "text/plain", "data": "The label.",
        }},
    }}
    driver, requests = an_driver(answer(blocks=[cited, result]), answer("refusal", blocks=[]), answer())
    with driver:
        turn(driver, p.Prompt(messages=[user("First")]))
        turn(driver, p.Prompt(messages=[user("Second"), user("Update", "system")]), at=2)
        prompt = p.Prompt(messages=[p.Message(role="user", content=[p.PartJson(value=cited)])])
        turn(driver, prompt, at=3)
        assert request(requests)["messages"] == [
            row("user", text("First")),
            row("assistant", cited, result),
            row("user", text("Second"), text("[system] Update"),
                text(json.dumps(cited, ensure_ascii=False, separators=(",", ":")))),
        ]


def test_empty_user_citations_are_sent_in_2026_10_21():
    block = {**text("The label."), "citations": []}
    driver, requests = an_driver(answer(), answer(), anthropic_messages={"version": "2026-10-21"})
    with driver:
        turn(driver, p.Prompt(messages=[user("First")]))
        # Model a snapshot carrying user-side raw.
        history = driver.state.history
        history.entries[0] = replace(history.entries[0], api=API, raw=[block])
        with driver.restored(driver.capture()) as restored:
            turn(restored, p.Prompt(messages=[user("Next question.")]), at=2)
            assert request(requests)["messages"] == [
                row("user", block), row("assistant", TEXT), row("user", text("Next question.")),
            ]
            assert dict(requests[-1].headers)["anthropic-version"] == "2026-10-21"


@pytest.mark.parametrize("message", ["System role unavailable for this model", "Thinking bound to another conversation"])
def test_provider_400_for_inline_system_or_thinking_does_not_retry(message, waits):
    bad = sdk.Fetched(400, (), json.dumps({"error": {"message": message}}).encode())
    driver, requests = an_driver(answer(blocks=[THINKING, TEXT]), bad,
                                 on_failure="skip", retry=Retry(waits=["1"]))
    with driver:
        turn(driver, p.Prompt(messages=[user("First")]))
        turn(driver, p.Prompt(messages=[user("Second"), user("Update", "system")]), at=2)
        assert request(requests) == body(
            row("user", text("First")), row("assistant", THINKING, TEXT), row("user", text("Second")),
            row("system", text("Update")),
        )
        assert output(driver).finish == "failed"
        assert len(requests) == 2 and waits == []


def test_default_anthropic_version():
    driver, requests = an_driver(answer())
    with driver:
        turn(driver, p.Prompt(messages=[user("Question")]))
        assert request(requests) == body(row("user", text("Question")))
        assert dict(requests[-1].headers)["anthropic-version"] == "2026-10-21"


@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("opt_in", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_uncertain_timeout_and_cut_stream(api, opt_in, stream, waits):
    error = (sdk.NetworkError("upstream_response_truncated", 502, resolved=False) if stream
             else sdk.NetworkError("upstream_timeout", 504, resolved=False))
    final = (fixture("own/anthropic/final.sse" if api == ANTHROPIC else "own/usage-only.sse")
             if stream else answer_for(api))
    retry = replace(Retry(waits=["1"]), **({"uncertain": True} if opt_in else {}))
    driver, requests = driver_for(error, final, stream=stream, retry=retry, on_failure="skip", **options(api))
    with driver:
        turn(driver)
        attempts = next(item["attempts"] for item in driver.evidence if item["event"] == "provider_call")
        assert attempts[0] == {"status": error.status, "fault": error.code, "resolved": False, "outcome": "uncertain"}
        assert len(attempts) == len(requests) == 1 + opt_in
        assert output(driver).finish == ("stop" if opt_in else "failed")
        assert waits == ([1] if opt_in else [])
        if opt_in:
            assert requests[0].body == requests[1].body


def test_anthropic_requires_output_limit_at_config_check():
    with pytest.raises(sdk.Invalid, match="max_output_tokens"):
        Agent().check_config(config(api=ANTHROPIC))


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
