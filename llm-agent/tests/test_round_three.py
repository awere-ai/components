"""Regression tests for derive, network outcomes, call IDs and preset limits."""

import json
from dataclasses import replace
from fractions import Fraction

import awere_sdk as sdk
import pytest

from awere_ai_llm_agent.agent import Agent
from awere_ai_llm_agent.retry import schedule
from awere_ai_llm_agent.schemas import Cache, Reasoning, Retry
from test_agent import (
    FIXTURES, answer as chat_answer, attached, bind_open, config, driver_for, fixture, output,
    p, send_result, stream_reply, t, tool, turn, user, waits,
)
from test_anthropic import CALL, REDACTED, TEXT, THINKING, answer as anthropic_answer, result_message

CHAT = "chat_completions"
ANTHROPIC = "anthropic_messages"
APIS = [CHAT, ANTHROPIC]


def options(api):
    return {"api": api, **({"max_output_tokens": 1024} if api == ANTHROPIC else {})}


def answer(api):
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


def assert_derive_evidence(driver, old_api, new_api, old_model, new_model, dropped):
    assert [entry for entry in driver.evidence if entry["event"] == "derive"] == [{
        "event": "derive", "old_api": old_api, "new_api": new_api,
        "old_model": old_model, "new_model": new_model,
    }]
    assert [entry["count"] for entry in driver.evidence if entry["event"] == "reasoning_dropped"] == (
        [dropped] if dropped else []
    )


def test_chat_model_derive_drops_foreign_reasoning():
    driver, requests = driver_for(calls_reply(CHAT, "call-1", reasoning=True), answer(CHAT))
    with driver:
        begin_calls(driver)
        spent = driver.state.tokens_used
        changed = replace(driver.component.config, model="new-model")
        with driver.restored(driver.capture(), config=changed) as derived:
            follow_up(derived, "call-1", at=2)
            body = request_at(requests)
            assert body["model"] == "new-model"
            assert_pairing(body, CHAT, ["call-1"])
            assistant = body["messages"][1]
            assert not {"reasoning_content", "reasoning", "reasoning_details"} & assistant.keys()
            entries = [entry for entry in derived.state.history.entries if entry.message.role == "assistant"]
            assert [(entry.api, entry.model) for entry in entries] == [(CHAT, "example-model"), (CHAT, "new-model")]
            assert 0 < derived.state.tokens_used - spent < 100
            assert_derive_evidence(derived, CHAT, CHAT, "example-model", "new-model", 2)


def test_chat_omits_reasoning_from_prompt_assistant_entry():
    driver, requests = driver_for(answer(CHAT))
    with driver:
        assistant = p.Message(role="assistant", content=[
            p.PartText(text="Example answer."), p.PartReasoning(text="Example reasoning."),
        ])
        turn(driver, p.Prompt(messages=[user("Example question."), assistant, user("New question.")]))
        assert request_at(requests)["messages"][1] == {"role": "assistant", "content": "Example answer."}
        assert [event["count"] for event in driver.evidence if event["event"] == "reasoning_dropped"] == [1]


def test_anthropic_model_derive_preserves_thinking_in_attached_tool_loop():
    call = dict(CALL, id="call-1")
    blocks = [THINKING, REDACTED, call]
    driver, requests = driver_for(
        anthropic_answer("tool_use", blocks=blocks), answer(ANTHROPIC),
        api=ANTHROPIC, max_output_tokens=4096, max_context_tokens=8192,
        reasoning=Reasoning(budget_tokens=2048), tools=[attached()],
    )
    with driver:
        turn(driver)
        assert driver.outputs(Agent.tool_call)[0].value.call_id == "call-1"
        changed = replace(driver.component.config, model="another-claude")
        with driver.restored(driver.capture(), config=changed) as derived:
            send_result(derived, "call-1")
            body = request_at(requests)
            assert body["model"] == "another-claude"
            assert body["thinking"] == {"type": "enabled", "budget_tokens": 2048}
            assert body["messages"][1]["content"] == blocks
            assert_pairing(body, ANTHROPIC, ["call-1"])
            assert output(derived).finish == "stop"
            assert_derive_evidence(derived, ANTHROPIC, ANTHROPIC, "example-model", "another-claude", 0)


def test_derive_converts_tool_and_reasoning_history_across_both_apis():
    driver, requests = driver_for(calls_reply(CHAT, "call-1", reasoning=True),
                                  calls_reply(ANTHROPIC, "call-2", reasoning=True), answer(CHAT))
    with driver:
        begin_calls(driver)
        other = config(**options(ANTHROPIC), model="anthropic-model")
        with driver.restored(driver.capture(), config=other) as anthropic:
            follow_up(anthropic, "call-1", at=2)
            assert requests[-1].path == "/v1/messages"
            assert_pairing(request_at(requests), ANTHROPIC, ["call-1"])
            assert_derive_evidence(anthropic, CHAT, ANTHROPIC, "example-model", "anthropic-model", 2)
            with anthropic.restored(anthropic.capture(), config=config(model="another-chat")) as chat:
                follow_up(chat, "call-2", at=3)
                assert requests[-1].path == "/v1/chat/completions"
                body = request_at(requests)
                assert_pairing(body, CHAT, ["call-1", "call-2"])
                assistants = [msg for msg in body["messages"] if msg["role"] == "assistant"]
                assert all(not {"reasoning_content", "reasoning", "reasoning_details"} & msg.keys()
                           for msg in assistants)
                assert_derive_evidence(chat, ANTHROPIC, CHAT, "anthropic-model", "another-chat", 5)


def test_derive_round_trip_with_anthropic_and_openai_presets():
    presets = FIXTURES.parents[1] / "presets"
    anthropic = json.loads((presets / "anthropic.json").read_text())["config"]
    openai = json.loads((presets / "openai.json").read_text())["config"]
    anthropic |= {"model": "claude", "anthropic_beta": ["test-beta"], "cache": Cache(auto=True),
                  "max_context_tokens": 16384, "output_reserve": 8192}
    openai |= {"model": "openai", "max_context_tokens": 16384, "output_reserve": 2048}
    driver, requests = driver_for(
        anthropic_answer(blocks=[THINKING, TEXT]), answer(CHAT), answer(ANTHROPIC), **anthropic,
    )
    with driver:
        turn(driver)
        with driver.restored(driver.capture(), config=config(**openai)) as chat:
            turn(chat, at=2)
            assert requests[-1].path == openai["path"]
            assert request_at(requests)["messages"][1] == {"role": "assistant", "content": TEXT["text"]}
            assert chat.component.config.output_reserve == 2048
            with chat.restored(chat.capture(), config=config(**anthropic)) as messages:
                turn(messages, at=3)
                assert requests[-1].path == anthropic["path"]
                assert request_at(requests)["cache_control"] == {"type": "ephemeral"}
                assert request_at(requests)["messages"][1]["content"] == [TEXT]
                assert messages.component.config.anthropic_beta == ["test-beta"]
                assert messages.component.config.anthropic_version == anthropic["anthropic_version"]
                assert messages.component.config.output_reserve == 8192


def test_api_round_trip_converts_cited_assistant_reply_to_neutral_text():
    cited = {**TEXT, "citations": [{"type": "search_result_location", "cited_text": "The label."}]}
    document = {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "The label."}}
    driver, requests = driver_for(anthropic_answer(blocks=[cited, document]), answer(ANTHROPIC),
                                  anthropic_version="2023-06-01", **options(ANTHROPIC))
    with driver:
        turn(driver)
        with driver.restored(driver.capture(), config=config()) as chat:
            with chat.restored(chat.capture(), config=config(**options(ANTHROPIC))) as messages:
                turn(messages, p.Prompt(messages=[user("Continue.")]), at=2)
                assert request_at(requests)["messages"] == [
                    {"role": "user", "content": [{"type": "text", "text": "Test."}]},
                    {"role": "assistant", "content": [TEXT]},
                    {"role": "user", "content": [{"type": "text", "text": "Continue."}]},
                ]


def test_api_derive_rewrites_completed_and_pending_call_ids():
    first, second = "functions.lookup:0", "functions.lookup:1"
    driver, requests = driver_for(
        calls_reply(CHAT, first, "awere_1"), calls_reply(CHAT, second), answer(ANTHROPIC), answer(ANTHROPIC),
    )
    with driver:
        begin_calls(driver)
        follow_up(driver, first, "awere_1", at=2)
        target = config(**options(ANTHROPIC))
        with driver.restored(driver.capture(), config=target) as derived:
            # The environment answers with the ID it received before the derive.
            with derived.restored(derived.capture()) as restored:
                follow_up(restored, second, at=3)
                assert_pairing(request_at(requests), ANTHROPIC, ["awere_2", "awere_1", "awere_3"])
                assert [event for event in restored.evidence if event["event"] == "call_id_rewritten"] == [
                    {"event": "call_id_rewritten", "old_call_id": first, "call_id": "awere_2"},
                    {"event": "call_id_rewritten", "old_call_id": second, "call_id": "awere_3"},
                ]
                assert restored.state.history.entries[1].raw["tool_calls"][0]["id"] == first
                turn(restored, at=4)
                assert_pairing(request_at(requests), ANTHROPIC, ["awere_2", "awere_1", "awere_3"])
                assert sum(event["event"] == "call_id_rewritten" for event in restored.evidence) == 2


def test_api_derive_rewrites_pending_attached_call_id():
    call_id = "functions.lookup:0"
    driver, requests = driver_for(calls_reply(CHAT, call_id), answer(ANTHROPIC), tools=[attached()])
    with driver:
        turn(driver)
        assert driver.outputs(Agent.tool_call)[0].value.call_id == call_id
        target = replace(driver.component.config, **options(ANTHROPIC))
        with driver.restored(driver.capture(), config=target) as derived:
            send_result(derived, call_id)
            assert_pairing(request_at(requests), ANTHROPIC, ["awere_1"])
            assert output(derived).steps[1].content[0].call_id == call_id


@pytest.mark.parametrize(("pending_id", "queued_id", "wire_ids"), [
    ("attached-1", "functions.lookup:0", ["attached-1", "awere_1"]),
    ("functions.lookup:0", "awere_1", ["awere_2", "awere_1"]),
], ids=["rewrite-queued-id", "reserve-queued-id"])
def test_api_derive_converts_queued_call_ids(pending_id, queued_id, wire_ids):
    driver, requests = driver_for(
        calls_reply(CHAT, pending_id), answer(ANTHROPIC), answer(ANTHROPIC), tools=[attached()],
    )
    with driver:
        turn(driver)
        queued = p.Prompt(id="queued", messages=few_shot(queued_id))
        driver.inject(Agent.prompt, queued, at=2)
        driver.run_until(2)
        assert [prompt.id for prompt in driver.state.queue] == ["queued"]
        target = replace(driver.component.config, **options(ANTHROPIC))
        with driver.restored(driver.capture(), config=target) as derived:
            with derived.restored(derived.capture()) as restored:
                send_result(restored, pending_id, at=3)
                assert output(restored).prompt_id == "queued"
                assert output(restored).finish == "stop"
                assert_pairing(request_at(requests), ANTHROPIC, wire_ids)
                assert [call_id for entry in restored.state.history.entries for call_id in entry.call_ids()] == [
                    pending_id, queued_id,
                ]
                assert [event for event in restored.evidence if event["event"] == "call_id_rewritten"] == [{
                    "event": "call_id_rewritten",
                    "old_call_id": next(id for id in (pending_id, queued_id) if ":" in id),
                    "call_id": next(id for id in wire_ids if id not in (pending_id, queued_id)),
                }]


def test_api_derive_reassigns_alias_that_now_matches_a_queued_id():
    original = "functions.lookup:0"
    driver, requests = driver_for(
        calls_reply(CHAT, original), answer(ANTHROPIC), calls_reply(CHAT, "pending"),
        answer(ANTHROPIC), answer(ANTHROPIC), tools=[attached()],
    )
    with driver:
        turn(driver)
        chat = driver.component.config
        anthropic = replace(chat, **options(ANTHROPIC))
        with driver.restored(driver.capture(), config=anthropic) as first_switch:
            send_result(first_switch, original, at=2)
            assert_pairing(request_at(requests), ANTHROPIC, ["awere_1"])
            with first_switch.restored(first_switch.capture(), config=chat) as back:
                turn(back, at=3)
                back.inject(Agent.prompt, p.Prompt(id="queued", messages=few_shot("awere_1")), at=4)
                back.run_until(4)
                with back.restored(back.capture(), config=anthropic) as second_switch:
                    send_result(second_switch, "pending", at=5)
                    assert output(second_switch).prompt_id == "queued"
                    assert_pairing(request_at(requests), ANTHROPIC, ["awere_2", "pending", "awere_1"])


@pytest.mark.parametrize(("queued", "code"), [
    pytest.param(p.Prompt(messages=[
        p.Message(role="user", content=[p.PartAudio(data=sdk.Object(b"wav", "audio/wav"))]),
    ]), "unsupported_part", id="audio"),
    pytest.param(p.Prompt(messages=[
        p.Message(role="user", content=[p.PartFile(data=sdk.Object(b"\xff", "text/plain"), filename="bad.txt")]),
    ]), "unsupported_part", id="non-utf8-file"),
    pytest.param(p.Prompt(messages=[user("Later instructions.", "system")]),
                 "system_position", id="instructions-without-user"),
    pytest.param(p.Prompt(messages=[user("Question."), user("Answer.", "assistant")]),
                 "assistant_last", id="assistant-last"),
    pytest.param(p.Prompt(messages=[user("Question.")], response_format=p.ResponseFormat(kind="json_object")),
                 "invalid_response_format", id="response-format"),
    pytest.param(p.Prompt(messages=[user("Question.")], max_output_tokens=3073),
                 "context_too_small", id="output-limit"),
    pytest.param(p.Prompt(messages=[user("Question.")], tools=[tool("report")]),
                 "tool_name_conflict", id="tool-name-conflict"),
])
def test_api_derive_refuses_incompatible_queued_prompt(queued, code):
    driver, requests = driver_for(
        calls_reply(CHAT, "pending"), tools=[attached()], max_context_tokens=8192,
    )
    with driver:
        turn(driver)
        driver.inject(Agent.prompt, p.Prompt(id="first", messages=[user("First queued question.")]), at=2)
        driver.inject(Agent.prompt, replace(queued, id="second"), at=3)
        driver.run_until(3)
        assert [prompt.id for prompt in driver.state.queue] == ["first", "second"]
        target = replace(driver.component.config, **options(ANTHROPIC), max_context_tokens=4096,
                         tools=[attached(), attached("report")])
        with pytest.raises(sdk.AuthorError, match=f"history_incompatible: {code}"):
            driver.restored(driver.capture(), config=target)
        assert len(requests) == 1


def test_api_derive_accepts_queued_reset_with_leading_instructions():
    driver, requests = driver_for(
        calls_reply(CHAT, "pending"), answer(ANTHROPIC), answer(ANTHROPIC), tools=[attached()],
    )
    with driver:
        turn(driver)
        driver.inject(Agent.prompt, p.Prompt(
            id="queued", reset=True, messages=[user("New instructions.", "system"), user("New question.")],
        ), at=2)
        driver.run_until(2)
        target = replace(driver.component.config, **options(ANTHROPIC))
        with driver.restored(driver.capture(), config=target) as derived:
            send_result(derived, "pending", at=3)
            assert output(derived).prompt_id == "queued"
            body = request_at(requests)
            assert body["system"] == [{"type": "text", "text": "New instructions."}]
            assert body["messages"] == [{"role": "user", "content": [{"type": "text", "text": "New question."}]}]


def test_api_derive_checks_queued_tool_names_when_switching_to_chat():
    driver, requests = driver_for(calls_reply(ANTHROPIC, "pending"), tools=[attached()], **options(ANTHROPIC))
    with driver:
        turn(driver)
        driver.inject(Agent.prompt, p.Prompt(messages=[user("Next.")], tools=[tool("t" * 100)]), at=2)
        driver.run_until(2)
        target = replace(driver.component.config, api=CHAT)
        with pytest.raises(sdk.AuthorError, match="history_incompatible: invalid_tool_name"):
            driver.restored(driver.capture(), config=target)
        assert len(requests) == 1


def test_api_derive_checks_received_result_while_another_remains_pending():
    driver, requests = driver_for(calls_reply(CHAT, "received", "pending"), tools=[attached()])
    with driver:
        turn(driver)
        result = t.ToolResult(call_id="received", content=[t.PartImage(data=sdk.Object(b"bmp", "image/bmp"))])
        driver.inject(Agent.tool_result, result, at=2, sender="local-tool")
        driver.run_until(2)
        first, second = driver.state.active.pending
        assert first.result is not None
        assert second.result is None
        target = replace(driver.component.config, **options(ANTHROPIC))
        with pytest.raises(sdk.AuthorError, match="history_incompatible: unsupported_part"):
            driver.restored(driver.capture(), config=target)
        assert len(requests) == 1


@pytest.mark.parametrize(("source", "message", "code"), [
    (CHAT, user("Later instructions.", "system"), "system_position"),
    (CHAT, p.Message(role="user", content=[p.PartAudio(data=sdk.Object(b"wav", "audio/wav"))]),
     "unsupported_part"),
    (CHAT, p.Message(role="user", content=[
        p.PartFile(data=sdk.Object(b"csv", "text/csv"), filename="shelf.csv"),
    ]), "unsupported_part"),
    (CHAT, p.Message(role="user", content=[
        p.PartFile(data=sdk.Object(b"\xff", "text/plain"), filename="shelf.txt"),
    ]), "unsupported_part"),
    (ANTHROPIC, p.Message(role="user", content=[
        p.PartLink(url="https://assets.example/shelf.pdf", kind="file", media_type="application/pdf"),
    ]), "unsupported_part"),
])
def test_api_derive_refuses_incompatible_history(source, message, code):
    driver, requests = driver_for(answer(source), answer(source), allow_links=True, **options(source))
    with driver:
        turn(driver)
        turn(driver, p.Prompt(messages=[message, user("Continue.")]), at=2)
        destination = ANTHROPIC if source == CHAT else CHAT
        target = config(**options(destination), allow_links=True)
        with pytest.raises(sdk.AuthorError, match=f"history_incompatible: {code}"):
            driver.restored(driver.capture(), config=target)
        assert len(requests) == 2


def test_api_derive_refuses_instructions_after_omitted_assistant():
    driver, requests = driver_for(chat_answer(text=None, finish="content_filter"), answer(CHAT))
    with driver:
        # A Chat request can have no messages. Its empty assistant entry still precedes the later instruction.
        turn(driver, p.Prompt())
        turn(driver, p.Prompt(messages=[user("Later instructions.", "system"), user("Continue.")]), at=2)
        with pytest.raises(sdk.AuthorError, match="history_incompatible: system_position"):
            driver.restored(driver.capture(), config=config(**options(ANTHROPIC)))
        assert len(requests) == 2


def test_api_derive_refuses_paused_anthropic_turn():
    block = {"type": "server_tool_use", "id": "server-1", "name": "read_index", "input": {}}
    driver, requests = driver_for(anthropic_answer("pause_turn", blocks=[block]), **options(ANTHROPIC))
    with driver:
        driver.inject(Agent.prompt, p.Prompt(messages=[user("Find it.")]), at=1)
        driver.step()
        driver.step()
        assert driver.state.active.pause_start is not None
        with pytest.raises(sdk.AuthorError, match="history_incompatible: paused_turn"):
            driver.restored(driver.capture(), config=config())
        assert len(requests) == 1


@pytest.mark.parametrize("active", [False, True])
def test_api_derive_refuses_incompatible_environment_tool_name(active):
    reply = calls_reply(ANTHROPIC, "call-1") if active else answer(ANTHROPIC)
    driver, requests = driver_for(reply, tools=[attached()], **options(ANTHROPIC))
    with driver:
        turn(driver, p.Prompt(messages=[user("Continue.")], tools=[tool("t" * 100)]))
        with pytest.raises(sdk.AuthorError, match="history_incompatible: invalid_tool_name"):
            driver.restored(driver.capture(), config=config(tools=[attached()]))
        assert len(requests) == 1


@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("active", [False, True])
def test_derive_refuses_attached_tool_name_already_in_environment(api, active):
    reply = calls_reply(api, "call-1") if active else answer(api)
    driver, requests = driver_for(reply, tools=[attached()], **options(api))
    with driver:
        turn(driver, p.Prompt(messages=[user("Continue.")], tools=[tool("report")]))
        target = replace(driver.component.config, tools=[attached(), attached("report")])
        with pytest.raises(sdk.AuthorError, match="tool_name_conflict"):
            driver.restored(driver.capture(), config=target)
        assert len(requests) == 1


@pytest.mark.parametrize("destination", APIS)
def test_derive_still_checks_destination_config(destination):
    source = ANTHROPIC if destination == CHAT else CHAT
    driver, _ = driver_for(**options(source))
    with driver:
        incompatible = {"seed": 1} if destination == ANTHROPIC else {"cache": Cache()}
        with pytest.raises(sdk.AuthorError, match="config_check_failed"):
            driver.restored(driver.capture(), config=config(**options(destination), **incompatible))


def test_restore_refuses_different_config_schema_identity():
    driver, _ = driver_for()
    with driver:
        snapshot = driver.capture()
        entry = snapshot.entries["sdk"]
        snapshot.entries["sdk"] = replace(entry, value={
            **entry.value, "config_schema": {"id": "test.foreign.config", "version": "1.0"},
        })
        with pytest.raises(sdk.AuthorError, match="the snapshot uses a different config schema"):
            driver.restored(snapshot)


@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("tools", [[], [replace(attached(), instance="other-tool")]])
def test_derive_refuses_pending_attached_tool_changes(api, tools):
    driver, _ = driver_for(calls_reply(api, "pending"), tools=[attached()], **options(api))
    with driver:
        turn(driver)
        changed = replace(driver.component.config, tools=tools)
        with pytest.raises(sdk.AuthorError, match="tool_pending"):
            driver.restored(driver.capture(), config=changed)


@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("opt_in", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_uncertain_timeout_and_cut_stream(api, opt_in, stream, waits):
    error = (sdk.NetworkError("upstream_response_truncated", 502, resolved=False) if stream
             else sdk.NetworkError("upstream_timeout", 504, resolved=False))
    final = (fixture("own/anthropic/final.sse" if api == ANTHROPIC else "own/usage-only.sse")
             if stream else answer(api))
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


@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("stream", [False, True])
def test_fills_call_ids_within_and_across_replies_after_restore(api, stream):
    first = calls_reply(api, "same", "same", None, "", "awere_1", stream=stream)
    second = calls_reply(api, "same", None, stream=stream)
    final = (fixture("own/anthropic/final.sse" if api == ANTHROPIC else "own/usage-only.sse")
             if stream else answer(api))
    driver, requests = driver_for(first, second, final, stream=stream, **options(api))
    with driver:
        begin_calls(driver)
        initial = ["same", "awere_2", "awere_3", "awere_4", "awere_1"]
        assert [part.id for part in output(driver).message.content] == initial
        raw = driver.state.history.entries[-1].raw
        calls = raw["tool_calls"] if api == CHAT else raw
        assert [call.get("id") for call in calls] == ["same", "same", None, "", "awere_1"]
        assert [event["call_id"] for event in driver.evidence if event["event"] == "call_id_filled"] == initial[1:4]
        with driver.restored(driver.capture()) as restored:
            follow_up(restored, *initial, at=2)
            assert_pairing(request_at(requests), api, initial)
            subsequent = ["awere_5", "awere_6"]
            assert [part.id for part in output(restored).message.content] == subsequent
            assert [event["call_id"] for event in restored.evidence if event["event"] == "call_id_filled"] == subsequent
            follow_up(restored, *subsequent, at=3)
            assert_pairing(request_at(requests), api, initial + subsequent)
            replayed = restored.state.history.entries[1].raw
            assert replayed == raw


@pytest.mark.parametrize("api", APIS)
def test_call_id_counter_restores_independently_of_used_ids(api):
    driver, requests = driver_for(calls_reply(api, None), calls_reply(api, None), **options(api))
    with driver:
        begin_calls(driver)
        assert output(driver).message.content[0].id == "awere_1"
        # Isolate the persistent counter from the independent used-ID safeguard.
        driver.state.call_ids.clear()
        with driver.restored(driver.capture()) as restored:
            assert restored.state.call_id_count == 1
            turn(restored, p.Prompt(messages=[user("Start over.")], reset=True), at=2)
            assert output(restored).message.content[0].id == "awere_2"
            assert len(requests) == 2


def test_legacy_function_call_fills_id_and_replays_with_matching_result():
    legacy = {"name": "lookup", "arguments": "{}"}
    reply = chat_answer(text=None, finish="function_call", function_call=legacy)
    driver, requests = driver_for(reply, answer(CHAT))
    with driver:
        begin_calls(driver)
        assert output(driver).finish == "tool_calls"
        call, = output(driver).message.content
        assert (call.id, call.name, call.arguments) == ("awere_1", "lookup", {})
        assert [event["call_id"] for event in driver.evidence if event["event"] == "call_id_filled"] == ["awere_1"]
        follow_up(driver, call.id, at=2)
        body = request_at(requests)
        assert_pairing(body, CHAT, ["awere_1"])
        assistant = body["messages"][1]
        assert "function_call" not in assistant
        assert assistant["tool_calls"] == [{"id": "awere_1", "type": "function", "function": legacy}]
        assert driver.state.history.entries[1].raw["function_call"] == legacy


@pytest.mark.parametrize("api", APIS)
def test_prompt_cannot_reuse_answered_history_call_id(api):
    call_id = "previous-id"
    driver, requests = driver_for(calls_reply(api, call_id), answer(api), answer(api), **options(api))
    with driver:
        begin_calls(driver)
        follow_up(driver, call_id, at=2)
        assert driver.state.unanswered == []
        assert any(call_id in entry.call_ids() for entry in driver.state.history.entries)
        with pytest.raises(sdk.Fail) as error:
            turn(driver, p.Prompt(messages=few_shot(call_id)), at=3)
        assert error.value.code == "call_id_reused"
        assert len(requests) == 2


@pytest.mark.parametrize("api", APIS)
def test_prompt_cannot_answer_and_reuse_outstanding_call_id(api):
    call_id = "previous-id"
    driver, requests = driver_for(calls_reply(api, call_id), answer(api), **options(api))
    with driver:
        begin_calls(driver)
        # Exercise the outstanding ID independently of the retained history.
        driver.state.history.entries.pop()
        assert driver.state.unanswered == [call_id]
        assert all(call_id not in entry.call_ids() for entry in driver.state.history.entries)
        with driver.restored(driver.capture()) as restored:
            result = result_message(call_id, content=[p.PartText(text="Found it.")])
            with pytest.raises(sdk.Fail) as error:
                turn(restored, p.Prompt(messages=[result, *few_shot(call_id)]), at=2)
            assert error.value.code == "call_id_reused"
        assert len(requests) == 1


@pytest.mark.parametrize("api", APIS)
def test_prompt_can_resend_same_few_shot_exchange_with_reset(api):
    driver, requests = driver_for(answer(api), answer(api), **options(api))
    with driver:
        prompt = p.Prompt(messages=few_shot("example-1"), reset=True)
        for at in (1, 2):
            turn(driver, prompt, at=at)
            assert output(driver).finish == "stop"
            assert_pairing(request_at(requests), api, ["example-1"])
        assert len(requests) == 2


@pytest.mark.parametrize("api", APIS)
def test_prompt_can_retry_rolled_back_few_shot_exchange(api):
    failed = sdk.Fetched(400, (), b"{}")
    driver, requests = driver_for(failed, calls_reply(api, None), on_failure="skip", **options(api))
    with driver:
        prompt = p.Prompt(messages=few_shot("awere_1"))
        turn(driver, prompt)
        assert output(driver).finish == "failed"
        assert not any(list(entry.call_ids()) for entry in driver.state.history.entries)
        assert "awere_1" in driver.state.call_ids
        turn(driver, prompt, at=2)
        assert_pairing(request_at(requests), api, ["awere_1"])
        pending, = output(driver).message.content
        assert pending.id == "awere_2"


@pytest.mark.parametrize("api", APIS)
def test_prompt_cannot_reuse_call_id_across_its_own_exchanges(api):
    driver, requests = driver_for(answer(api), **options(api))
    with driver:
        call = p.Message(role="assistant", content=[p.PartToolCall(id="repeat", name="lookup", arguments={})])
        result = result_message("repeat", content=[p.PartText(text="Found it.")])
        messages = [user("First."), call, result, user("Second."), call, result, user("Continue.")]
        with pytest.raises(sdk.Fail) as error:
            turn(driver, p.Prompt(messages=messages))
        assert error.value.code == "call_id_reused"
        assert requests == []


def test_chat_unset_output_limit_uses_local_reserve():
    driver, requests = driver_for(
        chat_answer(text="word " * 830), chat_answer(), max_context_tokens=5120, output_reserve=4096,
    )
    with driver:
        turn(driver)
        turn(driver, p.Prompt(messages=[user("Continue.")]), at=2)
        assert all("max_tokens" not in json.loads(r.body) and "max_completion_tokens" not in json.loads(r.body)
                   for r in requests)
        assert output(driver).meta["trimmed_turns"] == 1


@pytest.mark.parametrize("output_limit", [None, 1024])
@pytest.mark.parametrize("available", [0, 1023, 1024])
def test_config_requires_minimum_input_context(output_limit, available):
    reserve = 4096 if output_limit is None else output_limit
    conf = config(max_context_tokens=reserve + available, max_output_tokens=output_limit, output_reserve=4096)
    if available < 1024:
        with pytest.raises(sdk.Invalid, match="context_too_small"):
            Agent().check_config(conf)
    else:
        Agent().check_config(conf)


@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("available", [0, 1023, 1024])
def test_prompt_output_limit_requires_minimum_input_context(api, available):
    driver, requests = driver_for(answer(api), **options(api))
    with driver:
        limit = driver.component.config.max_context_tokens - available
        prompt = p.Prompt(messages=[user("Question.")], max_output_tokens=limit)
        if available < 1024:
            with pytest.raises(sdk.Fail) as error:
                turn(driver, prompt)
            assert error.value.code == "context_too_small"
            assert requests == []
        else:
            turn(driver, prompt)
            assert request_at(requests)["max_tokens" if api == ANTHROPIC else "max_completion_tokens"] == limit


@pytest.mark.parametrize("api", APIS)
def test_prompt_output_limit_is_checked_at_enqueue(api):
    driver, requests = driver_for(answer(api), **options(api))
    with driver:
        limit = driver.component.config.max_context_tokens - 1023
        driver.inject(Agent.prompt, p.Prompt(messages=[user("Question.")], max_output_tokens=limit), at=1)
        with pytest.raises(sdk.Fail) as error:
            driver.step()
        assert error.value.code == "context_too_small"
        assert requests == []


def test_derive_refuses_queued_prompt_with_insufficient_input_context():
    driver, requests = driver_for(chat_answer())
    with driver:
        driver.inject(Agent.prompt, p.Prompt(messages=[user("Another question.")], max_output_tokens=512), at=1)
        driver.inject(Agent.prompt, p.Prompt(messages=[user("Question.")], max_output_tokens=3072), at=1)
        driver.step()
        assert [prompt.max_output_tokens for prompt in driver.state.queue] == [512, 3072]
        target = replace(driver.component.config, max_context_tokens=4095)
        with pytest.raises(sdk.AuthorError, match="context_too_small"):
            driver.restored(driver.capture(), config=target)
        assert requests == []


def test_derive_refuses_active_prompt_with_insufficient_input_context():
    driver, requests = driver_for(calls_reply(CHAT, "pending"), chat_answer(), tools=[attached()])
    with driver:
        turn(driver, p.Prompt(messages=[user("Question.")], max_output_tokens=3072))
        target = replace(driver.component.config, max_context_tokens=4095)
        with pytest.raises(sdk.AuthorError, match="context_too_small"):
            driver.restored(driver.capture(), config=target)
        assert len(requests) == 1


@pytest.mark.parametrize("reserve", ["max_output_tokens", "output_reserve"])
def test_derive_refuses_when_configured_reserve_leaves_insufficient_input_context(reserve):
    driver, requests = driver_for(chat_answer())
    with driver:
        snapshot = driver.capture()
        exact = replace(driver.component.config, **{reserve: 3072})
        with driver.restored(snapshot, config=exact):
            pass
        too_large = replace(exact, **{reserve: 3073})
        with pytest.raises(sdk.AuthorError, match="context_too_small"):
            driver.restored(snapshot, config=too_large)
        assert requests == []


def test_anthropic_requires_output_limit_at_config_check():
    with pytest.raises(sdk.Invalid, match="max_output_tokens"):
        Agent().check_config(config(api=ANTHROPIC))


@pytest.mark.parametrize("api", APIS)
def test_preset_timeout_and_request_capacity(api):
    paths = sorted((FIXTURES.parents[1] / "presets").glob("*.json"))
    presets = [json.loads(path.read_text()) for path in paths]
    matching = [preset for preset in presets if preset["config"]["api"] == api]
    assert matching
    for preset in matching:
        conf = config(**(preset["config"] | {"retry": None, "max_context_tokens": 16384, "output_reserve": 4096}))
        Agent().check_config(conf)
        retry_waits, cap = schedule(Retry())
        for route in preset["route"].values():
            timeout = Fraction(route["timeout"])
            assert timeout == 600
            assert timeout * (1 + len(retry_waits)) + sum(max(wait, cap) for wait in retry_waits) == 3480
            assert route["limits"]["requests"] >= (100 + 1) * (1 + conf.max_tool_rounds) * (1 + len(retry_waits))
