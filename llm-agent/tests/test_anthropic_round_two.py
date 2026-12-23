"""Round-two provider behavior, exercised with local replies and original wire bodies."""

import json
from dataclasses import replace
from types import SimpleNamespace

import awere_sdk as sdk
import pytest

from awere_ai_llm_agent.agent import Agent, State
from awere_ai_llm_agent.history import Entry, History
from awere_ai_llm_agent.schemas import Reasoning, Retry
from awere_ai_llm_agent.wire.anthropic_messages import API
from test_agent import answer as chat_answer
from test_agent import attached, bind_open, driver_for, output, p, send_result, stream_reply, t, tool, turn, user, waits
from test_anthropic import CALL, REDACTED, TEXT, THINKING, an_config, an_driver, answer, call_message, result_message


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


def test_environment_tool_replacement_leaves_a_leading_run_of_thinking_out():
    first = answer(blocks=[THINKING, REDACTED, TEXT])
    driver, requests = an_driver(first, first, first, answer())
    with driver:
        turn(driver, p.Prompt(messages=[user("First")], tools=[tool("lookup")]))
        turn(driver, p.Prompt(messages=[user("Second")], tools=[]), at=2)
        prefix = [row("user", text("First")), row("assistant", TEXT), row("user", text("Second"))]
        assert request(requests) == body(*prefix)
        assert driver.evidence[-1]["thinking_omitted"] == {"count": 2, "reason": "tools_changed"}
        turn(driver, p.Prompt(messages=[user("Third")], tools=[]), at=3)
        prefix += [row("assistant", THINKING, REDACTED, TEXT), row("user", text("Third"))]
        assert request(requests) == body(*prefix)
        turn(driver, p.Prompt(messages=[user("Fourth")]), at=4)
        assert request(requests) == body(
            *prefix, row("assistant", THINKING, REDACTED, TEXT), row("user", text("Fourth")),
        )
        assert driver.evidence[-1]["thinking_omitted"] == {"count": 2, "reason": "tools_changed"}


@pytest.mark.parametrize(("changes", "reason"), [
    ({"system": "New opening"}, None),
    ({"tools": [attached()]}, "tools_changed"),
    ({"model": "different-model"}, None),
    ({"extra_body": {"mcp_servers": [{"type": "url", "url": "https://tools.example/mcp", "name": "lookup"}]}},
     "extra_body_changed"),
    ({"extra_body": {"provider_option": True}}, "extra_body_changed"),
])
def test_derive_with_thinking(changes, reason):
    driver, requests = an_driver(answer(blocks=[THINKING, TEXT]), answer(), answer(), system="Opening")
    with driver:
        turn(driver, p.Prompt(messages=[user("First")]))
        config = replace(driver.component.config, **changes)
        with driver.restored(driver.capture(), config=config) as derived:
            turn(derived, p.Prompt(messages=[user("Second")]), at=2)
            extras = {"system": [text("Opening")], "model": config.model, **config.extra_body}
            if config.tools:
                extras["tools"] = [tool_wire(config.tools[0].tool.name)]
            blocks = (TEXT,) if reason else (THINKING, TEXT)
            assert request(requests) == body(
                row("user", text("First")), row("assistant", *blocks), row("user", text("Second")), **extras,
            )
            assert derived.evidence[-1].get("thinking_omitted") == (
                {"count": 1, "reason": reason} if reason else None
            )
            if "system" in changes:
                turn(derived, p.Prompt(messages=[user("Start again")], reset=True), at=3)
                assert request(requests) == body(row("user", text("Start again")), system=[text(config.system)])
                assert derived.state.history.thinking_floor == 0


def test_derive_to_refuse_rejects_retained_inline_instructions():
    driver, requests = an_driver(answer())
    with driver:
        turn(driver, p.Prompt(messages=[user("Question"), user("Update", "system")]))
        config = replace(driver.component.config, anthropic_system_messages="refuse")
        with pytest.raises(sdk.AuthorError, match="history_incompatible: system_position"):
            driver.restored(driver.capture(), config=config)
        assert len(requests) == 1


@pytest.mark.parametrize("extra_body", [{}, {"provider_option": [1]}])
def test_derive_extra_body_removal_or_json_type_change_raises_floor(extra_body):
    driver, requests = an_driver(answer(blocks=[THINKING, TEXT]), answer(),
                                 extra_body={"provider_option": [True]})
    with driver:
        turn(driver, p.Prompt(messages=[user("First")]))
        config = replace(driver.component.config, extra_body=extra_body)
        with driver.restored(driver.capture(), config=config) as restored:
            turn(restored, p.Prompt(messages=[user("Second")]), at=2)
            assert request(requests) == body(
                row("user", text("First")), row("assistant", TEXT), row("user", text("Second")), **extra_body,
            )
            assert restored.evidence[-1]["thinking_omitted"] == {"count": 1, "reason": "extra_body_changed"}


def test_derive_reordered_extra_body_keeps_thinking():
    previous = an_config(extra_body={"provider_option": {"first": True, "second": 1}})
    config = replace(previous, extra_body={"provider_option": {"second": 1, "first": True}})
    entry = Entry(user(TEXT["text"], "assistant"), api=API, raw=[THINKING, TEXT])
    state = State(history=History(entries=[entry]))
    # The SDK canonicalizes JSON at its boundary. Call the restore hook with both key orders.
    restored = Agent().restore(SimpleNamespace(network_bindings={}), config, state, previous=previous)
    entries, omitted = restored.history.request_entries(config)
    assert entries[0].raw == [THINKING, TEXT]
    assert omitted == 0


def test_derive_during_an_open_tool_loop():
    driver, requests = an_driver(answer("tool_use", blocks=[THINKING, CALL]), answer(), tools=[attached("lookup")])
    with driver:
        turn(driver, p.Prompt(messages=[user("Find it")]))
        updated = replace(driver.component.config, tools=[attached("lookup"), attached("audit")])
        with driver.restored(driver.capture(), config=updated) as derived:
            send_result(derived, CALL["id"])
            assert request(requests) == body(
                row("user", text("Find it")), row("assistant", CALL),
                row("user", {"type": "tool_result", "tool_use_id": CALL["id"], "is_error": False,
                             "content": [text("Local result.")]}),
                tools=[tool_wire(), tool_wire("audit")],
            )
            assert derived.evidence[-1]["thinking_omitted"] == {"count": 1, "reason": "tools_changed"}


def test_api_switch_sets_floor_and_only_new_anthropic_thinking_returns():
    driver, requests = an_driver(answer(blocks=[REDACTED, TEXT]), answer(blocks=[THINKING, TEXT]), answer())
    with driver:
        turn(driver, p.Prompt(messages=[user("First")]))
        config = driver.component.config
        with driver.restored(driver.capture(), config=replace(config, api="chat_completions")) as switched:
            assert switched.state.history.thinking_floor == 1
            with switched.restored(switched.capture(), config=config) as restored:
                turn(restored, p.Prompt(messages=[user("Second")]), at=2)
                prefix = [row("user", text("First")), row("assistant", TEXT), row("user", text("Second"))]
                assert request(requests) == body(*prefix)
                assert restored.evidence[-1]["thinking_omitted"] == {"count": 1, "reason": "api_switch"}
                turn(restored, p.Prompt(messages=[user("Third")]), at=3)
                assert request(requests) == body(
                    *prefix, row("assistant", THINKING, TEXT), row("user", text("Third")),
                )


def test_rewritten_tool_id_raises_floor():
    driver, requests = an_driver(answer("tool_use", blocks=[THINKING, {**CALL, "id": ""}]), answer())
    with driver:
        turn(driver, p.Prompt(messages=[user("Find it")]))
        turn(driver, p.Prompt(messages=[result_message("awere_1", content=[])]), at=2)
        assert request(requests) == body(
            row("user", text("Find it")), row("assistant", {**CALL, "id": "awere_1"}),
            row("user", {"type": "tool_result", "tool_use_id": "awere_1", "is_error": False}),
        )
        assert driver.evidence[-1]["thinking_omitted"] == {"count": 1, "reason": "id_rewrite"}


def test_skip_rollback_of_kept_tool_result_raises_floor(waits):
    bad = sdk.Fetched(400, (), b'{"error":{"message":"Request rejected"}}')
    driver, requests = an_driver(answer("tool_use", blocks=[THINKING, CALL]), bad, answer(),
                                 retry=Retry(waits=["1"]), on_failure="skip")
    with driver:
        turn(driver, p.Prompt(messages=[user("Find it")]))
        turn(driver, p.Prompt(messages=[result_message(content=[p.PartText(text="Original result")])]), at=2)
        assert request(requests) == body(
            row("user", text("Find it")), row("assistant", THINKING, CALL),
            row("user", {"type": "tool_result", "tool_use_id": CALL["id"], "is_error": False,
                         "content": [text("Original result")]}),
        )
        assert output(driver).finish == "failed"
        assert waits == []
        turn(driver, p.Prompt(messages=[user("Try again")]), at=3)
        assert request(requests) == body(
            row("user", text("Find it")), row("assistant", CALL),
            row("user", {"type": "tool_result", "tool_use_id": CALL["id"], "is_error": False,
                         "content": [text("[omitted after a provider failure]")]}, text("Try again")),
        )
        assert driver.evidence[-1]["thinking_omitted"] == {"count": 1, "reason": "rollback"}


@pytest.mark.parametrize("anthropic", [False, True])
def test_trim_hysteresis(anthropic):
    speech = [letter * 760 for letter in "abc"]
    reply = answer(blocks=[THINKING, TEXT]) if anthropic else chat_answer(text=TEXT["text"])
    factory = an_driver if anthropic else driver_for
    driver, requests = factory(*([reply] * 4), max_context_tokens=2048, max_output_tokens=1024)
    with driver:
        for index, value in enumerate(speech, 1):
            turn(driver, p.Prompt(messages=[user(value)]), at=index)
        latest = "d" * 2480
        turn(driver, p.Prompt(messages=[user(latest)]), at=4)
        if anthropic:
            assert request(requests) == body(row("user", text(latest)))
            assert driver.state.history.thinking_floor == 0
        else:
            assert request(requests) == {
                "model": "example-model", "messages": [{"role": "user", "content": latest}],
                "max_completion_tokens": 1024, "stream": False,
            }
        assert output(driver).meta["trimmed_turns"] == 3


def test_trim_floor_covers_retained_exchange():
    first, kept = "a" * 1480, "b" * 1080
    reply = answer(blocks=[THINKING, TEXT])
    driver, requests = an_driver(reply, reply, answer(), max_context_tokens=2048)
    with driver:
        turn(driver, p.Prompt(messages=[user(first)]))
        turn(driver, p.Prompt(messages=[user(kept)]), at=2)
        newest = "c" * 1480
        turn(driver, p.Prompt(messages=[user(newest)]), at=3)
        assert request(requests) == body(row("user", text(kept)), row("assistant", TEXT), row("user", text(newest)))
        assert driver.evidence[-1]["thinking_omitted"] == {"count": 1, "reason": "trim"}


def test_image_hysteresis_is_persistent_and_raises_floor():
    picture = sdk.Object(b"png", "image/png")
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "cG5n"}}
    note = text(f"[image omitted: image/png, 3 bytes, {picture.digest}]")
    prompt = p.Prompt(messages=[p.Message(role="user", content=[p.PartImage(data=picture)])])
    reply = answer(blocks=[THINKING, TEXT])
    driver, requests = an_driver(*([reply] * 4), max_images_resent=2, max_context_tokens=32000)
    with driver:
        for index in range(1, 4):
            turn(driver, prompt, at=index)
        prefix = [row("user", note), row("assistant", TEXT), row("user", note), row("assistant", TEXT),
                  row("user", image)]
        assert request(requests) == body(*prefix)
        assert driver.evidence[-1]["thinking_omitted"] == {"count": 2, "reason": "image_note"}
        config = replace(driver.component.config, max_images_resent=4)
        with driver.restored(driver.capture(), config=config) as restored:
            turn(restored, prompt, at=4)
            assert request(requests) == body(*prefix, row("assistant", THINKING, TEXT), row("user", image))
            assert output(restored).meta["trimmed_images"] == 0


def test_odd_image_limit_keeps_the_newest_half_rounded_up():
    images = [p.PartLink(url=f"https://assets.example/{index}.png", kind="image") for index in range(4)]
    driver, requests = an_driver(answer(), answer(), max_images_resent=3, max_context_tokens=32000, allow_links=True)
    with driver:
        turn(driver, p.Prompt(messages=[p.Message(role="user", content=images[:3])]))
        turn(driver, p.Prompt(messages=[p.Message(role="user", content=images[3:])]), at=2)
        blocks = request(requests)["messages"]
        note = text("[image omitted: linked image]")
        assert blocks[0] == row("user", note, note, {"type": "image", "source": {"type": "url", "url": images[2].url}})
        assert blocks[-1] == row("user", {"type": "image", "source": {"type": "url", "url": images[3].url}})
        assert output(driver).meta["trimmed_images"] == 2


def test_all_new_prompt_images_are_sent_before_any_can_be_replaced():
    images = [p.PartLink(url=f"https://assets.example/{index}.png", kind="image") for index in range(3)]
    driver, requests = an_driver(answer(), answer(), max_images_resent=1, allow_links=True)
    with driver:
        turn(driver, p.Prompt(messages=[p.Message(role="user", content=images)]))
        assert [block["source"]["url"] for block in request(requests)["messages"][0]["content"]] == [
            image.url for image in images
        ]
        assert output(driver).meta["trimmed_images"] == 0
        with driver.restored(driver.capture()) as restored:
            turn(restored, p.Prompt(messages=[user("Compare them")]), at=2)
            note = text("[image omitted: linked image]")
            assert request(requests)["messages"][0] == row(
                "user", note, note, {"type": "image", "source": {"type": "url", "url": images[-1].url}},
            )
            assert output(restored).meta["trimmed_images"] == 2


@pytest.mark.parametrize("limit", [0, 1])
def test_all_new_tool_round_images_are_sent_with_open_tool_loop(limit):
    picture = sdk.Object(b"png", "image/png")
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "cG5n"}}
    driver, requests = an_driver(answer("tool_use", blocks=[THINKING, CALL]), answer(),
                                 tools=[attached()], max_images_resent=limit)
    with driver:
        turn(driver, p.Prompt(messages=[p.Message(role="user", content=[p.PartImage(data=picture)])]))
        result = t.ToolResult(call_id=CALL["id"], content=[t.PartImage(data=picture), t.PartImage(data=picture)])
        driver.inject(Agent.tool_result, result, at=2, sender="local-tool")
        driver.run_until(2)
        assert request(requests) == body(
            row("user", text(f"[image omitted: image/png, 3 bytes, {picture.digest}]")), row("assistant", CALL),
            row("user", {"type": "tool_result", "tool_use_id": CALL["id"], "is_error": False,
                         "content": [image, image]}),
            tools=[tool_wire()],
        )
        assert output(driver).meta["trimmed_images"] == 1
        assert driver.evidence[-1]["thinking_omitted"] == {"count": 1, "reason": "image_note"}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("reasoning", [None, Reasoning(effort="high")])
def test_drop_block_beta_and_transformations(reasoning, stream):
    beta = "thinking-binding-controls-2026-08-01"
    transforms = [{"type": "thinking_dropped", "reason": "prefix_binding_mismatch"}]
    if stream:
        reply = response_stream("end_turn", [TEXT], stop_extra={"input_transformations": transforms})
    else:
        original = answer()
        reply = sdk.Fetched(200, (), json.dumps({**json.loads(original.body), "input_transformations": transforms}).encode())
    driver, requests = an_driver(reply, reasoning=reasoning, stream=stream,
                                 anthropic_beta=["test-beta"], anthropic_drop_mismatched_thinking=True)
    with driver:
        turn(driver, p.Prompt(messages=[user("Question")]))
        extra = {} if reasoning is None else {
            "thinking": {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}},
            "output_config": {"effort": "high"},
        }
        assert request(requests) == body(row("user", text("Question")), stream=stream, **extra)
        assert dict(requests[-1].headers)["anthropic-beta"] == ("test-beta" if reasoning is None else f"test-beta,{beta}")
        assert driver.evidence[-1].get("input_transformations") == (transforms if reasoning else None)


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


@pytest.mark.parametrize("value", ["0.09", "1", "0.7/1"])
def test_trim_to_validation(value):
    with pytest.raises((sdk.Invalid, sdk.SchemaError)):
        Agent().check_config(an_config(trim_to=value))


@pytest.mark.parametrize("version", [None, "2026-10-21", "2027-01-01"])
@pytest.mark.parametrize(("setting", "pointer"), [
    ({"temperature": 0.0}, "/temperature"), ({"top_p": 1.0}, "/top_p"),
    ({"extra_body": {"top_k": 1}}, "/extra_body/top_k"),
])
def test_version_rejects_sampling_parameters(version, setting, pointer):
    with pytest.raises(sdk.Invalid, match="unsupported_for_version") as error:
        Agent().check_config(an_config(anthropic_version=version, **setting))
    assert error.value.pointer == pointer


def test_older_anthropic_version_sends_sampling_parameters():
    driver, requests = an_driver(answer(), anthropic_version="2023-06-01", temperature=0.25, top_p=0.8,
                                 extra_body={"top_k": 3})
    with driver:
        turn(driver, p.Prompt(messages=[user("Question")]))
        assert request(requests) == body(row("user", text("Question")), temperature=0.25, top_p=0.8, top_k=3)
        assert dict(requests[-1].headers)["anthropic-version"] == "2023-06-01"


@pytest.mark.parametrize("forced", [p.ToolChoiceRequired(), p.ToolChoiceTool(name="lookup")])
@pytest.mark.parametrize("reasoning", [None, Reasoning(effort="low")])
def test_provider_rejection_of_forced_choice_is_not_retried(forced, reasoning, waits):
    bad = sdk.Fetched(400, (), b'{"error":{"message":"Model rejected this request"}}')
    driver, requests = an_driver(bad, model="claude-opus-5-6", reasoning=reasoning,
                                 retry=Retry(waits=["1"]), on_failure="skip")
    with driver:
        turn(driver, p.Prompt(messages=[user("Question")], tools=[tool("lookup")], tool_choice=forced))
        choice = {"type": "any"} if isinstance(forced, p.ToolChoiceRequired) else {"type": "tool", "name": "lookup"}
        extra = {} if reasoning is None else {"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}}
        assert request(requests) == body(row("user", text("Question")), tools=[tool_wire()], tool_choice=choice,
                                         model="claude-opus-5-6", **extra)
        assert output(driver).finish == "failed"
        assert len(requests) == 1 and waits == []


@pytest.mark.parametrize(("choice", "wire_choice"), [
    (p.ToolChoiceRequired(), {"type": "any"}),
    (p.ToolChoiceTool(name="lookup"), {"type": "tool", "name": "lookup"}),
])
@pytest.mark.parametrize("reasoning", [Reasoning(), Reasoning(effort="low")])
def test_forced_choice_is_sent_with_nonmanual_reasoning(choice, wire_choice, reasoning):
    driver, requests = an_driver(answer(), reasoning=reasoning)
    with driver:
        turn(driver, p.Prompt(messages=[user("Question")], tools=[tool("lookup")], tool_choice=choice))
        extra = {} if reasoning.effort is None else {
            "thinking": {"type": "adaptive"}, "output_config": {"effort": reasoning.effort},
        }
        assert request(requests) == body(row("user", text("Question")), tools=[tool_wire()],
                                         tool_choice=wire_choice, **extra)


@pytest.mark.parametrize("strict", [False, True])
def test_anthropic_strict_tool_definition(strict):
    driver, requests = an_driver(answer())
    with driver:
        turn(driver, p.Prompt(messages=[user("Question")], tools=[replace(tool("lookup"), strict=strict)]))
        assert request(requests) == body(row("user", text("Question")), tools=[tool_wire(strict=strict)])
        assert driver.evidence[-1]["wire_losses"] == []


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
        config = replace(driver.component.config, token_budget=None, anthropic_system_messages="refuse")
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
        config = replace(driver.component.config, anthropic_system_messages="refuse")
        with driver.restored(driver.capture(), config=config) as restored:
            assert restored.state.history.entries[1].system_folded
            turn(restored, p.Prompt(messages=[user("Second")]), at=2)
            assert request(requests) == body(row("user", text("First"), text("[system] Update"), text("Second")))


@pytest.mark.parametrize("version", ["2023-06-01", "2026-10-21", "2027-01-01"])
def test_direct_assistant_document_is_refused_when_replayed(version):
    document = {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "The label."}}
    driver, requests = an_driver(answer(blocks=[TEXT, document]), answer(), anthropic_version=version)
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
    driver, requests = an_driver(answer("refusal", blocks=[]), answer(), anthropic_version=version)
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
    driver, requests = an_driver(answer(), answer(), anthropic_version="2026-10-21")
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


def test_trim_removes_folded_instruction_with_preceding_user():
    driver, requests = an_driver(answer("refusal", blocks=[]), answer(), max_context_tokens=2048)
    with driver:
        turn(driver, p.Prompt(messages=[user("a" * 2048), user("Old instructions", "system")]))
        assert driver.state.history.entries[1].system_folded
        turn(driver, p.Prompt(messages=[user("b" * 2304)]), at=2)
        assert output(driver).meta["trimmed_turns"] == 1
        assert request(requests) == body(row("user", text("b" * 2304)))


def test_trim_removes_inline_system_with_preceding_user():
    reply = answer(blocks=[THINKING, TEXT])
    driver, requests = an_driver(reply, reply, answer(), max_context_tokens=2048)
    with driver:
        turn(driver, p.Prompt(messages=[user("a" * 1480), user("Old instructions", "system")]))
        turn(driver, p.Prompt(messages=[user("b" * 1080), user("Current instructions", "system")]), at=2)
        turn(driver, p.Prompt(messages=[user("c" * 1480)]), at=3)
        assert request(requests) == body(
            row("user", text("b" * 1080)), row("system", text("Current instructions")), row("assistant", TEXT),
            row("user", text("c" * 1480)),
        )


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


def test_thinking_after_schema_rejected_call_is_omitted():
    driver, requests = an_driver(answer("schema_enforcement_failed", blocks=[CALL, THINKING, TEXT]), answer())
    with driver:
        turn(driver, p.Prompt(messages=[user("First")]))
        turn(driver, p.Prompt(messages=[user("Second")]), at=2)
        assert request(requests) == body(row("user", text("First")), row("assistant", TEXT), row("user", text("Second")))
        assert driver.evidence[-1]["thinking_omitted"] == {"count": 1, "reason": "rollback"}


def test_drop_block_keeps_the_local_thinking_floor():
    driver, requests = an_driver(
        answer(blocks=[THINKING, REDACTED, TEXT]), answer(),
        reasoning=Reasoning(effort="high"), anthropic_drop_mismatched_thinking=True,
    )
    with driver:
        turn(driver, p.Prompt(messages=[user("First")]))
        turn(driver, p.Prompt(messages=[user("Second")], tools=[tool("lookup")]), at=2)
        assert request(requests) == body(
            row("user", text("First")), row("assistant", TEXT), row("user", text("Second")),
            tools=[tool_wire()], output_config={"effort": "high"},
            thinking={"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}},
        )
        assert driver.evidence[-1]["thinking_omitted"] == {"count": 2, "reason": "tools_changed"}
