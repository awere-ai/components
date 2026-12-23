"""Anthropic thinking preservation, replay boundaries and budget rules."""

import json
from dataclasses import replace
from types import SimpleNamespace

import awere_sdk as sdk
import pytest

from awere_ai_llm_agent.agent import Agent, State
from awere_ai_llm_agent.history import Entry, History
from awere_ai_llm_agent.schemas import AnthropicMessages, Reasoning, Retry
from awere_ai_llm_agent.wire.anthropic_messages import API
from dialect_support import body, request, response_stream, row, text, tool_wire
from test_agent import attached, bind_open, output, p, send_result, tool, turn, user, waits
from test_anthropic import CALL, REDACTED, TEXT, THINKING, an_config, an_driver, answer, result_message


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


@pytest.mark.parametrize(("setting", "value", "header_changes", "body_changes"), [
    pytest.param("beta", ["first-beta", "second-beta"], {"anthropic-beta": "first-beta,second-beta"}, {}, id="beta"),
    pytest.param("cache", {"auto": True, "ttl": "1h"}, {},
                 {"cache_control": {"type": "ephemeral", "ttl": "1h"}}, id="cache"),
    pytest.param("version", "2023-06-01", {"anthropic-version": "2023-06-01"}, {}, id="version"),
    pytest.param("drop_mismatched_thinking", True, {"anthropic-beta": "thinking-binding-controls-2026-08-01"},
                 {"thinking": {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}}},
                 id="drop-mismatched-thinking"),
])
def test_derive_anthropic_setting_updates_next_request_and_keeps_thinking(setting, value, header_changes, body_changes):
    driver, requests = an_driver(answer(blocks=[THINKING, TEXT]), answer(), reasoning=Reasoning(effort="high"))
    with driver:
        turn(driver, p.Prompt(messages=[user("First")]))
        previous_headers = dict(requests[0].headers)
        floor = driver.state.history.thinking_floor
        changed = replace(driver.component.config, anthropic_messages=AnthropicMessages.from_json({setting: value}))
        with driver.restored(driver.capture(), config=changed) as derived:
            turn(derived, p.Prompt(messages=[user("Second")]), at=2)
            assert derived.state.history.thinking_floor == floor == 0
            assert "thinking_omitted" not in derived.evidence[-1]
            assert dict(requests[-1].headers) == previous_headers | header_changes
            extras = {"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}}
            assert request(requests) == body(
                row("user", text("First")), row("assistant", THINKING, TEXT), row("user", text("Second")),
                **(extras | body_changes),
            )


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
                                 anthropic_messages={"beta": ["test-beta"], "drop_mismatched_thinking": True})
    with driver:
        turn(driver, p.Prompt(messages=[user("Question")]))
        extra = {} if reasoning is None else {
            "thinking": {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}},
            "output_config": {"effort": "high"},
        }
        assert request(requests) == body(row("user", text("Question")), stream=stream, **extra)
        assert dict(requests[-1].headers)["anthropic-beta"] == ("test-beta" if reasoning is None else f"test-beta,{beta}")
        assert driver.evidence[-1].get("input_transformations") == (transforms if reasoning else None)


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
        reasoning=Reasoning(effort="high"), anthropic_messages={"drop_mismatched_thinking": True},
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
