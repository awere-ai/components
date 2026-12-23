"""Model and API derives, including retained history and queued Prompts."""

import json
import os
import subprocess
from dataclasses import replace

import awere_sdk as sdk
import pytest

from awere_ai_llm_agent.agent import Agent
from awere_ai_llm_agent.schemas import AnthropicMessages, ChatCompletions, Config, Reasoning
from dialect_support import (
    ANTHROPIC,
    APIS,
    CHAT,
    answer_for,
    assert_pairing,
    begin_calls,
    calls_reply,
    few_shot,
    follow_up,
    options,
    request_at,
)
from test_agent import (
    FIXTURES,
    answer as chat_answer,
    attached,
    bind_open,
    config,
    driver_for,
    output,
    p,
    send_result,
    t,
    tool,
    turn,
    user,
)
from test_anthropic import CALL, REDACTED, TEXT, THINKING, answer as anthropic_answer
from test_debug import _command, _project


@pytest.fixture(scope="module")
def dialect_checkpoint(tmp_path_factory):
    root = tmp_path_factory.mktemp("dialect-derive")
    env = os.environ.copy()
    env.pop("AWERE_NETWORK_BINDINGS", None)
    env["XDG_CACHE_HOME"] = str(root / "cache")
    env["TMPDIR"] = str(root)

    def run(*args, directory=root):
        return _command(directory, env, *args)

    schemas, release = _project(root, run)
    experiment = root / "experiment"
    run("awere", "init", str(experiment))
    run("awere", "install", str(schemas), directory=experiment)
    run("awere", "install", str(release), directory=experiment)
    agent = "awere-ai.llm-agent.agent"
    spec = {
        "format": "awere.run-spec", "version": 1,
        "components": {agent: "0.1.0"},
        "instances": {"agent": {
            "component": agent,
            "config": config(api=ANTHROPIC, max_output_tokens=1024, anthropic_messages={"beta": ["test"]}).to_json(),
        }},
        "connections": [],
        "options": {"seed": 3, "isolation": "debug", "end": {"logical_end": "2"}, "checkpoints": ["1"]},
    }
    (experiment / "original.json").write_text(json.dumps(spec))
    assert "succeeded" in run("awere", "run", "original.json", directory=experiment)
    checkpoints = json.loads(run("awere", "read", "checkpoints", "original", "--json",
                                 directory=experiment))["checkpoints"]
    checkpoint, = checkpoints
    return experiment, checkpoint["name"], env


@pytest.mark.slow
@pytest.mark.parametrize(("name", "settings"), [
    ("merge", {"set": {"api": CHAT, "path": "/v1/chat/completions", "chat_completions": {"seed": 7}}}),
    ("replace", {"config": config(api=CHAT, model="replacement", chat_completions={"seed": 7}).to_json()}),
    ("retained", {"set": {"api": CHAT}}),
])
def test_derive_switches_dialect_config(dialect_checkpoint, name, settings):
    experiment, checkpoint, env = dialect_checkpoint
    change = experiment / f"{name}.json"
    change.write_text(json.dumps({
        "format": "awere.change-set", "version": 1,
        "changes": [{"kind": "set_config", "instance": "agent", **settings}],
    }))
    result = _command(experiment, env, "awere", "derive", "original", checkpoint,
                      "--changes", change.name, "--name", name)
    assert "succeeded" in result


@pytest.mark.slow
def test_plan_rejects_malformed_nonselected_dialect(dialect_checkpoint):
    experiment, _, env = dialect_checkpoint
    spec = json.loads((experiment / "original.json").read_text())
    spec["instances"]["agent"]["config"][CHAT] = {"seed": "1"}
    invalid = experiment / "malformed-dialect.json"
    invalid.write_text(json.dumps(spec))
    result = subprocess.run(
        ["awere", "run", invalid.name, "--plan"],
        cwd=experiment, env=env, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=90,
    )
    assert result.returncode != 0, result.stdout
    assert "/chat_completions/seed" in result.stdout
    assert "expected an integer, got a string" in result.stdout


def assert_derive_evidence(driver, old_api, new_api, old_model, new_model, dropped):
    assert [entry for entry in driver.evidence if entry["event"] == "derive"] == [{
        "event": "derive", "old_api": old_api, "new_api": new_api,
        "old_model": old_model, "new_model": new_model,
    }]
    assert [entry["count"] for entry in driver.evidence if entry["event"] == "reasoning_dropped"] == (
        [dropped] if dropped else []
    )


def test_chat_model_derive_drops_foreign_reasoning():
    driver, requests = driver_for(calls_reply(CHAT, "call-1", reasoning=True), answer_for(CHAT))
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
    driver, requests = driver_for(answer_for(CHAT))
    with driver:
        assistant = p.Message(role="assistant", content=[
            p.PartText(text="Example answer."), p.PartReasoning(text="Example reasoning."),
        ])
        turn(driver, p.Prompt(messages=[user("Example question."), assistant, user("New question.")]))
        assert request_at(requests)["messages"][1] == {"role": "assistant", "content": "Example answer."}
        assert [event["count"] for event in driver.evidence if event["event"] == "reasoning_dropped"] == [1]


def test_derive_chat_token_field_updates_next_request():
    driver, requests = driver_for(chat_answer(), chat_answer(), max_output_tokens=1024)
    with driver:
        turn(driver, p.Prompt(messages=[user("First")]))
        assert request_at(requests)["max_completion_tokens"] == 1024
        previous = driver.component.config
        floor = driver.state.history.thinking_floor
        changed = replace(previous, chat_completions=ChatCompletions(token_field="max_tokens"))
        with driver.restored(driver.capture(), config=changed) as derived:
            turn(derived, p.Prompt(messages=[user("Second")]), at=2)
            assert derived.state.history.thinking_floor == floor == 0
            assert request_at(requests) == {
                "model": "example-model", "stream": False, "max_tokens": 1024,
                "messages": [
                    {"role": "user", "content": "First"},
                    {"role": "assistant", "content": "Four."},
                    {"role": "user", "content": "Second"},
                ],
            }


def test_anthropic_model_derive_preserves_thinking_in_attached_tool_loop():
    call = dict(CALL, id="call-1")
    blocks = [THINKING, REDACTED, call]
    driver, requests = driver_for(
        anthropic_answer("tool_use", blocks=blocks), answer_for(ANTHROPIC),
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
                                  calls_reply(ANTHROPIC, "call-2", reasoning=True), answer_for(CHAT))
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
    anthropic |= {"model": "claude", "max_context_tokens": 16384, "output_reserve": 8192}
    anthropic["anthropic_messages"].update(beta=["test-beta"], cache={"auto": True})
    openai |= {"model": "openai", "max_context_tokens": 16384, "output_reserve": 2048}
    driver, requests = driver_for(
        anthropic_answer(blocks=[THINKING, TEXT]), answer_for(CHAT), answer_for(ANTHROPIC), **anthropic,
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
                assert messages.component.config.anthropic_settings.beta == ["test-beta"]
                assert messages.component.config.anthropic_settings.version == anthropic["anthropic_messages"]["version"]
                assert messages.component.config.output_reserve == 8192


def test_api_round_trip_converts_cited_assistant_reply_to_neutral_text():
    cited = {**TEXT, "citations": [{"type": "search_result_location", "cited_text": "The label."}]}
    document = {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "The label."}}
    driver, requests = driver_for(anthropic_answer(blocks=[cited, document]), answer_for(ANTHROPIC),
                                  anthropic_messages={"version": "2023-06-01"}, **options(ANTHROPIC))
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
        calls_reply(CHAT, first, "awere_1"), calls_reply(CHAT, second), answer_for(ANTHROPIC), answer_for(ANTHROPIC),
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
    driver, requests = driver_for(calls_reply(CHAT, call_id), answer_for(ANTHROPIC), tools=[attached()])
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
        calls_reply(CHAT, pending_id), answer_for(ANTHROPIC), answer_for(ANTHROPIC), tools=[attached()],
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
        calls_reply(CHAT, original), answer_for(ANTHROPIC), calls_reply(CHAT, "pending"),
        answer_for(ANTHROPIC), answer_for(ANTHROPIC), tools=[attached()],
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
        calls_reply(CHAT, "pending"), answer_for(ANTHROPIC), answer_for(ANTHROPIC), tools=[attached()],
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
    driver, requests = driver_for(answer_for(source), answer_for(source), allow_links=True, **options(source))
    with driver:
        turn(driver)
        turn(driver, p.Prompt(messages=[message, user("Continue.")]), at=2)
        destination = ANTHROPIC if source == CHAT else CHAT
        target = config(**options(destination), allow_links=True)
        with pytest.raises(sdk.AuthorError, match=f"history_incompatible: {code}"):
            driver.restored(driver.capture(), config=target)
        assert len(requests) == 2


def test_api_derive_refuses_instructions_after_omitted_assistant():
    driver, requests = driver_for(chat_answer(text=None, finish="content_filter"), answer_for(CHAT))
    with driver:
        # A Chat request can have no messages. Its empty assistant entry still precedes the later instruction.
        turn(driver, p.Prompt())
        turn(driver, p.Prompt(messages=[user("Later instructions.", "system"), user("Continue.")]), at=2)
        with pytest.raises(sdk.AuthorError, match="history_incompatible: system_position"):
            driver.restored(driver.capture(), config=config(**options(ANTHROPIC)))
        assert len(requests) == 2


@pytest.mark.parametrize("settings", [None, AnthropicMessages(system_messages="inline")], ids=["omitted", "explicit"])
def test_derive_to_refuse_rejects_retained_inline_instructions(settings):
    driver, requests = driver_for(anthropic_answer(), **options(ANTHROPIC), anthropic_messages=settings)
    with driver:
        turn(driver, p.Prompt(messages=[user("Question"), user("Update", "system")]))
        changed = replace(driver.component.config, anthropic_messages=AnthropicMessages(system_messages="refuse"))
        with pytest.raises(sdk.AuthorError, match="history_incompatible: system_position"):
            driver.restored(driver.capture(), config=changed)
        assert len(requests) == 1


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
    reply = calls_reply(ANTHROPIC, "call-1") if active else answer_for(ANTHROPIC)
    driver, requests = driver_for(reply, tools=[attached()], **options(ANTHROPIC))
    with driver:
        turn(driver, p.Prompt(messages=[user("Continue.")], tools=[tool("t" * 100)]))
        with pytest.raises(sdk.AuthorError, match="history_incompatible: invalid_tool_name"):
            driver.restored(driver.capture(), config=config(tools=[attached()]))
        assert len(requests) == 1


@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("active", [False, True])
def test_derive_refuses_attached_tool_name_already_in_environment(api, active):
    reply = calls_reply(api, "call-1") if active else answer_for(api)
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
        incompatible = ({"anthropic_messages": {"version": "20261021"}} if destination == ANTHROPIC
                        else {"reasoning": Reasoning(budget_tokens=1024)})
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
def test_both_dialect_objects_send_same_request(api):
    settings = {
        ANTHROPIC: {"version": "2023-06-01", "beta": ["test-beta"], "cache": {"auto": True}},
        CHAT: {"token_field": "max_tokens", "seed": 7},
    }
    common = {"api": api, "max_output_tokens": 1024}
    selected, selected_requests = driver_for(answer_for(api), **common, **{api: settings[api]})
    both, both_requests = driver_for(answer_for(api), **common, **settings)
    with selected:
        turn(selected)
    with both:
        turn(both)
    assert len(both_requests) == len(selected_requests) == 1
    assert both_requests[0] == selected_requests[0]


@pytest.mark.parametrize(("api", "settings", "changed_selected"), [
    pytest.param(ANTHROPIC, {"anthropic_messages": {}}, {"beta": ["test-beta"]}, id="messages-empty-object"),
    pytest.param(ANTHROPIC, {"anthropic_messages": {
        "version": "2026-10-21", "beta": [], "system_messages": "inline", "drop_mismatched_thinking": False,
    }}, {"beta": ["test-beta"]}, id="messages-explicit-defaults"),
    pytest.param(CHAT, {"chat_completions": {}}, {"seed": 7}, id="chat-empty-object"),
    pytest.param(CHAT, {"chat_completions": {
        "token_field": "max_completion_tokens", "stream_usage": True, "tool_images": "follow_up_user",
    }}, {"seed": 7}, id="chat-explicit-defaults"),
    pytest.param(ANTHROPIC, {"chat_completions": {"seed": 7}}, {"beta": ["test-beta"]}, id="messages-ignores-chat"),
    pytest.param(CHAT, {"anthropic_messages": {"version": "ignored", "system_messages": "refuse"}}, {"seed": 7},
                 id="chat-ignores-messages"),
])
def test_restore_equivalent_dialect_settings_with_pending_attached_call(api, settings, changed_selected):
    driver, requests = driver_for(calls_reply(api, "pending"), tools=[attached()], **options(api))
    with driver:
        turn(driver)
        pending, = driver.state.active.pending
        # Capture a call whose saved dispatch target would fail the changed-config check.
        pending.instance = "previous-tool"
        snapshot = driver.capture()
        previous = driver.component.config.to_json()
        changed = Config.from_json(previous | settings)
        with driver.restored(snapshot, config=changed) as restored:
            assert restored.state.active.pending == [pending]
            assert restored.state.history.thinking_floor == driver.state.history.thinking_floor
            assert restored.state.derive_evidence == driver.state.derive_evidence
        with pytest.raises(sdk.AuthorError, match="tool_pending"):
            driver.restored(snapshot, config=Config.from_json(previous | {api: changed_selected}))
        assert len(requests) == 1
