"""Call ID allocation, replay and uniqueness across exchanges."""

import awere_sdk as sdk
import pytest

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
from test_agent import answer as chat_answer, bind_open, driver_for, fixture, output, p, turn, user
from test_anthropic import result_message


@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("stream", [False, True])
def test_fills_call_ids_within_and_across_replies_after_restore(api, stream):
    first = calls_reply(api, "same", "same", None, "", "awere_1", stream=stream)
    second = calls_reply(api, "same", None, stream=stream)
    final = (fixture("own/anthropic/final.sse" if api == ANTHROPIC else "own/usage-only.sse")
             if stream else answer_for(api))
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
    driver, requests = driver_for(reply, answer_for(CHAT))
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
    driver, requests = driver_for(calls_reply(api, call_id), answer_for(api), answer_for(api), **options(api))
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
    driver, requests = driver_for(calls_reply(api, call_id), answer_for(api), **options(api))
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
    driver, requests = driver_for(answer_for(api), answer_for(api), **options(api))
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
    driver, requests = driver_for(answer_for(api), **options(api))
    with driver:
        call = p.Message(role="assistant", content=[p.PartToolCall(id="repeat", name="lookup", arguments={})])
        result = result_message("repeat", content=[p.PartText(text="Found it.")])
        messages = [user("First."), call, result, user("Second."), call, result, user("Continue.")]
        with pytest.raises(sdk.Fail) as error:
            turn(driver, p.Prompt(messages=messages))
        assert error.value.code == "call_id_reused"
        assert requests == []
