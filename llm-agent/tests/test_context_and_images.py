"""Context limits, trimming and image retention."""

import json
from dataclasses import replace
from fractions import Fraction

import awere_sdk as sdk
import pytest

from awere_ai_llm_agent.agent import Agent
from awere_ai_llm_agent.retry import schedule
from awere_ai_llm_agent.schemas import Retry
from dialect_support import (
    ANTHROPIC,
    APIS,
    CHAT,
    answer_for,
    body,
    calls_reply,
    options,
    request,
    request_at,
    row,
    text,
    tool_wire,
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
    t,
    turn,
    user,
)
from test_anthropic import CALL, TEXT, THINKING, an_config, an_driver, answer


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


@pytest.mark.parametrize("value", ["0.09", "1", "0.7/1"])
def test_trim_to_validation(value):
    with pytest.raises((sdk.Invalid, sdk.SchemaError)):
        Agent().check_config(an_config(trim_to=value))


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
    driver, requests = driver_for(answer_for(api), **options(api))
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
    driver, requests = driver_for(answer_for(api), **options(api))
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
