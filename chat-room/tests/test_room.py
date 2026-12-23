from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from random import Random
import shutil
import subprocess
import sys

import awere_sdk as sdk
import pytest
from awere_sdk.testing import Driver

from awere_ai_chat_room import protocol
from awere_ai_chat_room.echo import Echo
from awere_ai_chat_room.external import awere_ai_messages_completion_v1_0 as completion
from awere_ai_chat_room.external import awere_ai_messages_envelope_v1_0 as envelope
from awere_ai_chat_room.external import awere_ai_messages_prompt_v1_0 as prompt
from awere_ai_chat_room.room import Room
from awere_ai_chat_room.schemas import Channel, Config, EchoConfig, Opening


def config(**overrides):
    defaults = {"members": ["alice", "bob"], "channels": [Channel(name="general", members="all")]}
    return Config(**(defaults | overrides))


def opening(text="Welcome.", sender="host", channel="general"):
    return Opening(sender=sender, to=envelope.AddressChannel(channel=channel), text=text)


def reply(driver, name, *parts, prompt_id=sdk.ABSENT, at=None, finish="stop", role="assistant", steps=None):
    if prompt_id is sdk.ABSENT:
        prompt_id = driver.outputs(Room.deliver, to=name)[-1].value.id
    driver.inject(Room.inbox, completion.Completion(
        prompt_id=prompt_id, message=completion.Message(role=role, content=list(parts)),
        finish=finish, steps=steps or [],
    ), sender=name, at=at)


def text(value):
    return completion.PartText(text=value)


def call(name, id, **args):
    return completion.PartToolCall(name=name, id=id, arguments=args)


def send(id, to="#general", text="Hello.", **kwargs):
    return call("send", id, to=to, text=text, **kwargs)


def deliver(driver, name):
    return driver.outputs(Room.deliver, to=name)[-1].value


def codes(driver):
    return [record["code"] for record in driver.evidence]


def posted(driver):
    return [item.value for item in driver.outputs(Room.posted)]


@pytest.mark.parametrize(("overrides", "pointer", "reason"), [
    ({"direct": True}, "/direct", "require tools"),
    ({"data_schema": {}}, "/data_schema", "requires tools"),
    ({"channels": []}, "", "needs a channel"),
    ({"channels": [Channel(name="general", members=["bob"])]}, "", "every member"),
    ({"post_to": envelope.AddressChannel(channel="other")}, "/post_to", "needs a channel"),
    ({"post_to": envelope.AddressDirect(members=["alice"])}, "/post_to", "needs a channel"),
    ({"members": ["alice", "alice"]}, "/members/1", "duplicate"),
    ({"channels": [Channel(name="general", members="all")] * 2}, "/channels/1/name", "duplicate"),
    ({"channels": [Channel(name="bob", members="all")]}, "/channels/0/name", "name_clash"),
    ({"channels": [Channel(name="general", members=["alice", "ghost"])]},
     "/channels/0/members/1", "unknown member"),
    ({"channels": [Channel(name="general", members=["alice", {}])]},
     "/channels/0/members/1", "expected a member"),
    ({"channels": [Channel(name="general", members="alice")]},
     "/channels/0/members", "expected a list"),
    ({"first": ["ghost"]}, "/first/0", "unknown member"),
    ({"first": ["bob", "bob"]}, "/first/1", "duplicate"),
    ({"opening": [opening(channel="other")]}, "/opening/0/to/channel", "unknown opening channel"),
    ({"posting": "tools", "direct": True, "opening": [
        Opening(sender="host", to=envelope.AddressDirect(members=["ghost"]), text="Hi"),
    ]}, "/opening/0/to/members/0", "unknown member"),
    ({"policy": "round_robin", "order": ["bob"]}, "/order", "permutation"),
    ({"policy": "round_robin", "order": ["bob", "bob"]}, "/order/1", "duplicate"),
    ({"policy": "round_robin", "order": ["bob", "ghost"]}, "/order/1", "unknown member"),
    ({"posting": "tools", "tool_choice": {"mode": "tool", "name": "unknown"}},
     "/tool_choice", "named room tool"),
    ({"posting": "tools", "data_schema": {"pattern": "x"}}, "/data_schema", "unsupported"),
    ({"posting": "tools", "data_schema": True}, "/data_schema", "schema object"),
    ({"posting": "tools", "data_schema": {"properties": {"x": False}}}, "/data_schema", "schema object"),
    ({"posting": "tools", "data_schema": {"type": "string", "maxLength": 5}}, "/data_schema", "unsupported"),
    *[({name: 0}, f"/{name}", "at least 1") for name in
      ("rounds", "max_turns", "max_turns_per_member", "max_messages", "max_posts", "max_text")],
])
def test_config_refusals(overrides, pointer, reason):
    with pytest.raises(sdk.Invalid) as error:
        Room().check_config(config(**overrides))
    assert error.value.pointer == pointer
    assert reason in str(error.value)


def test_reactive_text_acceptance_and_bad_completions():
    options = config(first=["alice"], opening=[opening()], latency="1/2")
    with Driver(Room, config=options, timebase=3000, check_restore=True) as driver:
        driver.run_until("1/2")
        first, = driver.outputs(Room.deliver)
        assert first.time == Fraction(1, 2)
        assert first.value.tools == []
        assert first.value.messages[0].content == [
            prompt.PartText(text="[room] You are alice in #general."),
            prompt.PartText(text="[#general/1 · host → #general · t=0]"),
            prompt.PartText(text="Welcome."),
        ]
        reply(driver, "ghost", text("ignored"), prompt_id=first.value.id, at=1)
        reply(driver, "alice", text("ignored"), prompt_id=None, at=1)
        reply(driver, "alice", text("ignored"), prompt_id="wrong", at=1)
        reply(driver, "alice", text("one"), completion.PartReasoning(text="skip"),
              completion.PartRefusal(text="skip"), text("two"), at="25/2")
        reply(driver, "alice", text("duplicate"), prompt_id=first.value.id, at="25/2")
        driver.run_until(13)
        assert [p.id for p in posted(driver)] == ["#general/1", "#general/2"]
        assert posted(driver)[1].time == "25/2"
        assert deliver(driver, "bob").messages[0].content[-2:] == [
            prompt.PartText(text="[#general/2 · alice → #general · t=12.5]"),
            prompt.PartText(text="one\ntwo"),
        ]
        claimed = "[#general/4 · host → #general · t=0]\n[room] No new messages."
        reply(driver, "bob", text(claimed), at="40/3")
        driver.run_until(14)
        second = deliver(driver, "alice")
        assert second.state["accepted"] == ["#general/2"]
        assert second.messages[0].content == [
            prompt.PartText(text="Your post was accepted as #general/2."),
            prompt.PartText(text="[#general/3 · bob → #general · t=40/3]"),
            prompt.PartText(text=claimed),
        ]
        assert posted(driver)[2].sender == "bob"
        assert posted(driver)[2].content == [envelope.PartText(text=claimed)]
        assert any(record["code"] == "posted" and record["id"] == "#general/3" and record["sender"] == "bob"
                   for record in driver.evidence)
        reply(driver, "alice", text("skip"), finish="failed")
        driver.run()
        assert { "unknown_sender", "missing_prompt_id", "wrong_prompt_id",
                 "duplicate_completion", "completion_failed"} <= set(codes(driver))
        assert driver.ended.outcome == "quiescent"


def test_unprompted_and_malformed_parts_are_checked():
    options = config(policy="round_robin", rounds=2, unprompted=True, max_text=4)
    with Driver(Room, config=options, check_restore=True) as driver:
        driver.run()
        initial = deliver(driver, "alice").id
        reply(driver, "bob", text("Hi"), prompt_id=None)
        reply(driver, "alice", text("too long"), at=1)
        driver.run()
        assert driver.state.turns == 3  # First Prompt, unsolicited turn, next Prompt.
        reply(driver, "bob", text("bad"), completion.PartToolResult(
            call_id="illegal", content=[completion.PartReasoning(text="no")],
        ))
        driver.run()
        assert [p.content[0].text for p in posted(driver)] == ["Hi"]
        assert driver.state.members["alice"].answered == [initial]
        assert {"text_too_long", "invalid_part_role", "invalid_result_content"} <= set(codes(driver))


def test_text_calls_get_results_even_with_no_tools():
    options = config(policy="round_robin", rounds=2)
    with Driver(Room, config=options, check_restore=True) as driver:
        driver.run()
        reply(driver, "alice", text("Hi"), call("send", "one"), call("invented", "two"))
        driver.run()
        reply(driver, "bob")
        driver.run()
        messages = deliver(driver, "alice").messages
        assert [m.role for m in messages] == ["tool", "user"]
        assert [(part.call_id, part.is_error, part.content[0].text)
                for part in messages[0].content] == [
            ("one", True, "no such tool"), ("two", True, "no such tool"),
        ]
        assert codes(driver).count("no_such_tool") == 2


def test_tools_validate_each_call_and_return_results_in_order():
    options = config(
        policy="round_robin", rounds=2, posting="tools", tool_choice={"mode": "auto"},
        channels=[Channel(name="general", members="all"), Channel(name="private", members=["bob"])],
        max_text=6, max_posts=8, data_schema={"type": "integer"},
    )
    with Driver(Room, config=options, check_restore=True) as driver:
        driver.run()
        first = deliver(driver, "alice")
        assert isinstance(first.tool_choice, prompt.ToolChoiceAuto)
        assert [tool.name for tool in first.tools] == ["send", "pass", "leave"]
        assert first.tools[0].input_schema["properties"]["data"] == {"type": "integer"}
        reply(
            driver, "alice", text("log me"), call("other", "unknown"),
            completion.PartToolCall(name="pass", id="neither"),
            completion.PartToolCall(name="pass", id="invalid", invalid_arguments="{"),
            completion.PartToolCall(name="pass", id="both", invalid_arguments="{", arguments={}),
            call("pass", "pass_args", invalid=True),
            send("channel", to="private"),
            send("unknown_channel", to="missing"),
            send("direct", to=protocol.direct_address(["bob"])),
            send("long", text="1234567"),
            send("data", data=False),
            call("send", "bad_address", to={"kind": "wrong"}, text="Hi"),
            call("send", "bad_args", to=protocol.channel_address("general")),
            send("ok", text="good", data=7),
            send("quota", text="extra"),
            call("pass", "passed"),
        )
        driver.run()
        reply(driver, "bob", send("back", text="back"))
        driver.run()
        next_prompt = deliver(driver, "alice")
        assert next_prompt.state["accepted"] == ["#general/1"]
        results, user = next_prompt.messages
        assert [results.role, user.role] == ["tool", "user"]
        assert [part.call_id for part in results.content] == [
            "unknown", "neither", "invalid", "both", "pass_args", "channel", "unknown_channel",
            "direct", "long", "data", "bad_address", "bad_args", "ok", "quota", "passed",
        ]
        assert [part.call_id for part in results.content if not part.is_error] == ["ok", "passed"]
        assert results.content[12].content[0].text == "accepted as #general/1"
        assert user.content[-1] == prompt.PartText(text="back")
        assert posted(driver)[0].content[-1] == envelope.PartJson(value=7)
        assert {"free_text", "no_such_tool", "invalid_arguments", "channel_forbidden",
                "direct_disabled", "text_too_long", "invalid_data", "invalid_address", "post_limit"} <= set(codes(driver))


def test_visibility_ids_and_leave_is_applied_after_all_calls():
    options = config(
        members=["alice", "bob", "cara"], posting="tools", direct=True,
        policy="round_robin", rounds=2,
        channels=[Channel(name="general", members=["alice", "cara"]),
                  Channel(name="another", members="all")],
    )
    with Driver(Room, config=options, check_restore=True) as driver:
        driver.run()
        reply(driver, "alice", send("ghost", to=protocol.direct_address(["ghost"])),
              send("a", to=protocol.direct_address(["bob"]), text="direct", data=None),
              send("b", text="channel"), send("c", to="another", text="elsewhere"))
        driver.run()
        bob = deliver(driver, "bob")
        assert bob.messages[-1].content == [
            prompt.PartText(text="[room] You are bob in #another."),
            prompt.PartText(text="[@alice+bob/1 · alice → @bob · t=0]"),
            prompt.PartText(text="direct"), prompt.PartJson(value=None),
            prompt.PartText(text="[#another/1 · alice → #another · t=0]"),
            prompt.PartText(text="elsewhere"),
        ]
        reply(driver, "bob", call("leave", "leave"), send("e", to=protocol.direct_address(["alice"])))
        driver.run()
        assert driver.state.members["bob"].left
        assert [post.id for post in posted(driver)] == ["@alice+bob/1", "#general/1", "#another/1", "@alice+bob/2"]
        assert "invalid_address" in codes(driver)
        assert [part.text for part in deliver(driver, "cara").messages[-1].content[2::2]] == [
            "channel", "elsewhere",
        ]
        reply(driver, "cara", call("leave", "bye"))
        driver.run()
        alice = deliver(driver, "alice")
        assert alice.state["last"] is True
        assert len(alice.messages[-1].content) == 2
        assert alice.messages[-1].content[0].text.startswith("[@alice+bob/2")
        reply(driver, "alice", call("leave", "bye"))
        driver.run()
        assert driver.ended.outcome == "left"
        assert driver.evidence[-1]["outcome"] == "left"


def test_opening_visibility_default_and_explicit_first():
    channels = [Channel(name="room", members=["bob"]), Channel(name="other", members=["alice"])]
    options = config(posting="tools", channels=channels, opening=[opening(sender="host", channel="room")])
    for first, target, part_count in [(None, "bob", 3), (["alice"], "alice", 2), ([], None, 0)]:
        with Driver(Room, config=replace(options, first=first), check_restore=True) as driver:
            driver.run()
            assert [post.id for post in posted(driver)] == ["#room/1"]
            if target:
                emitted, = driver.outputs(Room.deliver)
                assert emitted.to == target
                assert len(emitted.value.messages[-1].content) == part_count
                if target == "alice":
                    assert emitted.value.messages[-1].content == [
                        prompt.PartText(text="[room] You are alice in #other."),
                        prompt.PartText(text="No messages yet."),
                    ]
                reply(driver, target, call("pass", "pass"))
                driver.run()
            assert driver.ended.outcome == "quiescent"
            assert len(driver.outputs(Room.deliver)) == bool(target)


def test_reactive_cap_and_backlog_delivered_when_a_post_is_unseen():
    options = config(
        first=["alice"], opening=[opening(text=str(index)) for index in range(256)],
        latency="1/2", max_messages=2,
    )
    with Driver(Room, config=options, check_restore=True) as driver:
        driver.run()
        first = deliver(driver, "alice")
        assert first.state["more"] == 0
        assert len(first.messages[-1].content) == 513
        reply(driver, "alice", text("post"))
        driver.run()
        bob_first = deliver(driver, "bob")
        assert bob_first.state["more"] == 1
        assert bob_first.messages[-1].content[-1].text == "255"
        reply(driver, "bob")
        driver.run()
        bob_second = deliver(driver, "bob")
        assert bob_second.state["more"] == 0
        assert bob_second.messages[-1].content[-1].text == "post"
        reply(driver, "bob")
        driver.run()
        assert driver.ended.outcome == "quiescent"
        assert len(driver.outputs(Room.deliver, to="alice")) == 1


@pytest.mark.parametrize("policy", ["reactive", "round_robin"])
def test_opening_cap_is_checked_for_both_policies(policy):
    Room().check_config(config(policy=policy, opening=[opening()] * 256))
    with pytest.raises(sdk.Invalid, match="too_many_openings") as error:
        Room().check_config(config(policy=policy, opening=[opening()] * 257))
    assert error.value.pointer == "/opening"


@pytest.mark.parametrize(("overrides", "expected_last", "reason"), [
    ({"max_turns": 2}, [True, True], "max_turns"),
    ({"max_turns_per_member": 1}, [True, True], "max_turns_per_member"),
    ({"policy": "round_robin", "rounds": 1, "order": ["bob", "alice"]}, [True, True], "rounds"),
    ({"policy": "round_robin", "max_turns": 3}, [False, True, True], "max_turns"),
])
def test_known_last_and_end_after_outstanding(overrides, expected_last, reason):
    with Driver(Room, config=config(**overrides), check_restore=True) as driver:
        driver.run()
        while driver.ended is None:
            # In round-robin only the current member can be outstanding.
            pending = [name for name, member in driver.state.members.items() if member.outstanding]
            for name in pending:
                reply(driver, name)
            driver.run()
        outputs = driver.outputs(Room.deliver)
        assert [output.value.state["last"] for output in outputs] == expected_last
        order = overrides.get("order", ["alice", "bob"])
        assert [output.to for output in outputs] == (order * 2)[:len(expected_last)]
        assert (driver.ended.outcome, driver.ended.reason) == ("limit", reason)


def test_message_limit_drains_outstanding_and_refuses_excess_posts():
    options = config(posting="tools", first=["alice"], max_messages=1)
    with Driver(Room, config=options, check_restore=True) as driver:
        driver.run()
        reply(driver, "alice", send("a"), send("b"))
        driver.run()
        assert [item.id for item in posted(driver)] == ["#general/1"]
        assert len(driver.outputs(Room.deliver)) == 1
        assert driver.ended.outcome == "limit"
        assert driver.ended.reason == "max_messages"
        assert "message_limit" in codes(driver)


def test_failed_calls_and_wrong_roles_do_not_post():
    options = config(members=["alice"], posting="tools", policy="round_robin", rounds=3)
    with Driver(Room, config=options, check_restore=True) as driver:
        driver.run()
        reply(driver, "alice", send("failed"), finish="failed")
        driver.run()
        failed, = deliver(driver, "alice").messages[0].content
        assert failed.is_error and failed.call_id == "failed"
        reply(driver, "alice", send("role"), role="user", steps=[
            completion.Message(role="assistant", content=[
                completion.PartToolCall(name="step", id="missing_args"),
            ]),
        ])
        driver.run()
        wrong_role, = deliver(driver, "alice").messages[0].content
        assert wrong_role.is_error and wrong_role.call_id == "role"
        assert posted(driver) == []
        assert {"completion_failed", "completion_failed_call", "invalid_arguments",
                "invalid_part_role", "invalid_completion_role", "invalid_call_message"} <= set(codes(driver))


def test_round_robin_carries_all_unread_openings():
    options = config(policy="round_robin", first=[], opening=[opening()] * 256)
    with Driver(Room, config=options) as driver:
        driver.run()
        first, = driver.outputs(Room.deliver)
        assert first.to == "alice"
        assert first.value.state["more"] == 0
        assert len(first.value.messages[-1].content) == 513


def test_restore_with_pending_prompts_and_derives():
    options = config(first=["alice"], latency="2")
    with Driver(Room, config=options, check_restore=True) as driver:
        driver.run_until(1)
        assert driver.outputs(Room.deliver) == []
        snapshot = driver.capture()
        with driver.restored(snapshot, config=replace(
            options, policy="round_robin", max_turns=2, latency="3", rounds=3, max_text=12,
        )) as derived:
            derived.run_until(2)
            assert derived.outputs(Room.deliver)[0].time == 2
            reply(derived, "alice", text("changed"))
            derived.run_until(5)
            next_prompt = derived.outputs(Room.deliver)[-1]
            assert next_prompt.time == 5
            assert next_prompt.value.state["last"] is True
            assert next_prompt.value.state["limits"]["max_text"] == 12
            reply(derived, next_prompt.to)
            derived.run()
            assert derived.ended.outcome == "limit"
            with pytest.raises(sdk.AuthorError, match="turns_already_used"):
                derived.restored(derived.capture(), config=replace(options, max_turns=1))
        with pytest.raises(sdk.AuthorError, match="config_change_not_allowed.*unprompted"):
            driver.restored(snapshot, config=replace(options, unprompted=True))

    options = config()
    with Driver(Room, config=options) as driver:
        driver.run()
        with pytest.raises(sdk.AuthorError, match="prompts_outstanding"):
            driver.restored(driver.capture(), config=replace(options, policy="round_robin"))


def test_derive_refuses_limits_below_already_used_state():
    options = config(
        members=["alice"], policy="round_robin", posting="tools",
        max_posts=2, rounds=4, max_turns_per_member=4,
    )
    with Driver(Room, config=options, check_restore=True) as driver:
        driver.run()
        reply(driver, "alice", send("one"), send("two"))
        driver.run()
        snapshot = driver.capture()
        for overrides, code in [
            ({"max_messages": 1}, "messages_already_posted"),
            ({"max_turns_per_member": 1}, "member_turns_already_used"),
            ({"rounds": 1}, "rounds_already_used"),
        ]:
            with pytest.raises(sdk.AuthorError, match=code):
                driver.restored(snapshot, config=replace(options, **overrides))


def test_derive_cannot_change_data_schema():
    options = config(posting="tools", data_schema={"type": "boolean"})
    with Driver(Room, config=options) as driver:
        driver.run()
        with pytest.raises(sdk.AuthorError, match="config_change_not_allowed.*data_schema"):
            driver.restored(driver.capture(), config=replace(options, data_schema={"type": "integer"}))


@pytest.mark.parametrize("policy", ["reactive", "round_robin"])
def test_prompt_bound_across_scripted_echo_runs(policy, agent_checker):
    random = Random(31)
    capped = config(first=[], policy=policy, opening=[opening()] * 256,
                    max_messages=3, unprompted=True, max_turns=6)
    cases = [capped]
    for trial in range(60):
        names = ["alice", "bob", "cara", "dana"][:random.randint(1, 4)]
        first = random.sample(names, random.randint(0, len(names)))
        opening_count = [0, 1, 2, 255, 256][trial % 5]
        cases.append(config(
            members=names, first=first, policy=policy, posting="tools", direct=True,
            order=random.sample(names, len(names)), rounds=random.randint(1, 4),
            max_turns=random.randint(1, 16), max_turns_per_member=random.randint(1, 5),
            max_messages=random.choice([random.randint(1, 14), 256, 275]),
            opening=[opening()] * opening_count,
        ))
    for trial, options in enumerate(cases):
        names = options.members
        checkers = {name: agent_checker() for name in names}
        with Driver(Room, config=options) as driver:
            echoes = {name: Driver(Echo, config=EchoConfig(
                template="{you} heard {n} message(s)" if trial else "",
                leave_after=random.choice([None, 1, 3]) if trial else None,
            )) for name in names}
            try:
                handled = 0
                if trial == 0:
                    for name in names:
                        reply(driver, name, text("post before the first Prompt"), prompt_id=None)
                driver.run()
                while driver.ended is None:
                    outputs = driver.outputs(Room.deliver)
                    assert outputs[handled:]
                    for item in outputs[handled:]:
                        checker = checkers[item.to]
                        checker.accept(item.value)
                        echo = echoes[item.to]
                        echo.inject(Echo.prompt, item.value, sender="room")
                        echo.run()
                        answer = echo.outputs(Echo.completion)[-1].value
                        checker.complete(answer)
                        driver.inject(Room.inbox, answer, sender=item.to)
                    handled = len(outputs)
                    driver.run()
                n = len(names)
                if policy == "reactive":
                    bound = min(options.max_turns, n * options.max_turns_per_member,
                                len(options.first) + (n - 1) * options.max_messages
                                + n * (len(options.opening) // 256))
                else:
                    bound = min(options.rounds * n, options.max_turns, n * options.max_turns_per_member)
                assert len(driver.outputs(Room.deliver)) <= bound
                assert all(member.turns <= options.max_turns_per_member for member in driver.state.members.values())
                if trial == 0:
                    first_bob = driver.outputs(Room.deliver, to="bob")[0].value
                    assert first_bob.state["more"] == (1 if policy == "reactive" else 0)
                    assert first_bob.messages[-1].content[0].text == "[room] You are bob in #general."
                    assert len(first_bob.messages[-1].content) == (514 if policy == "reactive" else 516)
                    if policy == "reactive":
                        assert len(driver.outputs(Room.deliver)) == 4  # The old bound was 3.
            finally:
                for echo in echoes.values():
                    echo.close()


@pytest.mark.parametrize(("policy", "posting"), [
    ("reactive", "tools"), ("reactive", "text"), ("round_robin", "tools"), ("round_robin", "text"),
])
@pytest.mark.parametrize("has_opening", [False, True])
def test_main_prompt_flows_validate_with_prompt_checker(policy, posting, has_opening, agent_checker):
    options = config(policy=policy, posting=posting, max_turns=8, rounds=4,
                     opening=[opening()] if has_opening else [])
    new_checker = agent_checker.anthropic_thinking if posting == "tools" else agent_checker
    checkers = {name: new_checker() for name in options.members}
    turns = dict.fromkeys(options.members, 0)
    with Driver(Room, config=options, check_restore=True) as driver:
        handled = 0
        driver.run()
        while driver.ended is None:
            outputs = driver.outputs(Room.deliver)
            assert outputs[handled:]
            for item in outputs[handled:]:
                name = item.to
                checker = checkers[name]
                checker.accept(item.value)
                parts = item.value.messages[-1].content
                if turns[name] == 0:
                    assert parts[0] == prompt.PartText(text=f"[room] You are {name} in #general.")
                    if has_opening:
                        assert parts[1:3] == [
                            prompt.PartText(text="[#general/1 · host → #general · t=0]"),
                            prompt.PartText(text="Welcome."),
                        ]
                        assert prompt.PartText(text="No messages yet.") not in parts
                    else:
                        assert parts[1:] == [prompt.PartText(text="No messages yet.")]
                else:
                    assert all(not part.text.startswith("[room] You are ") for part in parts)
                turns[name] += 1
                call_id = f"{name}_{turns[name]}"
                if policy == "round_robin" and turns[name] < 3:
                    parts = [call("pass", call_id)] if posting == "tools" else [text(" \n ")]
                    finish = "tool_calls" if posting == "tools" else "stop"
                elif name == "bob" and turns[name] > 1:
                    parts, finish = [], "failed"
                elif posting == "text":
                    parts = [text("hi"), call("lookup", call_id)]
                    finish = "tool_calls"
                else:
                    parts = [send(call_id), call("pass", f"{call_id}_pass")]
                    if name == "alice" and turns[name] >= 3:
                        parts.append(call("leave", f"{call_id}_leave"))
                    finish = "tool_calls"
                answer = completion.Completion(
                    prompt_id=item.value.id, finish=finish,
                    message=completion.Message(role="assistant", content=parts),
                )
                checker.complete(answer)
                driver.inject(Room.inbox, answer, sender=name)
            handled = len(outputs)
            driver.run()
        assert handled == len(driver.outputs(Room.deliver))


@pytest.mark.parametrize("policy", ["reactive", "round_robin"])
def test_first_prompt_without_a_channel(policy, agent_checker):
    options = config(posting="tools", policy=policy, rounds=1, channels=[], direct=True,
                     first=["alice"])
    with Driver(Room, config=options, check_restore=True) as driver:
        driver.run()
        alice = deliver(driver, "alice")
        agent_checker().accept(alice)
        assert alice.messages[-1].content == [
            prompt.PartText(text="[room] You are alice."),
            prompt.PartText(text="No messages yet."),
        ]
        reply(driver, "alice", send("one", to="@bob"))
        driver.run()
        bob = deliver(driver, "bob")
        agent_checker().accept(bob)
        assert bob.messages[-1].content == [
            prompt.PartText(text="[room] You are bob."),
            prompt.PartText(text="[@alice+bob/1 · alice → @bob · t=0]"),
            prompt.PartText(text="Hello."),
        ]


def test_room_status_first_and_later_passes():
    with Driver(Room, config=config(policy="round_robin", rounds=2), check_restore=True) as driver:
        driver.run()
        assert deliver(driver, "alice").messages[-1].content == [
            prompt.PartText(text="[room] You are alice in #general."),
            prompt.PartText(text="No messages yet."),
        ]
        reply(driver, "alice")
        driver.run()
        reply(driver, "bob")
        driver.run()
        assert deliver(driver, "alice").messages[-1].content == [
            prompt.PartText(text="[room] No new messages."),
        ]


def test_text_status_names_post_to_channel():
    options = config(channels=[Channel(name=name, members="all") for name in ("general", "discussion")],
                     post_to=envelope.AddressChannel(channel="discussion"))
    with Driver(Room, config=options) as driver:
        driver.run()
        assert deliver(driver, "alice").messages[-1].content == [
            prompt.PartText(text="[room] You are alice in #discussion."),
            prompt.PartText(text="No messages yet."),
        ]


@pytest.mark.parametrize("policy", ["reactive", "round_robin"])
def test_unprompted_leave_abandons_outstanding_prompt(policy):
    with Driver(Room, config=config(posting="tools", policy=policy, unprompted=True)) as driver:
        driver.run()
        abandoned = deliver(driver, "alice").id
        reply(driver, "alice", call("leave", "leave"), prompt_id=None)
        driver.run()
        assert driver.state.members["alice"].outstanding is None
        assert any(record["code"] == "outstanding_abandoned" and record["prompt_id"] == abandoned
                   for record in driver.evidence)
        reply(driver, "alice", call("pass", "late"), prompt_id=abandoned)
        while driver.ended is None:
            reply(driver, "bob", call("pass", f"b{driver.state.turns}"))
            driver.run()
        assert len(driver.outputs(Room.deliver, to="alice")) == 1
        assert "member_left" in codes(driver)
        assert driver.ended.outcome == ("quiescent" if policy == "reactive" else "limit")


def test_missing_sibling_agent_fails_validation_fixture(tmp_path):
    suite = tmp_path / "chat-room" / "tests"
    suite.mkdir(parents=True)
    shutil.copyfile(Path(__file__).with_name("conftest.py"), suite / "conftest.py")
    (suite / "test_validation.py").write_text(
        "def test_validation(agent_checker):\n    assert agent_checker is not None\n",
    )
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(suite)],
        cwd=tmp_path, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "agent interoperability tests require the sibling llm-agent sources" in result.stdout


def test_round_robin_last_with_unprompted_peer_leaves_is_conservative():
    options = config(posting="tools", policy="round_robin", unprompted=True, max_turns=3)
    with Driver(Room, config=options, check_restore=True) as driver:
        driver.run()
        # Spend a turn before closing alice's Prompt, then skip the departed peer.
        reply(driver, "bob", call("leave", "bye"), prompt_id=None)
        driver.run()
        assert deliver(driver, "alice").state["last"] is False
        reply(driver, "alice", call("pass", "one"))
        driver.run()
        assert deliver(driver, "alice").state["last"] is True

    with Driver(Room, config=replace(options, max_turns=4, members=["alice", "bob", "cara"]),
                check_restore=True) as driver:
        driver.run()
        reply(driver, "alice", call("pass", "one"))
        driver.run()
        # The peer-count estimate would mark bob final while there is still one possible slot.
        assert deliver(driver, "bob").state["last"] is False


def test_whitespace_text_passes_and_refusals_arrive_before_the_page():
    with Driver(Room, config=config(policy="round_robin", rounds=3, unprompted=True),
                check_restore=True) as driver:
        driver.run()
        reply(driver, "alice", text("x" * 4097))
        reply(driver, "alice", text("sent"), prompt_id=None)
        driver.run()
        reply(driver, "bob", text(" \n\t "))
        driver.run()
        assert deliver(driver, "alice").messages[-1].content == [
            prompt.PartText(text="Your post was not accepted: text_too_long (limit 4096 characters)."),
            prompt.PartText(text="Your post was accepted as #general/1."),
        ]
        assert [post.content[0].text for post in posted(driver)] == ["sent"]


@pytest.mark.parametrize(("reply_options", "notice"), [
    ({"role": "user"}, "invalid_completion (the Completion message is invalid)"),
    ({"finish": "failed"}, "completion_failed (the Completion failed)"),
])
def test_text_post_reports_other_refusals(reply_options, notice):
    with Driver(Room, config=config(policy="round_robin", rounds=2), check_restore=True) as driver:
        driver.run()
        reply(driver, "alice", text("rejected"), **reply_options)
        driver.run()
        reply(driver, "bob", text("a visible post"))
        driver.run()
        assert deliver(driver, "alice").messages[-1].content[0].text == f"Your post was not accepted: {notice}."
        assert [post.content[0].text for post in posted(driver)] == ["a visible post"]


def test_text_post_reports_message_limit_while_draining():
    with Driver(Room, config=config(max_messages=1), check_restore=True) as driver:
        driver.run()
        reply(driver, "alice", text("accepted"))
        reply(driver, "bob", text("rejected"))
        driver.run()
        assert driver.ended.reason == "max_messages"
        assert driver.state.members["bob"].post_feedback == [
            "Your post was not accepted: message_limit (limit 1 post).",
        ]
        assert [post.content[0].text for post in posted(driver)] == ["accepted"]


def test_plain_tool_schemas_and_default_auto_pass_evidence():
    with Driver(Room, config=config(posting="tools", direct=True)) as driver:
        driver.run()
        first = deliver(driver, "alice")
        assert isinstance(first.tool_choice, prompt.ToolChoiceAuto)
        send_tool, pass_tool, leave_tool = first.tools
        properties = send_tool.input_schema["properties"]
        assert set(properties) == {"to", "text"}
        assert properties["to"]["type"] == "string"
        assert "#general" in properties["to"]["description"]
        assert "@bob" in properties["to"]["description"]
        assert {"type", "properties", "required", "description"} >= send_tool.input_schema.keys()
        assert pass_tool.input_schema == leave_tool.input_schema == {"type": "object", "properties": {}}
        reply(driver, "alice", text("thinking aloud"))
        reply(driver, "bob")
        driver.run()
        assert len([item for item in driver.evidence if item["code"] == "pass"]) == 2
        assert any(item.get("text") == "thinking aloud" for item in driver.evidence
                   if item["code"] == "free_text")
        assert posted(driver) == []


def test_string_addresses_and_refusals_leave_quota_available():
    options = config(posting="tools", policy="round_robin", direct=True, rounds=2,
                     members=["alice", "bob", "carol"], order=["carol", "alice", "bob"],
                     channels=[Channel(name="general", members="all")],
                     max_messages=3, max_posts=20)
    with Driver(Room, config=options, check_restore=True) as driver:
        driver.run()
        reply(driver, "carol", call("leave", "leave"))
        driver.run()
        bad = ["", "a b", "@", "@bob,carol", "@ghost", "#ghost", None, {"kind": "channel"}]
        reply(driver, "alice", *(call("send", f"bad{i}", to=to, text="x") for i, to in enumerate(bad)),
              call("send", "blank", to="#general", text=" \n "),
              call("send", "self", to="@alice", text="x"),
              call("send", "departed", to="@carol,@alice", text="x"),
              call("send", "channel", to=" #general ", text="channel"),
              call("send", "direct", to="@bob, @carol", text="direct"))
        driver.run()
        assert [post.id for post in posted(driver)] == ["#general/1", "@alice+bob+carol/1"]
        assert codes(driver).count("invalid_address") == len(bad)
        assert {"empty_post", "self_address", "recipients_left"} <= set(codes(driver))
        assert driver.state.post_count == 2
        assert deliver(driver, "bob").messages[-1].content[-2].text == (
            "[@alice+bob+carol/1 · alice → @bob,@carol · t=0]"
        )
        reply(driver, "bob", call("send", "bare", to="alice", text="back"))
        driver.run()
        assert driver.state.post_count == 3
        assert posted(driver)[-1].id == "@alice+bob/1"


def test_blank_send_with_data_omits_text():
    schema = {"type": "integer", "description": "A count"}
    options = config(posting="tools", first=["alice"], data_schema=schema, max_text=1)
    with Driver(Room, config=options) as driver:
        driver.run()
        assert deliver(driver, "alice").tools[0].input_schema["properties"]["data"] == schema
        reply(driver, "alice", call("send", "data", to="#general", text=" \n ", data=42))
        driver.run()
        post, = posted(driver)
        assert post.content == [envelope.PartJson(value=42)]
        assert deliver(driver, "bob").messages[-1].content[-1] == prompt.PartJson(value=42)


@pytest.mark.parametrize("posting", ["text", "tools"])
def test_envelope_construction_error_is_a_refusal(monkeypatch, posting):
    make_envelope = envelope.Envelope

    def reject_one_post(**fields):
        if fields["content"] == [envelope.PartText(text="bad")]:
            make_envelope(**(fields | {"id": ""}))
        return make_envelope(**fields)

    with Driver(Room, config=config(posting=posting, policy="round_robin", rounds=2)) as driver:
        driver.run()
        with monkeypatch.context() as patch:
            patch.setattr(envelope, "Envelope", reject_one_post)
            if posting == "tools":
                reply(driver, "alice", send("bad", text="bad"), send("good", text="good"))
            else:
                reply(driver, "alice", text("bad"))
            driver.run()
        assert "invalid_envelope" in codes(driver)
        if posting == "text":
            reply(driver, "bob", text("good"))
            driver.run()
            assert deliver(driver, "alice").messages[-1].content[0].text.startswith(
                "Your post was not accepted: invalid_envelope (",
            )
        assert [post.id for post in posted(driver)] == ["#general/1"]


def test_derive_can_change_tool_choice_for_future_prompts():
    options = config(posting="tools", policy="round_robin", tool_choice="required", latency="2")
    with Driver(Room, config=options, check_restore=True) as driver:
        driver.run_until(1)
        with driver.restored(driver.capture(), config=replace(options, tool_choice="auto")) as derived:
            derived.run_until(2)
            assert isinstance(deliver(derived, "alice").tool_choice, prompt.ToolChoiceRequired)
            reply(derived, "alice", call("pass", "pass"))
            derived.run()
            assert isinstance(deliver(derived, "bob").tool_choice, prompt.ToolChoiceAuto)
