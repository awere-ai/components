from dataclasses import replace
from pathlib import Path
import shutil
import subprocess
import sys

import awere_sdk as sdk
import pytest
from awere_sdk import Fail, Invalid
from awere_sdk.testing import Driver

from awere_ai_chat_room import protocol
from awere_ai_chat_room.echo import Echo
from awere_ai_chat_room.external import awere_ai_messages_prompt_v1_0 as prompt
from awere_ai_chat_room.schemas import EchoConfig


def test_text_template_counts_headers_with_no_self_echo_or_tool_text():
    header = "[#general/1 · alice → #general · t=1/3]"
    value = prompt.Prompt(id="example", state={"you": "bob"}, messages=[
        prompt.Message(role="tool", content=[
            prompt.PartToolResult(call_id="stray", content=[prompt.PartText(text=header)]),
        ]),
        prompt.Message(role="user", content=[
            prompt.PartText(text="Your post was accepted as #general/2."),
            prompt.PartText(text=header), prompt.PartText(text=header),
            prompt.PartText(text=header), prompt.PartText(text="a body"),
        ]),
    ])
    with Driver(Echo, config=EchoConfig(template="{you}: {n:02d}", strict=False), check_restore=True) as driver:
        driver.inject(Echo.prompt, value, sender="room")
        driver.run()
        answer, = driver.outputs(Echo.completion)
        assert answer.value.prompt_id == "example"
        assert answer.value.finish == "stop"
        assert answer.value.message.content[0].text == "bob: 02"
        assert driver.evidence[0]["code"] == "unexpected_tool_result"


@pytest.mark.parametrize(("config", "pointer"), [
    (EchoConfig(template="{unknown}"), "/template"), (EchoConfig(leave_after=0), "/leave_after"),
])
def test_bad_echo_config(config, pointer):
    with pytest.raises(Invalid) as error:
        Echo().check_config(config)
    assert error.value.pointer == pointer


def test_tools_leave_after_and_pending_results():
    tools = [prompt.ToolDefinition(name=name, input_schema={}) for name in protocol.TOOLS]
    with Driver(Echo, config=EchoConfig(leave_after=2), check_restore=True) as driver:
        driver.inject(Echo.prompt, prompt.Prompt(
            id="p1", state={"you": "echo", "channels": [], "direct_to": ["alice", "bob"]}, tools=tools,
        ), sender="room")
        driver.run()
        first, = driver.outputs(Echo.completion)
        send, = first.value.message.content
        assert send.name == "send"
        assert send.arguments == {"to": protocol.direct_address(["alice"]), "text": "echo heard 0 message(s)"}
        driver.inject(Echo.prompt, prompt.Prompt(
            id="p2", state={"you": "echo", "channels": ["general", "other"]}, tools=tools,
            messages=[prompt.Message(role="tool", content=[
                prompt.PartToolResult(call_id=send.id, content=[], is_error=True),
            ])],
        ), sender="room")
        driver.run()
        second = driver.outputs(Echo.completion)[-1].value
        assert second.finish == "tool_calls"
        assert [part.name for part in second.message.content] == ["send", "leave"]
        assert second.message.content[0].arguments["to"] == protocol.channel_address("general")
        assert [part.id for part in second.message.content] == ["echo_2_1", "echo_2_2"]
        assert driver.evidence == [{"code": "tool_result", "call_id": send.id, "is_error": True}]
        assert driver.snapshot().pending == {"room": ["echo_2_1", "echo_2_2"]}


def test_echo_keeps_tools_when_omitted_and_honors_single_call_leaving():
    tools = [prompt.ToolDefinition(name=name, input_schema={}) for name in protocol.TOOLS]
    with Driver(Echo, config=EchoConfig(leave_after=2), check_restore=True) as driver:
        driver.inject(Echo.prompt, prompt.Prompt(id="p1", state={"channels": ["general"]}, tools=tools))
        driver.run()
        send, = driver.outputs(Echo.completion)[-1].value.message.content
        driver.inject(Echo.prompt, prompt.Prompt(
            id="p2", state={"channels": ["general"]}, parallel_tool_calls=False,
            messages=[prompt.Message(role="tool", content=[
                prompt.PartToolResult(call_id=send.id, content=[]),
            ])],
        ))
        driver.run()
        leave, = driver.outputs(Echo.completion)[-1].value.message.content
        assert leave.name == "leave"


def test_restore_accepts_template_change_and_keeps_turn_and_pending_call():
    info = {"you": "echo", "channels": ["general"]}
    config = EchoConfig()
    with Driver(Echo, config=config) as driver:
        driver.inject(Echo.prompt, prompt.Prompt(id="p1", state=info, tools=[
            prompt.ToolDefinition(name="send", input_schema={}),
        ]), sender="room")
        driver.run()
        first, = driver.outputs(Echo.completion)[-1].value.message.content

        with driver.restored(driver.capture(), config=replace(config, template="{you} read {n} post(s)")) as restored:
            state = restored.snapshot()
            assert state.turns == 1
            assert state.pending == {"room": [first.id]}
            restored.inject(Echo.prompt, prompt.Prompt(id="p2", state=info, messages=[
                prompt.Message(role="tool", content=[prompt.PartToolResult(call_id=first.id, content=[])]),
            ]), sender="room")
            restored.run()
            second, = restored.outputs(Echo.completion)[-1].value.message.content
            assert second.id == "echo_2_1"
            assert second.arguments["text"] == "echo read 0 post(s)"


@pytest.mark.parametrize(("kind", "code"), [
    ("empty_user", "empty_message"),
    ("empty_system", "empty_message"),
    ("empty_tool", "empty_message"),
    ("missing", "missing_tool_result"),
    ("duplicate", "missing_tool_result"),
    ("unknown", "tool_result_not_pending"),
    ("late", "tool_results_first"),
    ("inline_order", "tool_result_order"),
])
def test_strict_echo_rejects_invalid_prompts(kind, code):
    def result(call_id):
        return prompt.Message(role="tool", content=[prompt.PartToolResult(call_id=call_id, content=[])])

    user = prompt.Message(role="user", content=[prompt.PartText(text="Hi")])
    with Driver(Echo, config=EchoConfig(), check_restore=True) as driver:
        pending = kind in {"duplicate", "late", "missing"}
        if pending:
            driver.inject(Echo.prompt, prompt.Prompt(id="p1", messages=[user], tools=[
                prompt.ToolDefinition(name="pass", input_schema={"type": "object"}),
            ]), sender="room")
            driver.run()
        call_id = "echo_1_1"
        messages = {
            "empty_user": [prompt.Message(role="user", content=[prompt.PartText(text=" \n ")])],
            "empty_system": [prompt.Message(role="system", content=[])],
            "empty_tool": [prompt.Message(role="tool", content=[])],
            "missing": [user],
            "duplicate": [result(call_id), result(call_id), user],
            "unknown": [result("stray"), user],
            "late": [user, result(call_id)],
            "inline_order": [prompt.Message(role="assistant", content=[
                prompt.PartToolCall(id="inline", name="pass", arguments={}),
            ]), user, result("inline")],
        }[kind]
        driver.inject(Echo.prompt, prompt.Prompt(id="p2", messages=messages), sender="room")
        with pytest.raises(Fail) as error:
            driver.run()
        assert error.value.code == code


def test_echo_declares_no_provider_needs():
    assert Echo.network == ()


def test_echo_does_not_shadow_agent_in_flat_install(tmp_path):
    project = Path(__file__).resolve().parents[1]
    for package in (Path(sdk.__file__).resolve().parent, project / "src" / "awere_ai_chat_room",
                    project.parent / "llm-agent" / "src" / "awere_ai_llm_agent"):
        shutil.copytree(package, tmp_path / package.name, ignore=shutil.ignore_patterns("__pycache__"))
    result = subprocess.run([sys.executable, "-c", """
from awere_ai_chat_room.echo import Echo
from awere_ai_chat_room.external.awere_ai_messages_prompt_v1_0 import Message, PartText, Prompt
from awere_ai_llm_agent.testing import PromptChecker

Echo()
PromptChecker().accept(Prompt(messages=[Message(role="user", content=[PartText(text="Hello")])]))
"""], cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


def test_restore_refuses_foreign_config_schema():
    with Driver(Echo, config=EchoConfig()) as driver:
        snapshot = driver.capture()
        entry = snapshot.entries["sdk"]
        snapshot.entries["sdk"] = replace(entry, value={
            **entry.value, "config_schema": {"id": "test.foreign.config", "version": "1.0"},
        })
        with pytest.raises(sdk.AuthorError, match="foreign_snapshot:"):
            driver.restored(snapshot)


def test_restore_refuses_foreign_state_with_echo_config():
    options = EchoConfig()
    with pytest.raises(sdk.Refuse, match="foreign_snapshot:"):
        Echo().restore(None, options, None, previous=options)


@pytest.mark.parametrize(("choice", "name"), [
    (prompt.ToolChoiceAuto(), "pass"),
    (prompt.ToolChoiceTool(name="send"), "send"),
])
def test_blank_echo_template_passes_unless_send_is_forced(choice, name):
    with Driver(Echo, config=EchoConfig(template=" \n "), check_restore=True) as driver:
        driver.inject(Echo.prompt, prompt.Prompt(
            id="p1", state={"channels": ["general"]}, tool_choice=choice,
            tools=[prompt.ToolDefinition(name=tool, input_schema={}) for tool in ("send", "pass")],
            messages=[prompt.Message(role="user", content=[prompt.PartText(text="Hello.")])],
        ), sender="room")
        driver.run()
        answer, = driver.outputs(Echo.completion)
        assert [part.name for part in answer.value.message.content] == [name]
