from pathlib import Path

import awere_sdk as sdk
import pytest

from awere_ai_llm_agent.schemas import Reasoning
from awere_ai_llm_agent.testing import PromptChecker
from test_agent import answer, bind_open, calling, driver_for, output, p, tool, turn, user
from test_anthropic import answer as messages_answer


@pytest.fixture
def messages_binding(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "messages" / "src"))
    from awere_ai_messages import schemas

    return schemas


def call(call_id):
    return p.Message(role="assistant", content=[
        p.PartToolCall(id=call_id, name="lookup", arguments={}),
    ])


def results(*call_ids):
    return p.Message(role="tool", content=[
        p.PartToolResult(call_id=call_id, content=[p.PartText(text="Found it.")])
        for call_id in call_ids
    ])


@pytest.mark.parametrize("anthropic", [False, True], ids=["chat-completions", "anthropic-thinking"])
def test_checker_and_driver_accept_the_same_conversation(anthropic, messages_binding):
    options = {"max_context_tokens": 100_000, "max_output_tokens": 4096}
    if anthropic:
        checker = PromptChecker.anthropic_thinking()
        options.update(api="anthropic_messages", reasoning=Reasoning(budget_tokens=1024))
        open_calls = messages_answer("tool_use", blocks=[
            {"type": "tool_use", "id": call_id, "name": "lookup", "input": {}}
            for call_id in ("first", "second")
        ])
        final = messages_answer()
    else:
        checker = PromptChecker()
        open_calls = calling(("first", "lookup"), ("second", "lookup"))
        final = answer()

    driver, requests = driver_for(open_calls, final, final, **options)
    conversation = [
        p.Prompt(messages=[user("Instructions", "system"), user("Look up the labels.")],
                 tools=[tool("lookup")]),
        p.Prompt(messages=[results("first", "second"), user("Summarize what you found.")]),
        p.Prompt(reset=True, messages=[
            user("Try this example."), call("first"), results("first"), user("Start again."),
        ]),
    ]
    with driver:
        for at, (prompt, finish) in enumerate(zip(conversation, ("tool_calls", "stop", "stop")), start=1):
            checker.accept(messages_binding.Prompt.decode(prompt.encode()))
            turn(driver, prompt, at=at)
            completion = output(driver)
            assert completion.finish == finish
            checker.complete(messages_binding.Completion.decode(completion.encode()))
    assert len(requests) == len(conversation)


def refusal(code, prompt, *, prior_reply=None, prior_prompt=None, options=None, id=None):
    return pytest.param(code, prompt, prior_reply, prior_prompt, options or {}, id=id or code)


MESSAGES = {"api": "anthropic_messages", "max_output_tokens": 2048}
THINKING = {**MESSAGES, "reasoning": Reasoning(budget_tokens=1024)}
OPEN_CALLS = calling(("first", "lookup"), ("second", "lookup"))
INVALID_DOCUMENT = p.Message(role="user", content=[
    p.PartFile(data=sdk.Object(b"\xff", "text/plain"), filename="invalid.txt"),
])


@pytest.mark.parametrize(("code", "prompt", "prior_reply", "prior_prompt", "options"), [
    refusal("context_too_small", p.Prompt(max_output_tokens=3500)),
    refusal("empty_message", p.Prompt(messages=[user(" \n ")])),
    refusal("empty_message", p.Prompt(messages=[results()]), id="empty-tool-message"),
    refusal("invalid_role", p.Prompt(messages=[p.Message(role="user", content=call("a").content)])),
    refusal("unsupported_part", p.Prompt(messages=[p.Message(role="tool", content=[p.PartText(text="Hi")])])),
    refusal("unsupported_part", p.Prompt(messages=[INVALID_DOCUMENT]), options=MESSAGES, id="invalid-utf8"),
    refusal("invalid_tool_arguments", p.Prompt(messages=[
        p.Message(role="assistant", content=[p.PartToolCall(id="a", name="lookup")]),
    ])),
    refusal("invalid_tool_result", p.Prompt(messages=[p.Message(role="tool", content=[
        p.PartToolResult(call_id="a", content=[p.PartReasoning(text="hidden")]),
    ])])),
    refusal("link_not_allowed", p.Prompt(messages=[p.Message(role="user", content=[
        p.PartLink(url="https://example.test/image", kind="image"),
    ])])),
    refusal("invalid_call_id", p.Prompt(messages=[results("bad.id")]), options=MESSAGES),
    refusal("invalid_tool_name", p.Prompt(tools=[tool("bad.name")]), options=MESSAGES),
    refusal("invalid_tool_schema", p.Prompt(tools=[p.ToolDefinition(name="lookup", input_schema={"type": "array"})])),
    refusal("duplicate_tool", p.Prompt(tools=[tool("lookup"), tool("lookup")])),
    refusal("invalid_response_format", p.Prompt(response_format=p.ResponseFormat(kind="json_schema"))),
    refusal("invalid_reasoning_budget", p.Prompt(max_output_tokens=1024), options=THINKING),
    refusal("tool_choice_with_thinking", p.Prompt(tool_choice=p.ToolChoiceRequired()), options=THINKING),
    refusal("system_position", p.Prompt(messages=[user("Later instructions", "system"), user("Continue")]),
            prior_reply=messages_answer(),
            options={**MESSAGES, "anthropic_messages": {"system_messages": "refuse"}}),
    refusal("assistant_last", p.Prompt(messages=[user("Example", "assistant")]), options=MESSAGES),
    refusal("assistant_last", p.Prompt(), prior_reply=messages_answer(), options=MESSAGES, id="request-assistant-last"),
    refusal("call_id_reused", p.Prompt(messages=[call("first")]), prior_reply=OPEN_CALLS),
    refusal("call_id_reused", p.Prompt(messages=[call("first")]), prior_reply=answer(),
            prior_prompt=p.Prompt(messages=[user("Example"), call("first"), results("first"), user("Continue")]),
            id="historical-call-id"),
    refusal("tool_result_order", p.Prompt(messages=[call("a"), user("Interrupted"), results("a")])),
    refusal("tool_results_first", p.Prompt(messages=[user("Continue"), results("first", "second")]),
            prior_reply=OPEN_CALLS),
    refusal("tool_result_not_pending", p.Prompt(messages=[results("unknown")])),
    refusal("missing_tool_result", p.Prompt(messages=[results("first")]), prior_reply=OPEN_CALLS),
    refusal("missing_tool_result", p.Prompt(messages=[results("first", "first", "second")]),
            prior_reply=OPEN_CALLS, id="duplicate-tool-result"),
])
def test_checker_refuses_with_the_driver_code(code, prompt, prior_reply, prior_prompt, options):
    replies = [prior_reply] if prior_reply is not None else []
    driver, requests = driver_for(*replies, **options)
    with driver:
        checker = PromptChecker(driver.component.config)
        if prior_reply is not None:
            first = prior_prompt or p.Prompt(messages=[user("Start the conversation.")])
            checker.accept(first)
            turn(driver, first)
            checker.complete(output(driver))

        with pytest.raises(sdk.Fail) as agent_error:
            turn(driver, prompt, at=2)
        with pytest.raises(sdk.Fail) as checker_error:
            checker.accept(prompt)
        assert agent_error.value.code == checker_error.value.code == code
        assert len(requests) == len(replies)


def test_wire_refusal_does_not_consume_open_calls():
    checker = PromptChecker.anthropic_thinking()
    driver, _ = driver_for(messages_answer("tool_use", blocks=[
        {"type": "tool_use", "id": "first", "name": "lookup", "input": {}},
    ]), **THINKING)
    with driver:
        first = p.Prompt(messages=[user("Start")])
        checker.accept(first)
        turn(driver, first)
        checker.complete(output(driver))
    with pytest.raises(sdk.Fail, match="Plain text documents must be UTF-8"):
        checker.accept(p.Prompt(messages=[results("first"), INVALID_DOCUMENT]))
    checker.accept(p.Prompt(messages=[results("first"), user("Continue")]))


def test_checker_accepts_media_from_another_binding(messages_binding):
    checker = PromptChecker.anthropic_thinking()
    image = sdk.Object(memoryview(b"example"), "image/png")
    checker.accept(messages_binding.Prompt(messages=[
        messages_binding.Message(role="user", content=[messages_binding.ImagePart(data=image)]),
    ]))
    checker.complete(messages_binding.Completion(
        message=messages_binding.Message(role="assistant", content=[messages_binding.TextPart(text="Received.")]),
        finish="stop",
    ))
    checker.accept(p.Prompt(messages=[user("Continue")]))


def test_checker_rolls_back_after_a_failed_completion():
    driver, _ = driver_for(calling(("first", "lookup")), answer(status=400), answer(), on_failure="skip")
    exchange = [user("Example"), call("example"), results("example"), user("Continue")]
    with driver:
        checker = PromptChecker(driver.component.config)
        for at, (messages, finish) in enumerate([
            ([user("Start")], "tool_calls"),
            ([results("first"), *exchange], "failed"),
            (exchange, "stop"),
        ], start=1):
            prompt = p.Prompt(messages=messages)
            checker.accept(prompt)
            turn(driver, prompt, at=at)
            completion = output(driver)
            assert completion.finish == finish
            checker.complete(completion)
