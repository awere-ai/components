import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import awere_sdk as sdk
import pytest
from awere_sdk.testing import Driver

from awere_ai_llm_agent import retry
from awere_ai_llm_agent.agent import AUTH, PROVIDER_KEY, PROVIDER_TOKEN, Agent
from awere_ai_llm_agent.external import awere_ai_messages_prompt_v1_0 as p
from awere_ai_llm_agent.external import awere_ai_messages_tool_result_v1_0 as t
from awere_ai_llm_agent.history import estimate
from awere_ai_llm_agent.schemas import AnthropicMessages, AttachedTool, ChatCompletions, Config, Reasoning, Retry
from awere_ai_llm_agent.wire import REGISTRY

FIXTURES = Path(__file__).with_name("fixtures")


def config(**options):
    for dialect, schema in (("anthropic_messages", AnthropicMessages), ("chat_completions", ChatCompletions)):
        if isinstance(options.get(dialect), dict):
            options[dialect] = schema.from_json(options[dialect])
    return replace(Config(api="chat_completions", model="example-model", max_context_tokens=4096, output_reserve=1024,
                          retry=Retry(waits=[])), **options)


def user(text, role="user", name=None):
    return p.Message(role=role, content=[p.PartText(text=text)], name=name)


def tool(name):
    return p.ToolDefinition(name=name, input_schema={"type": "object"})


def attached(name="lookup"):
    return AttachedTool(tool=tool(name), instance="local-tool")


def tool_prompt(*ids, **options):
    return p.Prompt(messages=[p.Message(role="tool", content=[
        p.PartToolResult(call_id=id, content=[p.PartText(text={"first": "Found it.", "second": "Reported."}[id])])
        for id in ids
    ])], **options)


def answer(status=200, *, text="Four.", finish="stop", model="example-model",
           calls=(), headers=(), usage=None, **extra):
    message = {"role": "assistant", "content": text, **extra}
    if calls:
        message["tool_calls"] = [
            {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}
            for id, name, arguments in calls
        ]
    body = {"choices": [{"message": message, "finish_reason": finish}], "model": model}
    if usage is not None:
        body["usage"] = usage
    return sdk.Fetched(status, headers, json.dumps(body).encode())


def fixture(name):
    return sdk.Fetched(200, (), (FIXTURES / name).read_bytes())


def stream_reply(*chunks):
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    return sdk.Fetched(200, (), (body + "data: [DONE]\n\n").encode())


def calling(*calls):
    return answer(text=None, finish="tool_calls", calls=[(*item, "{}") for item in calls])


def turn(driver, prompt=None, *, at=1):
    driver.inject(Agent.prompt, prompt or p.Prompt(messages=[user("Test.")]), at=at)
    driver.run_until(at)


def output(driver):
    return driver.outputs(Agent.completion)[-1].value


def send_result(driver, id="first", at=2, sender="local-tool", **options):
    result = t.ToolResult(call_id=id, content=[t.PartText(text="Local result.")], **options)
    driver.inject(Agent.tool_result, result, at=at, sender=sender)
    driver.run_until(at)


@pytest.fixture(autouse=True)
def bind_open(monkeypatch):
    monkeypatch.setenv("AWERE_NETWORK_BINDINGS", '{"provider_open":"provider.test"}')


@pytest.fixture
def waits(monkeypatch):
    values = []
    monkeypatch.setattr(retry, "wait", values.append)
    return values


def driver_for(*replies, **options):
    requests = []
    # The Driver calls the handler again on the uninterrupted side of each
    # comparison. Cases that exercise multi-attempt exchanges use a linear script.
    check_restore = not (options.get("retry") and options["retry"].waits)
    responses = iter(replies)
    shadow = False
    response = None

    def network(request):
        nonlocal shadow, response
        if shadow:
            assert request == requests[-1]
        else:
            requests.append(request)
            response = next(responses)
        if check_restore:
            shadow = not shadow
        if isinstance(response, Exception):
            raise response
        return response

    return Driver(Agent, config=config(**options), network=network, check_restore=check_restore), requests


@pytest.mark.parametrize(("reply", "finish", "text"), [
    (fixture("openai-openapi/example-default.response.json"), "stop", "Hello! How can I assist you today?"),
    (answer(text=None, refusal="Declined."), "refusal", "Declined."),
    (answer(finish="length"), "length", "Four."),
    (answer(text=None, finish="content_filter"), "content_filter", None),
])
def test_finishes(reply, finish, text):
    driver, requests = driver_for(reply)
    with driver:
        turn(driver, p.Prompt(id="question", messages=[user("Test.")], state={"local": True}))
        completion = output(driver)
        assert completion.finish == finish
        assert completion.prompt_id == "question"
        assert [part.text for part in completion.message.content] == ([text] if text is not None else [])
        assert completion.meta == {"trimmed_turns": 0, "trimmed_images": 0}
        assert driver.outputs(Agent.completion)[0].time == 1
        assert "state" not in json.loads(requests[0].body)


def test_environment_tool_follow_up():
    driver, requests = driver_for(fixture("own/environment-calls.json"), answer(), answer())
    with driver:
        turn(driver, p.Prompt(tools=[tool("lookup"), tool("report")], messages=[user("Test.")]))
        assert output(driver).finish == "tool_calls"
        assert [(part.id, part.arguments) for part in output(driver).message.content] == [
            ("first", {}), ("second", {"ready": True}),
        ]
        turn(driver, tool_prompt("first", "second"), at=2)
        followup = json.loads(requests[1].body)
        expected = json.loads((FIXTURES / "own/tool-follow-up.json").read_text())
        assert followup["messages"][-2:] == expected["messages"]
        assert [value["function"]["name"] for value in followup["tools"]] == ["lookup", "report"]
        turn(driver, p.Prompt(tools=[]), at=3)
        assert "tools" not in json.loads(requests[2].body)


@pytest.mark.parametrize("ids", [(), ("first",), ("first", "second", "first")])
def test_requires_each_environment_result_once(ids):
    driver, _ = driver_for(fixture("own/environment-calls.json"))
    with driver:
        turn(driver)
        prompt = tool_prompt(*ids) if ids else p.Prompt()
        with pytest.raises(sdk.Fail) as error:
            turn(driver, prompt, at=2)
        assert error.value.code == "missing_tool_result"


@pytest.mark.parametrize("follow_up", [False, True])
def test_prompt_can_include_a_complete_tool_exchange(follow_up):
    replies = [calling(("first", "lookup")), answer()] if follow_up else [answer()]
    driver, requests = driver_for(*replies)
    with driver:
        messages = []
        if follow_up:
            turn(driver)
            messages.extend(tool_prompt("first").messages)
        messages.extend([
            user("Example question"),
            p.Message(role="assistant", content=[p.PartToolCall(id="second", name="report", arguments={})]),
            *tool_prompt("second").messages,
            user("Next question"),
        ])
        turn(driver, p.Prompt(messages=messages), at=2)
        assert output(driver).finish == "stop"
        question, assistant, result, next_question = json.loads(requests[-1].body)["messages"][-4:]
        assert question == {"role": "user", "content": "Example question"}
        assert assistant["role"] == "assistant"
        assert [call["id"] for call in assistant["tool_calls"]] == ["second"]
        assert result == {"role": "tool", "tool_call_id": "second", "content": "Reported."}
        assert next_question == {"role": "user", "content": "Next question"}


@pytest.mark.parametrize("ids", [(), ("first", "first")], ids=["unanswered", "duplicate_result"])
def test_prompt_tool_call_requires_exactly_one_result(ids):
    driver, requests = driver_for(answer(), on_failure="skip")
    messages = [
        user("Example question"),
        p.Message(role="assistant", content=[p.PartToolCall(id="first", name="lookup", arguments={})]),
        *(tool_prompt(*ids).messages if ids else []),
        user("Next question"),
    ]
    with driver:
        with pytest.raises(sdk.Fail) as error:
            turn(driver, p.Prompt(messages=messages))
        assert error.value.code == "missing_tool_result"
        assert requests == []


@pytest.mark.parametrize("case", ["unknown", "alongside_pending", "after_rollback"])
def test_refuses_tool_results_for_calls_that_are_not_pending(case):
    driver, requests = driver_for(calling(("first", "report")), answer(status=400), answer(),
                                  on_failure="skip")
    with driver:
        follow_up = tool_prompt("first")
        if case != "unknown":
            turn(driver)
        if case == "alongside_pending":
            follow_up = tool_prompt("first", "second")
        if case == "after_rollback":
            turn(driver, follow_up, at=2)
            assert output(driver).finish == "failed"
        request_count = len(requests)
        with pytest.raises(sdk.Fail) as error:
            turn(driver, follow_up, at=3)
        assert error.value.code == "tool_result_not_pending"
        assert len(requests) == request_count


@pytest.mark.parametrize("arguments", ['{"x":', "[]", "null", '{"n":NaN}'])
def test_invalid_arguments(arguments):
    driver, _ = driver_for(answer(text=None, finish="tool_calls", calls=[("first", "lookup", arguments)]))
    with driver:
        turn(driver)
        call, = output(driver).message.content
        assert call.arguments is None
        assert call.invalid_arguments == arguments


@pytest.mark.parametrize("rounds", [1, 2])
def test_attached_calls_in_rounds(rounds):
    reply = fixture("own/attached-call.json")
    driver, requests = driver_for(*([reply] * rounds), answer(), tools=[attached()])
    with driver:
        turn(driver)
        for index in range(rounds):
            emitted = driver.outputs(Agent.tool_call)[index]
            assert emitted.to == "local-tool"
            assert emitted.value.name == "lookup"
            send_result(driver, emitted.value.call_id, at=index + 2)
        completion = output(driver)
        assert completion.finish == "stop"
        assert [message.role for message in completion.steps] == ["assistant", "tool"] * rounds
        assert len(requests) == rounds + 1
        assert [json.loads(request.body)["messages"][-1]["tool_call_id"] for request in requests[1:]] == (
            ["first"] if rounds == 1 else ["first", "awere_1"]
        )
        assert len({call.value.call_id for call in driver.outputs(Agent.tool_call)}) == rounds


def test_round_limit():
    driver, _ = driver_for(calling(("first", "lookup")), calling(("second", "lookup")),
                           tools=[attached()], max_tool_rounds=1)
    with driver:
        turn(driver)
        send_result(driver)
        assert [call.value.call_id for call in driver.outputs(Agent.tool_call)] == ["first"]
        completion = output(driver)
        assert completion.finish == "tool_rounds"
        result, = completion.steps[-1].content
        assert result.is_error
        assert result.content[0].text == "round limit"


def test_tool_timeout_late_result_and_fifo():
    driver, requests = driver_for(calling(("first", "lookup")), answer(), answer(), answer(),
                                  tools=[attached()], tool_timeout="3")
    with driver:
        turn(driver, p.Prompt(id="first"))
        turn(driver, p.Prompt(id="queued-1", messages=[user("Queued one")]), at=2)
        turn(driver, p.Prompt(id="queued-2", messages=[user("Queued two")]), at=3)
        assert len(requests) == 1
        driver.run_until(4)
        completions = driver.outputs(Agent.completion)
        assert [item.value.prompt_id for item in completions] == ["first", "queued-1", "queued-2"]
        assert completions[0].time == 4
        send_result(driver, at=5)
        assert driver.evidence[-1]["event"] == "ignored_tool_result"
        assert json.loads(requests[1].body)["messages"][-1]["content"] == "[error]\ntool timeout"


def test_parallel_results_kept_in_call_order():
    driver, requests = driver_for(calling(("first", "lookup"), ("second", "lookup")), answer(),
                                  tools=[attached()])
    with driver:
        turn(driver)
        assert [row.value.call_id for row in driver.outputs(Agent.tool_call)] == ["first", "second"]
        send_result(driver, "second", at=2)
        send_result(driver, "first", at=3)
        assert [part.call_id for part in output(driver).steps[-1].content] == ["first", "second"]
        assert [item["tool_call_id"] for item in json.loads(requests[-1].body)["messages"][-2:]] == [
            "first", "second",
        ]


def test_mixed_calls():
    driver, requests = driver_for(calling(("local", "lookup"), ("second", "report")), answer(),
                                  tools=[attached()])
    with driver:
        turn(driver, p.Prompt(tools=[tool("report")]))
        assert not driver.outputs(Agent.completion)
        send_result(driver, "local")
        completion = output(driver)
        assert completion.finish == "tool_calls"
        assert [part.id for part in completion.message.content] == ["second"]
        assert [part.id for part in completion.steps[0].content] == ["local"]
        turn(driver, tool_prompt("second"), at=3)
        assert [m["role"] for m in json.loads(requests[1].body)["messages"]] == ["assistant", "tool", "tool"]


def test_restore_in_tool_round():
    driver, requests = driver_for(calling(("first", "lookup")), answer(), tools=[attached()])
    with driver:
        turn(driver)
        with driver.restored(driver.capture()) as restored:
            assert restored.state.active.pending[0].call_id == "first"
            send_result(restored)
            assert output(restored).finish == "stop"
        assert len(requests) == 2


def test_token_budget_counts_attached_round_usage():
    usage = {"prompt_tokens": 2, "completion_tokens": 1}
    driver, _ = driver_for(
        answer(text=None, finish="tool_calls", calls=[("first", "lookup", "{}")], usage=usage),
        answer(text='{"count":4}', usage=usage), tools=[attached()], token_budget=5,
        response_format=p.ResponseFormat(kind="json_object"),
    )
    with driver:
        turn(driver)
        send_result(driver)
        completion = output(driver)
        assert completion.finish == "stop"
        assert completion.parsed == {"count": 4}
        assert (completion.usage.input_tokens, completion.usage.output_tokens) == (4, 2)
        assert completion.message.content[0].text == '{"count":4}'


@pytest.mark.parametrize(("reply", "finish"), [
    (answer(text='{"n":', finish="length", usage={"prompt_tokens": 2, "completion_tokens": 1}), "length"),
    (answer(text=None, refusal="Declined.", usage={"prompt_tokens": 2, "completion_tokens": 1}), "refusal"),
])
def test_reply_at_budget_keeps_provider_finish(reply, finish):
    driver, requests = driver_for(reply, token_budget=3)
    with driver:
        turn(driver)
        assert output(driver).finish == finish
        assert output(driver).parsed is sdk.ABSENT
        turn(driver, at=2)
        assert output(driver).finish == "budget"
        assert len(requests) == 1


@pytest.mark.parametrize(("body", "finish", "parsed"), [
    ('{"count":3}', "stop", {"count": 3}),
    ('{"count":true}', "invalid_output", sdk.ABSENT),
    ('{"count":3,"other":0}', "invalid_output", sdk.ABSENT),
    ('{"count":NaN}', "invalid_output", sdk.ABSENT),
    ('plain text', "invalid_output", sdk.ABSENT),
])
def test_structured_output(body, finish, parsed):
    format = p.ResponseFormat(kind="json_schema", name="result", schema={
        "type": "object", "required": ["count"], "additionalProperties": False,
        "properties": {"count": {"type": "integer", "minimum": 1, "maximum": 5}},
    })
    driver, requests = driver_for(answer(text=body), response_format=format)
    with driver:
        turn(driver)
        completion = output(driver)
        assert completion.finish == finish
        assert completion.parsed == parsed
        assert completion.message.content[0].text == body
        assert json.loads(requests[0].body)["response_format"]["json_schema"]["name"] == "result"


def test_json_null_can_be_parsed():
    driver, _ = driver_for(answer(text="null"))
    with driver:
        turn(driver, p.Prompt(response_format=p.ResponseFormat(kind="json_schema", schema={"const": None})))
        assert output(driver).parsed is None


@pytest.mark.parametrize("name", ["deepseek-usage", "openrouter-usage", "usage-only", "tool-deltas"])
def test_stream_usage_and_deltas(name):
    driver, requests = driver_for(fixture(f"own/{name}.sse"), stream=True)
    with driver:
        turn(driver)
        completion = output(driver)
        assert completion.usage.cached_input_tokens == 3
        assert completion.usage.reasoning_tokens == 2
        if name == "tool-deltas":
            assert completion.finish == "tool_calls"
            assert [part.arguments for part in completion.message.content] == [{"n": 4}, {}]
        else:
            assert completion.message.content[-1].text == "Four."
        if name == "deepseek-usage":
            assert completion.message.content[0].text == "Check the sum."
        assert json.loads(requests[0].body)["stream_options"] == {"include_usage": True}


@pytest.mark.parametrize(("reply", "fault"), [
    (fixture("own/openrouter-error.sse"), "stream_error"),
    (sdk.Fetched(200, (), b"<html>Temporarily unavailable</html>"), "missing_stream_end"),
    (sdk.Fetched(200, (), b"data: not JSON\n\n"), "invalid_reply"),
    (sdk.Fetched(200, (), b'data: {"choices":[{"delta":{"content":"partial"},"finish_reason":"stop"}]}\n\n'),
     "missing_stream_end"),
    (stream_reply({"choices": [{"delta": {}, "finish_reason": "error"}]}), "stream_error"),
])
def test_stream_retry(reply, fault, waits):
    driver, requests = driver_for(reply, fixture("own/usage-only.sse"), stream=True, retry=Retry(waits=["1/2"]))
    with driver:
        turn(driver)
        assert len(requests) == 2 and requests[0].body == requests[1].body
        assert waits == [Fraction(1, 2)]
        assert driver.evidence[0]["attempts"][0]["fault"] == fault
        assert output(driver).message.content[-1].text == "Four."


def test_sse_multiline_and_line_endings():
    body = b': ping\r\ndata: {"choices":\r\ndata: [{"delta":{"content":"Yes"},"finish_reason":"stop"}]}\r\n\r\ndata: [DONE]\r\n\r\n'
    driver, _ = driver_for(sdk.Fetched(200, (), body), stream=True, chat_completions={"stream_usage": False})
    with driver:
        turn(driver)
        assert output(driver).message.content[0].text == "Yes"


@pytest.mark.parametrize(("stream", "finish", "choice_error"), [
    (False, "error", True),
    (False, "error", False),
    (False, "stop", True),
    (True, "error", False),
    (True, "error", True),
])
def test_chat_provider_error_discards_partial_output_and_retries(stream, finish, choice_error, waits):
    choice = {"index": 0, "finish_reason": finish}
    if choice_error:
        choice["error"] = {"code": 502, "message": "Upstream reply interrupted."}
    partial = {"role": "assistant", "content": "The answer begins here."}
    if stream:
        bad = stream_reply({"choices": [{"index": 0, "delta": partial}]}, {"choices": [choice]})
        good = stream_reply({"choices": [{"index": 0, "delta": {"content": "Complete."}, "finish_reason": "stop"}]})
    else:
        bad = sdk.Fetched(200, (), json.dumps({"choices": [{**choice, "message": partial}]}).encode())
        good = answer(text="Complete.")
    driver, requests = driver_for(bad, good, stream=stream, retry=Retry(waits=["1"]))
    with driver:
        turn(driver)
        assert len(requests) == 2 and requests[0].body == requests[1].body
        assert waits == [1]
        assert driver.evidence[0]["attempts"][0]["fault"] == ("stream_error" if stream else "provider_error")
        assert output(driver).finish == "stop"
        assert output(driver).message.content[-1].text == "Complete."
        assert [part.text for part in driver.state.history.entries[-1].message.content] == ["Complete."]


@pytest.mark.parametrize(("error", "fault"), [
    (fixture("own/openrouter-error-200.json"), "provider_error"),
    (sdk.Fetched(200, (), b""), "invalid_reply"),
    (sdk.Fetched(200, (), b"malformed"), "invalid_reply"),
    (answer(text="  "), "invalid_reply"),
    (answer(status=408), "http_error"),
    (answer(status=500), "http_error"),
    (sdk.NetworkError("upstream_response_truncated", 502, 2, resolved=True), "upstream_response_truncated"),
    (sdk.NetworkError("upstream_connect", 502, 2, resolved=True), "upstream_connect"),
    (sdk.NetworkError("upstream_timeout", 504, 2, resolved=True), "upstream_timeout"),
])
def test_retry_faults(error, fault, waits):
    driver, requests = driver_for(error, answer(), retry=Retry(waits=["2"]))
    with driver:
        turn(driver)
        assert waits == [2]
        assert requests[0].body == requests[1].body
        assert driver.evidence[0]["attempts"][0]["fault"] == fault
        assert output(driver).finish == "stop"


@pytest.mark.parametrize(("header", "seconds"), [
    ("5", [5]), ("10000", [7]), ("0", [1]),
    ("Fri, 01 Jan 2027 00:00:00 GMT", [2]), ("-4", [2]),
])
def test_retry_after_honoured_and_capped(header, seconds, waits):
    driver, _ = driver_for(answer(status=429, headers=(("Retry-After", header),)), answer(),
                           retry=Retry(waits=["2"], retry_after_cap="7"))
    with driver:
        turn(driver)
        assert waits == seconds


def test_retry_after_floor_applies_with_subsecond_cap(waits):
    busy = answer(status=429, headers=(("Retry-After", "5"),))
    driver, _ = driver_for(busy, answer(), retry=Retry(waits=["1/4"], retry_after_cap="1/2"))
    with driver:
        turn(driver)
        assert waits == [1]


def test_retry_after_replaces_each_wait_beyond_four_retries(waits):
    busy = answer(status=429, headers=(("Retry-After", "90"),))
    driver, requests = driver_for(*([busy] * 5), answer(),
                                  retry=Retry(waits=["1", "2", "3", "4", "5"], retry_after_cap="7"))
    with driver:
        turn(driver)
        assert output(driver).finish == "stop"
        assert waits == [7] * 5
        assert len(requests) == 6 and all(request == requests[0] for request in requests)


def test_retry_wait_bound_uses_per_retry_maximum():
    Agent().check_config(config(retry=Retry(waits=["1400", "300"], retry_after_cap="400")))
    Agent().check_config(config(retry=Retry(waits=[], retry_after_cap="2000")))
    with pytest.raises(sdk.Invalid) as error:
        Agent().check_config(config(retry=Retry(waits=["1400", "401"], retry_after_cap="400")))
    assert error.value.pointer == "/retry"
    with pytest.raises(sdk.Invalid) as error:
        Agent().check_config(config(retry=Retry(waits=["1"] * 5, retry_after_cap="361")))
    assert error.value.pointer == "/retry"

@pytest.mark.parametrize("failure", [
    answer(status=400), sdk.NetworkError("route_missing", 403, 2, resolved=True),
])
@pytest.mark.parametrize("policy", ["fail", "skip"])
def test_permanent_failure_is_not_retried(failure, policy, waits):
    driver, requests = driver_for(failure, retry=Retry(waits=["2"]), on_failure=policy)
    with driver:
        if policy == "fail":
            with pytest.raises(sdk.Fail) as error:
                turn(driver)
            assert error.value.code == "provider_unavailable"
        else:
            turn(driver)
            assert output(driver).finish == "failed"
            assert output(driver).meta == {"error": "provider_unavailable"}
        assert len(requests) == 1 and waits == []
        assert len(driver.evidence) == 1


def test_retry_exhaustion(waits):
    driver, _ = driver_for(answer(status=503), answer(status=503), retry=Retry(waits=["1"]), on_failure="skip")
    with driver:
        turn(driver)
        assert output(driver).finish == "failed"
        assert [row["status"] for row in driver.evidence[0]["attempts"]] == [503, 503]


@pytest.mark.parametrize(("model", "expectation"), [
    ("other", "mismatch"), (None, "unverified"), ("example-model", "matched"),
])
def test_expect_model(model, expectation):
    driver, _ = driver_for(answer(model=model), expect_model=["example-model"])
    with driver:
        if expectation == "mismatch":
            with pytest.raises(sdk.Fail) as error:
                turn(driver)
            assert error.value.code == "model_mismatch"
        else:
            turn(driver)
            assert output(driver).model == model
        assert driver.evidence[0]["expect_model"] == expectation


@pytest.mark.parametrize(("changes", "pointer"), [
    ({"extra_body": {"model": "other"}}, "/extra_body"),
    ({"extra_body": {"n": 2}}, "/extra_body"),
    ({"extra_body": {"parallel_tool_calls": True}}, "/extra_body"),
    ({"api": "anthropic_messages", "max_output_tokens": 1024,
      "response_format": p.ResponseFormat(kind="json_object")}, "/response_format"),
    ({"tools": [attached(), attached()]}, "/tools/1/tool/name"),
    ({"tools": [attached("dot.name")]}, "/tools/0/tool/name"),
    ({"reasoning": Reasoning(budget_tokens=9)}, "/reasoning/budget_tokens"),
    ({"response_format": p.ResponseFormat(kind="json_schema", schema={"items": {"pattern": "x"}})},
     "/response_format"),
    ({"retry": Retry(waits=["3120"])}, "/retry"),
])
def test_bad_configuration(changes, pointer):
    with pytest.raises(sdk.Invalid) as error:
        Agent().check_config(config(**changes))
    assert error.value.pointer == pointer


@pytest.mark.parametrize("api", ["chat_completions", "anthropic_messages"])
def test_empty_dialect_object_uses_defaults(api):
    omitted = config(api=api, max_output_tokens=1024, stream=True)
    empty = Config.from_json(omitted.to_json() | {api: {}})
    codec = REGISTRY[api]
    assert codec.headers(empty) == codec.headers(omitted)
    assert codec.request([], p.Prompt(), empty) == codec.request([], p.Prompt(), omitted)


def test_default_dialect_settings():
    chat = config(max_output_tokens=1024, stream=True)
    messages = config(api="anthropic_messages", max_output_tokens=1024, stream=True)
    assert chat.chat_settings.token_field == "max_completion_tokens"
    assert chat.chat_settings.seed is None
    assert chat.chat_settings.stream_usage is True
    assert chat.chat_settings.tool_images == "follow_up_user"
    assert chat.endpoint_path == "/v1/chat/completions"
    body, _ = REGISTRY[chat.api].request([], p.Prompt(), chat)
    assert body == {"model": chat.model, "messages": [], "stream": True,
                    "max_completion_tokens": 1024, "stream_options": {"include_usage": True}}
    assert messages.anthropic_settings.version == "2026-10-21"
    assert messages.anthropic_settings.beta == []
    assert messages.anthropic_settings.system_messages == "inline"
    assert messages.anthropic_settings.drop_mismatched_thinking is False
    assert messages.anthropic_settings.cache is None
    assert messages.endpoint_path == "/v1/messages"
    assert REGISTRY[messages.api].headers(messages) == {
        "content-type": "application/json", "anthropic-version": "2026-10-21",
    }


@pytest.mark.parametrize(("api", "settings", "suffix", "message"), [
    ("anthropic_messages", {"beta": ["test-beta", 1]}, "/beta/1", "expected a string, got an integer"),
    ("anthropic_messages", {"system_messages": "elsewhere"}, "/system_messages",
     "'elsewhere' is not one of inline, refuse"),
    ("anthropic_messages", {"drop_mismatched_thinking": "false"}, "/drop_mismatched_thinking",
     "expected a boolean, got a string"),
    ("anthropic_messages", {"cache": {"ttl": "30m"}}, "/cache/ttl", "'30m' is not one of 1h, 5m"),
    ("anthropic_messages", {"cache": {"bogus": True}}, "/cache/bogus", "unknown field"),
    ("anthropic_messages", {"bogus": 1}, "/bogus", "unknown field"),
    ("chat_completions", {"bogus": 1}, "/bogus", "unknown field"),
    ("chat_completions", {"token_field": "other"}, "/token_field",
     "'other' is not one of max_completion_tokens, max_tokens"),
    ("chat_completions", {"seed": "1"}, "/seed", "expected an integer, got a string"),
    ("chat_completions", {"stream_usage": 1}, "/stream_usage", "expected a boolean, got an integer"),
    ("chat_completions", {"tool_images": "other"}, "/tool_images", "'other' is not one of follow_up_user, refuse"),
    ("chat_completions", [], "", "expected an object, got a list"),
])
def test_dialect_config_invalid_setting_path(api, settings, suffix, message):
    value = config(api=api, max_output_tokens=1024).to_json() | {api: settings}
    with pytest.raises(sdk.SchemaError) as error:
        Config.from_json(value)
    assert error.value.pointer == f"/{api}{suffix}"
    assert str(error.value) == (
        f"the value does not conform to awere-ai.llm-agent.config 1.0 at /{api}{suffix}: {message}"
    )


@pytest.mark.parametrize(("part", "role", "code"), [
    (p.PartToolCall(id="a", name="tool"), "assistant", "invalid_tool_arguments"),
    (p.PartToolCall(id="a", name="tool", arguments={}, invalid_arguments="{}"), "assistant", "invalid_tool_arguments"),
    (p.PartToolCall(id="a", name="tool", arguments={}), "user", "invalid_role"),
    (p.PartToolResult(call_id="a", content=[]), "assistant", "invalid_role"),
    (p.PartReasoning(text="hidden"), "user", "invalid_role"),
    (p.PartRefusal(text="No."), "system", "invalid_role"),
    (p.PartToolResult(call_id="a", content=[p.PartToolResult(call_id="b", content=[])]), "tool", "invalid_tool_result"),
    (p.PartToolResult(call_id="a", content=[p.PartReasoning(text="hidden")]), "tool", "invalid_tool_result"),
    (p.PartToolResult(call_id="a", content=[p.PartToolCall(id="b", name="x", arguments={})]),
     "tool", "invalid_tool_result"),
    (p.PartAudio(data=sdk.Object(b"fake", "audio/flac")), "user", "unsupported_part"),
    (p.PartLink(url="https://assets.example/image", kind="image"), "user", "link_not_allowed"),
])
def test_invalid_prompt_part(part, role, code):
    driver, requests = driver_for()
    with driver:
        with pytest.raises(sdk.Fail) as error:
            turn(driver, p.Prompt(messages=[p.Message(role=role, content=[part])]))
        assert error.value.code == code
        assert requests == []


@pytest.mark.parametrize("name", ["dot.name", "x" * 65, "lookup"])
def test_bad_prompt_tool_name_or_overlap(name):
    driver, _ = driver_for(tools=[attached()])
    with driver:
        with pytest.raises(sdk.Fail) as error:
            turn(driver, p.Prompt(tools=[tool(name)]))
        assert error.value.code == ("duplicate_tool" if name == "lookup" else "invalid_tool_name")


def test_reject_unsupported_prompt_output_schema():
    driver, _ = driver_for()
    with driver:
        with pytest.raises(sdk.Fail) as error:
            turn(driver, p.Prompt(response_format=p.ResponseFormat(kind="json_schema", schema={
                "properties": {"record": {"$ref": "#/record"}},
            })))
        assert error.value.code == "invalid_response_format"


@pytest.mark.parametrize("url", ["http://assets.example/image", "https:no-authority"])
def test_link_must_be_https(url):
    driver, _ = driver_for(allow_links=True)
    with driver:
        with pytest.raises(sdk.Fail) as error:
            turn(driver, p.Prompt(messages=[p.Message(role="user", content=[p.PartLink(url=url, kind="image")])]))
        assert error.value.code == "link_not_allowed"


def test_media_and_links():
    contents = [
        p.PartImage(data=sdk.Object(b"test", "image/svg+xml"), detail="low"),
        p.PartAudio(data=sdk.Object(b"test", "audio/x-wav")),
        p.PartAudio(data=sdk.Object(b"test", "audio/mpeg")),
        p.PartFile(data=sdk.Object(b"test"), media_type="application/example", filename="test.bin"),
        p.PartLink(url="https://assets.example/image", kind="image"),
    ]
    driver, requests = driver_for(answer(), allow_links=True)
    with driver:
        turn(driver, p.Prompt(messages=[p.Message(role="user", content=contents)]))
        parts = json.loads(requests[0].body)["messages"][0]["content"]
        assert parts == [
            {"type": "image_url", "image_url": {"url": "data:image/svg+xml;base64,dGVzdA==", "detail": "low"}},
            {"type": "input_audio", "input_audio": {"data": "dGVzdA==", "format": "wav"}},
            {"type": "input_audio", "input_audio": {"data": "dGVzdA==", "format": "mp3"}},
            {"type": "file", "file": {"file_data": "data:application/example;base64,dGVzdA==", "filename": "test.bin"}},
            {"type": "image_url", "image_url": {"url": "https://assets.example/image"}},
        ]
        assert driver.evidence[-1]["wire_losses"] == ["external_link"]


def test_tool_images_and_structured_loss():
    result = p.PartToolResult(
        call_id="first", structured={"n": 4}, is_error=True,
        content=[p.PartImage(data=sdk.Object(b"test", "image/png"))],
    )
    message = p.Message(role="tool", content=[result])
    call = p.Message(role="assistant", content=[p.PartToolCall(id="first", name="lookup", arguments={})])
    driver, requests = driver_for(answer())
    with driver:
        turn(driver, p.Prompt(messages=[call, message]))
        messages = json.loads(requests[0].body)["messages"]
        assert messages[1] == {"role": "tool", "tool_call_id": "first", "content": '[error]\n{"n":4}'}
        assert messages[2]["role"] == "user"
        assert driver.evidence[-1]["wire_losses"] == [
            "tool_image_follow_up", "tool_structured_as_text", "tool_error_as_text",
        ]
    driver, _ = driver_for(chat_completions={"tool_images": "refuse"})
    with driver:
        with pytest.raises(sdk.Fail) as error:
            turn(driver, p.Prompt(messages=[call, message]))
        assert error.value.code == "unsupported_part"


def test_image_limit():
    old = sdk.Object(b"old", "image/png")
    new = sdk.Object(b"new", "image/png")
    driver, requests = driver_for(answer(), answer(), max_images_resent=1)
    with driver:
        for i, image in enumerate((old, new), 1):
            turn(driver, p.Prompt(messages=[p.Message(role="user", content=[p.PartImage(data=image)])]), at=i)
        messages = json.loads(requests[1].body)["messages"]
        assert messages[0]["content"] == f"[image omitted: image/png, 3 bytes, {old.digest}]"
        assert messages[-1]["content"] == [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,bmV3"}},
        ]
        assert output(driver).meta["trimmed_images"] == 1


def test_trim_keeps_calls_and_results_with_their_exchange():
    follow_up = answer(usage={"prompt_tokens": 1024, "completion_tokens": 1})
    driver, requests = driver_for(calling(("first", "lookup")), follow_up, answer(),
                                  system="Instructions", max_context_tokens=1028, max_output_tokens=4)
    with driver:
        turn(driver, p.Prompt(messages=[user("A long question"), user("Guidance", role="developer")]))
        turn(driver, tool_prompt("first"), at=2)
        before = json.loads(requests[1].body)["messages"]
        assert [row["role"] for row in before] == ["system", "user", "developer", "assistant", "tool"]
        turn(driver, p.Prompt(messages=[user("New question with more words")]), at=3)
        after = json.loads(requests[2].body)["messages"]
        assert [row["role"] for row in after] == ["system", "user"]
        assert output(driver).meta["trimmed_turns"] == 1


def test_leading_instructions_and_current_prompt_are_never_trimmed():
    driver, requests = driver_for(answer(), max_context_tokens=1026, max_output_tokens=2)
    recent = "x" * 4096
    with driver:
        turn(driver, p.Prompt(messages=[
            user("System", role="system"), user("Developer", role="developer"), user("Old"),
            user(recent), user("Instructions in the middle", role="system"),
        ]))
        assert [(item["role"], item["content"]) for item in json.loads(requests[0].body)["messages"]] == [
            ("system", "System"), ("developer", "Developer"), ("user", "Old"), ("user", recent),
            ("system", "Instructions in the middle"),
        ]


def test_deepseek_raw_assistant_is_sent_back_verbatim():
    response = fixture("own/deepseek-reasoning.json")
    driver, requests = driver_for(response, answer())
    with driver:
        turn(driver, p.Prompt(messages=[
            user("Instruction.", "developer", "developer"), user("Question."), user("Reminder.", "system"),
        ]))
        turn(driver, p.Prompt(messages=[user("Again?")]), at=2)
        messages = json.loads(requests[1].body)["messages"]
        assert messages[0] == {"role": "developer", "name": "developer", "content": "Instruction."}
        assert messages[2] == {"role": "system", "content": "Reminder."}
        assert messages[3] == json.loads(response.body)["choices"][0]["message"]


def test_set_config_on_derive():
    driver, requests = driver_for(answer(), answer(), answer(), system="Original")
    with driver:
        turn(driver)
        captured = driver.capture()
        changed = replace(driver.component.config, system="Derived", temperature=0.25, top_p=0.6,
                          extra_body={"service_tier": "auto"}, max_images_resent=1,
                          retry=Retry(waits=["1"]), expect_model=["example-model"], token_budget=100)
        with driver.restored(captured, config=changed) as derived:
            turn(derived, at=2)
            wire = json.loads(requests[-1].body)
            assert wire["messages"][0]["content"] == "Original"
            assert (wire["temperature"], wire["top_p"], wire["service_tier"]) == (0.25, 0.6, "auto")
            assert derived.component.config == changed
            turn(derived, p.Prompt(messages=[user("Start again.")], reset=True), at=3)
            assert json.loads(requests[-1].body)["messages"][0]["content"] == "Derived"


def test_restore_refuses_foreign_config_schema():
    with Driver(Agent, config=config()) as driver:
        snapshot = driver.capture()
        entry = snapshot.entries["sdk"]
        snapshot.entries["sdk"] = replace(entry, value={
            **entry.value, "config_schema": {"id": "test.foreign.config", "version": "1.0"},
        })
        with pytest.raises(sdk.AuthorError, match="the snapshot uses a different config schema"):
            driver.restored(snapshot)


@pytest.mark.parametrize(("binding", "scheme", "code"), [
    ({}, "https", "provider_binding"),
    ({"provider": "provider.test", "provider_open": "provider.test"}, "https", "provider_binding"),
    ({"provider_key": "provider.test"}, "http", "insecure_provider"),
    ({"provider": "provider.test"}, "https", "provider_credential"),
])
def test_bad_network_binding(monkeypatch, binding, scheme, code):
    monkeypatch.setenv("AWERE_NETWORK_BINDINGS", json.dumps(binding))
    monkeypatch.delenv(PROVIDER_TOKEN, raising=False)
    with pytest.raises(sdk.Fail) as error:
        driver, _ = driver_for(scheme=scheme)
        with driver:
            turn(driver)
    assert error.value.code == code


@pytest.mark.parametrize("need", ["provider", "provider_key", "provider_open"])
def test_request_headers_match_need(monkeypatch, need):
    monkeypatch.setenv("AWERE_NETWORK_BINDINGS", json.dumps({need: "provider.test"}))
    monkeypatch.setenv(PROVIDER_TOKEN, "placeholder-one")
    monkeypatch.setenv(PROVIDER_KEY, "placeholder-two")
    driver, requests = driver_for(answer())
    with driver:
        turn(driver)
        headers = dict(requests[0].headers)
        assert headers["content-type"] == "application/json"
        if need in AUTH:
            assert headers[AUTH[need][0]] == (
                "Bearer placeholder-one" if need == "provider" else "placeholder-two"
            )
        else:
            assert "authorization" not in headers and "x-api-key" not in headers


@pytest.mark.parametrize("stream", [False, True])
def test_presets_cover_sent_headers(monkeypatch, stream):
    monkeypatch.setenv(PROVIDER_TOKEN, "placeholder")
    for path in sorted((FIXTURES.parents[1] / "presets").glob("*.json")):
        preset = json.loads(path.read_text())
        host, = preset["route"]
        route = preset["route"][host]
        assert preset["config"]["model"] == "<model>"
        assert {"content-type", "retry-after"} <= set(route["response_headers"])
        if path.stem == "anthropic":
            continue
        monkeypatch.setenv("AWERE_NETWORK_BINDINGS", json.dumps({preset["need"]: host}))
        reply = fixture("own/usage-only.sse") if stream else answer()
        driver, requests = driver_for(reply, **{**preset["config"], "stream": stream})
        with driver:
            turn(driver)
            assert requests[0].route == host
            assert requests[0].path in route["paths"]
            # The SDK generates Host from the request URL.
            assert set(dict(requests[0].headers)) - {"host"} <= set(route["request_headers"])


def test_generation_settings_and_named_tool_choice():
    definition = p.ToolDefinition(
        name="lookup", description="Look up a value", input_schema={"type": "object"}, strict=True,
    )
    driver, requests = driver_for(
        answer(), chat_completions={"token_field": "max_tokens", "seed": 3}, temperature=0.25, top_p=0.9,
        stop=["end"], reasoning=Reasoning(effort="medium"), extra_body={"service_tier": "auto"},
    )
    with driver:
        turn(driver, p.Prompt(
            messages=[user("Test.")], tools=[definition], tool_choice=p.ToolChoiceTool(name="lookup"),
            parallel_tool_calls=False, max_output_tokens=19,
        ))
        body = json.loads(requests[0].body)
        assert body == {
            "model": "example-model", "messages": [{"role": "user", "content": "Test."}],
            "max_tokens": 19, "stream": False, "temperature": 0.25, "top_p": 0.9,
            "seed": 3, "stop": ["end"], "reasoning_effort": "medium", "service_tier": "auto",
            "tools": [{"type": "function", "function": {
                "name": "lookup", "parameters": {"type": "object"}, "description": "Look up a value",
                "strict": True,
            }}],
            "tool_choice": {"type": "function", "function": {"name": "lookup"}},
            "parallel_tool_calls": False,
        }


def test_reset_drops_history_and_unanswered_calls():
    driver, requests = driver_for(calling(("first", "lookup")), answer(), system="Opening.")
    with driver:
        turn(driver, p.Prompt(tools=[tool("lookup")], messages=[user("Old prompt")]))
        turn(driver, p.Prompt(reset=True, messages=[user("New prompt")]), at=2)
        body = json.loads(requests[1].body)
        assert body["messages"] == [
            {"role": "system", "content": "Opening."}, {"role": "user", "content": "New prompt"},
        ]
        assert [item["function"]["name"] for item in body["tools"]] == ["lookup"]


@pytest.mark.parametrize("continuation", [
    {"role": "assistant", "id": "first", "type": "function", "name": "lookup"},
    {"role": None, "id": None, "type": None, "name": None},
    {"role": "", "id": "", "type": "", "name": ""},
])
def test_stream_stable_fields_preserve_first_nonempty(continuation):
    first = {"role": "assistant", "tool_calls": [
        {"index": 0, "id": "first", "type": "function",
         "function": {"name": "lookup", "arguments": '{"n"'}},
    ]}
    last = {"role": continuation["role"], "tool_calls": [
        {"index": 0, "id": continuation["id"], "type": continuation["type"],
         "function": {"name": continuation["name"], "arguments": ":4}"}},
    ]}
    response = stream_reply(
        {"choices": [{"delta": {"role": None}, "finish_reason": None}]},
        {"choices": [{"delta": first, "finish_reason": None}]},
        {"choices": [{"delta": last, "finish_reason": "tool_calls"}]},
    )
    driver, _ = driver_for(response, stream=True)
    with driver:
        turn(driver)
        call, = output(driver).message.content
        assert (call.id, call.name, call.arguments) == ("first", "lookup", {"n": 4})


@pytest.mark.parametrize("field", ["id", "type", "name", "role"])
def test_conflicting_stream_stable_fields_are_retried(field, waits):
    call = {"index": 0, "id": "first", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
    first = {"role": "assistant", "tool_calls": [call]}
    if field == "role":
        last = {"role": "user"}
        restore = {"role": "assistant"}
    else:
        conflict = {"function": {"name": "other"}} if field == "name" else {field: "other"}
        original = {"function": {"name": "lookup"}} if field == "name" else {field: call[field]}
        last = {"tool_calls": [{"index": 0, **conflict}]}
        restore = {"tool_calls": [{"index": 0, **original}]}
    bad = stream_reply(
        {"choices": [{"delta": first, "finish_reason": None}]},
        {"choices": [{"delta": last, "finish_reason": None}]},
        {"choices": [{"delta": restore, "finish_reason": "tool_calls"}]},
    )
    driver, _ = driver_for(bad, fixture("own/usage-only.sse"), stream=True, retry=Retry(waits=["1"]))
    with driver:
        turn(driver)
        assert driver.evidence[0]["attempts"][0]["fault"] == "invalid_reply"
        assert waits == [1]
        assert output(driver).finish == "stop"


def test_stream_reasoning_details_and_calls_sent_back_in_order():
    text = {"type": "reasoning.text", "index": 0, "format": "anthropic-claude-v1"}
    encrypted = {"type": "reasoning.encrypted", "index": 1, "data": "fixture-data"}
    expected = [
        {**text, "text": "Check this.", "signature": "fixture-signature", "id": "fixture-id"},
        encrypted,
    ]
    opening = {
        "role": "assistant", "reasoning": "Check ",
        "reasoning_details": [{**text, "text": "Check ", "signature": None}],
        "tool_calls": [{"index": 0, "id": "first", "type": "function",
                        "function": {"name": "lookup", "arguments": "{"}}],
    }
    closing = {
        "reasoning_details": [{**text, "signature": "fixture-signature", "id": "fixture-id"}, encrypted],
        "tool_calls": [{"index": 0, "function": {"arguments": "}"}}],
    }
    response = stream_reply(
        {"choices": [{"delta": opening, "finish_reason": None}]},
        {"choices": [{"delta": {"reasoning": "this.", "reasoning_details": [{**text, "text": "this."}]},
                      "finish_reason": None}]},
        {"choices": [{"delta": closing, "finish_reason": "tool_calls"}]},
    )
    driver, requests = driver_for(response, fixture("own/usage-only.sse"), stream=True)
    with driver:
        turn(driver)
        reasoning, call = output(driver).message.content
        assert (reasoning.text, reasoning.opaque, call.id) == ("Check this.", expected, "first")
        assert driver.state.history.entries[-1].raw["reasoning_details"] == expected
        turn(driver, tool_prompt("first"), at=2)
        assert json.loads(requests[1].body)["messages"][-2] == {
            "role": "assistant", "reasoning": "Check this.", "reasoning_details": expected,
            "tool_calls": [{"id": "first", "type": "function",
                            "function": {"name": "lookup", "arguments": "{}"}}],
        }


def test_nonstream_reasoning_details_replay_bytes():
    details = [
        {"type": "reasoning.text", "text": "Try α", "index": 0, "format": "unknown"},
        {"type": "reasoning.text", "text": " first.", "index": 0, "format": "unknown"},
        {"type": "reasoning.encrypted", "data": "opaque", "index": 1},
    ]
    response = answer(reasoning="Try α first.", reasoning_details=details)
    original = json.loads(response.body)["choices"][0]["message"]
    driver, requests = driver_for(response, answer())
    with driver:
        turn(driver)
        assert output(driver).message.content[0].opaque == details
        turn(driver, at=2)
        expected = json.loads(requests[0].body)
        first_user, = expected["messages"]
        expected["messages"].extend([original, first_user])
        assert requests[1].body == json.dumps(expected, ensure_ascii=False, separators=(",", ":")).encode()


@pytest.mark.parametrize(("choice", "sent"), [
    (p.ToolChoiceRequired(), "required"),
    (p.ToolChoiceTool(name="lookup"), {"type": "function", "function": {"name": "lookup"}}),
])
def test_forced_tool_choice_only_applies_to_first_request(choice, sent):
    driver, requests = driver_for(calling(("first", "lookup")), calling(("second", "lookup")),
                                  answer(), answer(), tools=[attached()])
    with driver:
        turn(driver, p.Prompt(tool_choice=choice))
        send_result(driver)
        send_result(driver, "second", at=3)
        assert output(driver).finish == "stop"
        turn(driver, p.Prompt(tool_choice=choice), at=4)
        assert [json.loads(request.body)["tool_choice"] for request in requests] == [sent, "auto", "auto", sent]


def test_skip_removes_new_user_and_instructions_after_trim():
    bad_prompt = p.Prompt(messages=[
        p.Message(role="user", content=[p.PartImage(data=sdk.Object(b"fake", "image/heic"))]),
        user("Rejected instructions", "system"), user("Rejected guidance", "developer"),
    ])
    first = answer(usage={"prompt_tokens": 1024, "completion_tokens": 1})
    driver, requests = driver_for(first, answer(status=400), answer(), on_failure="skip",
                                  max_context_tokens=1028, max_output_tokens=4)
    with driver:
        turn(driver, p.Prompt(messages=[user("Retained", "system"), user("Old exchange")]))
        turn(driver, bad_prompt, at=2)
        assert output(driver).finish == "failed"
        assert output(driver).meta == {"error": "provider_unavailable"}
        assert [row["role"] for row in json.loads(requests[1].body)["messages"]] == [
            "system", "user", "system", "developer",
        ]
        assert [entry.message.role for entry in driver.state.history.entries] == ["system"]
        turn(driver, p.Prompt(messages=[user("Next")]), at=3)
        assert output(driver).finish == "stop"
        assert json.loads(requests[2].body)["messages"] == [
            {"role": "system", "content": "Retained"}, {"role": "user", "content": "Next"},
        ]


def test_skip_restores_tool_definitions_before_next_prompt():
    driver, requests = driver_for(answer(), answer(status=400), answer(), on_failure="skip")
    with driver:
        turn(driver, p.Prompt(messages=[user("First")], tools=[tool("original")]))
        turn(driver, p.Prompt(messages=[user("Rejected")], tools=[tool("refused")]), at=2)
        assert output(driver).finish == "failed"
        turn(driver, at=3)
        assert output(driver).finish == "stop"
        assert [
            [definition["function"]["name"] for definition in json.loads(request.body)["tools"]]
            for request in requests
        ] == [["original"], ["refused"], ["original"]]


def test_skip_on_first_prompt_restores_the_leading_instruction_count():
    driver, _ = driver_for(answer(status=400), answer(), on_failure="skip")
    with driver:
        turn(driver, p.Prompt(messages=[user("Rejected rules", "system"), user("First question")]))
        assert output(driver).finish == "failed"
        assert driver.state.history.instructions == 0
        turn(driver, p.Prompt(messages=[user("Rules", "system"), user("Next question")]), at=2)
        assert output(driver).finish == "stop"
        assert driver.state.history.instructions == 1


def test_skip_after_attached_round_keeps_sanitized_tool_result_pairs():
    driver, requests = driver_for(calling(("first", "report")), calling(("first", "lookup")),
                                  calling(("local", "lookup")),
                                  answer(status=400), answer(), tools=[attached()], on_failure="skip")
    environment_result = p.PartToolResult(
        call_id="first", content=[p.PartText(text="Rejected environment result")],
        structured={"private": "fixture content"},
    )
    with driver:
        turn(driver, p.Prompt(messages=[user("Original question")], tools=[tool("report")]))
        turn(driver, p.Prompt(messages=[
            p.Message(role="tool", content=[environment_result]),
            user("Rejected revision"), user("Rejected instructions", "system"),
            user("Rejected guidance", "developer"),
            p.Message(role="assistant", content=[p.PartToolCall(id="second", name="report", arguments={})]),
            *tool_prompt("second").messages,
        ]), at=2)
        send_result(driver, "awere_1", at=3)
        send_result(driver, "local", at=4, structured={"private": "attached fixture"})
        assert output(driver).finish == "failed"
        assert [step.role for step in output(driver).steps] == ["assistant", "tool"] * 2
        attached_result, = output(driver).steps[-1].content
        assert attached_result.content[0].text == "Local result."
        assert attached_result.structured == {"private": "attached fixture"}
        turn(driver, p.Prompt(messages=[user("Next")]), at=5)
        messages = json.loads(requests[-1].body)["messages"]
        assert [row["role"] for row in messages] == ["user", "assistant", "tool", "user"]
        assert [(row["tool_call_id"], row["content"]) for row in messages if row["role"] == "tool"] == [
            ("first", "[omitted after a provider failure]"),
        ]
        assert all(part.structured is sdk.ABSENT for entry in driver.state.history.entries
                   if entry.message.role == "tool" for part in entry.message.content)
        assert output(driver).finish == "stop"


def test_skip_rolls_back_before_queued_prompt_starts():
    driver, requests = driver_for(calling(("first", "lookup")), answer(status=400), answer(),
                                  tools=[attached()], on_failure="skip")
    with driver:
        turn(driver, p.Prompt(id="failed", messages=[user("Rejected")], tools=[tool("refused")]))
        turn(driver, p.Prompt(id="queued", messages=[user("Queued")]), at=2)
        assert len(requests) == 1
        send_result(driver, at=3)
        assert [(row.value.prompt_id, row.value.finish) for row in driver.outputs(Agent.completion)] == [
            ("failed", "failed"), ("queued", "stop"),
        ]
        wire = json.loads(requests[-1].body)
        assert wire["messages"] == [{"role": "user", "content": "Queued"}]
        assert [definition["function"]["name"] for definition in wire["tools"]] == ["lookup"]


def test_skip_after_restoring_mid_round_keeps_only_previous_environment_result():
    driver, requests = driver_for(calling(("first", "report")), calling(("local", "lookup")),
                                  answer(status=400), answer(), tools=[attached()], on_failure="skip")
    with driver:
        turn(driver, p.Prompt(messages=[user("Original")], tools=[tool("report")]))
        turn(driver, tool_prompt("first", tools=[tool("refused")]), at=2)
        with driver.restored(driver.capture()) as restored:
            send_result(restored, "local", at=3)
            assert output(restored).finish == "failed"
            assert output(restored).steps[-1].content[0].call_id == "local"
            turn(restored, p.Prompt(messages=[user("Next")]), at=4)
            wire = json.loads(requests[-1].body)
            assert [row["role"] for row in wire["messages"]] == ["user", "assistant", "tool", "user"]
            assert wire["messages"][2] == {
                "role": "tool", "tool_call_id": "first", "content": "[omitted after a provider failure]",
            }
            assert [definition["function"]["name"] for definition in wire["tools"]] == ["lookup", "report"]


def test_skip_preserves_preexisting_assistant_greeting():
    prefilled = [
        user("Rules", "system"), user("Guidance", "developer"),
        user("Hello.", "assistant"), user("Original"),
    ]
    driver, requests = driver_for(calling(("first", "report")), answer(), answer(status=400), answer(),
                                  on_failure="skip")
    with driver:
        turn(driver, p.Prompt(messages=prefilled))
        turn(driver, tool_prompt("first"), at=2)
        turn(driver, p.Prompt(messages=[user("Rejected")]), at=3)
        assert output(driver).finish == "failed"
        turn(driver, p.Prompt(messages=[user("Next")]), at=4)
        assert [row["content"] for row in json.loads(requests[-1].body)["messages"]] == [
            "Rules", "Guidance", "Hello.", "Original", None, "Found it.", "Four.", "Next",
        ]


@pytest.mark.parametrize("finish", ["budget", "failed"])
def test_rollback_keeps_prompt_reset_in_effect(finish):
    usage = {"prompt_tokens": 2, "completion_tokens": 1}
    driver, _ = driver_for(answer(usage=usage), answer(status=400),
                                  token_budget=3 if finish == "budget" else None, on_failure="skip")
    with driver:
        turn(driver, p.Prompt(messages=[user("Old rules", "system"), user("Original")]))
        turn(driver, p.Prompt(reset=True, messages=[user("Discarded rules", "developer"), user("Bad")]), at=2)
        assert output(driver).finish == finish
        assert driver.state.history.entries == []


def test_skip_invalidates_input_baseline_before_later_trimming():
    reply = answer(text="OK", usage={"prompt_tokens": 1024, "completion_tokens": 1})
    driver, requests = driver_for(reply, answer(status=400), answer(), on_failure="skip",
                                  max_context_tokens=2048, max_output_tokens=4)
    with driver:
        turn(driver, p.Prompt(messages=[user("Old")]))
        assert (driver.state.history.last_input, driver.state.history.accounted) == (1024, 1)
        turn(driver, p.Prompt(messages=[user("Bad")]), at=2)
        assert output(driver).finish == "failed"
        assert (driver.state.history.last_input, driver.state.history.accounted) == (None, 0)
        turn(driver, p.Prompt(messages=[user("Next is longer!!")], max_output_tokens=1024), at=3)
        assert output(driver).meta["trimmed_turns"] == 0
        assert [row["content"] for row in json.loads(requests[-1].body)["messages"]] == [
            "Old", "OK", "Next is longer!!",
        ]


def test_budget_is_run_wide_across_reset_and_can_be_raised_on_derive():
    reply = answer(usage={"prompt_tokens": 2, "completion_tokens": 1})
    driver, requests = driver_for(reply, reply, reply, token_budget=6)
    with driver:
        turn(driver)
        turn(driver, p.Prompt(reset=True, messages=[user("Again")]), at=2)
        for at in (3, 4):
            turn(driver, p.Prompt(reset=True, messages=[user("No call")]), at=at)
            assert output(driver).message.content == []
            assert output(driver).usage is None
        assert [event.value.finish for event in driver.outputs(Agent.completion)] == [
            "stop", "stop", "budget", "budget",
        ]
        assert len(requests) == 2
        raised = replace(driver.component.config, token_budget=10)
        with driver.restored(driver.capture(), config=raised) as derived:
            turn(derived, p.Prompt(reset=True, messages=[user("Test.")]), at=5)
            assert output(derived).finish == "stop"
            assert json.loads(requests[-1].body)["messages"] == [{"role": "user", "content": "Test."}]
            assert derived.state.tokens_used == 9


def test_budget_refused_prompt_rolls_back_messages_and_tools_but_answers_previous_call():
    usage = {"prompt_tokens": 2, "completion_tokens": 1}
    driver, requests = driver_for(
        answer(calls=[("first", "report", "{}")], finish="tool_calls", usage=usage),
        answer(), token_budget=3,
    )
    result = p.PartToolResult(call_id="first", content=[p.PartText(text="Omit this.")], structured={"n": 1})
    with driver:
        turn(driver, p.Prompt(messages=[user("Original")], tools=[tool("report")]))
        turn(driver, p.Prompt(messages=[
            p.Message(role="tool", content=[result]), user("Skipped"),
        ], tools=[tool("refused")]), at=2)
        assert output(driver).finish == "budget"
        turn(driver, p.Prompt(messages=[user("Also skipped")]), at=3)
        assert output(driver).finish == "budget"
        assert len(requests) == 1
        raised = replace(driver.component.config, token_budget=100)
        with driver.restored(driver.capture(), config=raised) as derived:
            turn(derived, p.Prompt(messages=[user("Next")]), at=4)
            wire = json.loads(requests[-1].body)
            assert [row["content"] for row in wire["messages"]] == [
                "Original", "Four.", "[omitted: token budget used up]", "Next",
            ]
            assert [definition["function"]["name"] for definition in wire["tools"]] == ["report"]
            saved, = derived.state.history.entries[2].message.content
            assert saved.structured is sdk.ABSENT


def test_budget_refusal_does_not_trim_history():
    usage = {"prompt_tokens": 1024, "completion_tokens": 2}
    driver, requests = driver_for(answer(text="Old answer", usage=usage), answer(),
                                  token_budget=1026, max_context_tokens=1034, max_output_tokens=10)
    with driver:
        turn(driver, p.Prompt(messages=[user("Old question")]))
        turn(driver, p.Prompt(messages=[user("Longer question.")]), at=2)
        assert output(driver).finish == "budget"
        assert output(driver).meta["trimmed_turns"] == 0
        assert len(requests) == 1
        raised = replace(driver.component.config, token_budget=2048)
        with driver.restored(driver.capture(), config=raised) as derived:
            turn(derived, p.Prompt(messages=[user("Short")]), at=3)
            assert [row["content"] for row in json.loads(requests[-1].body)["messages"]] == [
                "Old question", "Old answer", "Short",
            ]


def test_budget_counts_estimated_reply_without_usage():
    driver, requests = driver_for(answer(), token_budget=2)
    with driver:
        turn(driver, p.Prompt(messages=[user("Four")]))
        assert output(driver).finish == "stop"
        assert output(driver).usage is None
        assert driver.evidence[-1]["usage_estimated"] is True
        turn(driver, at=2)
        assert output(driver).finish == "budget"
        assert len(requests) == 1


@pytest.mark.parametrize(("limit", "remaining"), [(0, 0), (1, 1), (2, 2)])
def test_budget_estimate_counts_images_after_limit(limit, remaining):
    images = [p.PartImage(data=sdk.Object(data, "image/png")) for data in (b"old", b"new")]
    driver, requests = driver_for(answer(), answer(), max_images_resent=limit, image_token_estimate=1000,
                                  system="Rules")
    with driver:
        turn(driver, p.Prompt(messages=[p.Message(role="user", content=images)]))
        first_usage = driver.state.tokens_used
        assert first_usage == 2000 + 2 + 2
        turn(driver, p.Prompt(messages=[user("Next")]), at=2)
        wire = json.loads(requests[1].body)["messages"][1]["content"]
        if isinstance(wire, str):
            notes, sent_images = wire.splitlines(), []
        else:
            notes = [part["text"] for part in wire if part["type"] == "text"]
            sent_images = [part for part in wire if part["type"] == "image_url"]
        assert len(sent_images) == remaining
        assert len(notes) == 2 - remaining
        assert all(note.startswith("[image omitted:") for note in notes)
        assert driver.evidence[-1]["usage_estimated"] is True
        assert driver.state.tokens_used - first_usage == 1000 * remaining + sum((len(text) + 3) // 4 for text in [
            "Rules", "Four.", "Next", "Four.", *notes,
        ])


@pytest.mark.parametrize(("bad", "policy"), [
    (answer(calls=[("first", "bad name", "{}")]), "skip"),
    (answer(calls=[("first", "x" * 129, "{}")]), "fail"),
    (answer(finish=None), "skip"),
    (answer(text="Also has text.", tool_calls={}), "skip"),
    (answer(tool_calls=[{"id": "first", "type": "custom", "function": {"name": "lookup", "arguments": "{}"}}]), "skip"),
    (answer(tool_calls=[{"id": "first"}]), "skip"),
    (answer(tool_calls=[{"id": "first", "type": "function", "function": {"name": "lookup"}}]), "skip"),
    (answer(calls=[("first", "lookup", "{}")], function_call={}), "skip"),
    (stream_reply({"choices": [{"delta": {"content": "Text"}, "finish_reason": []}]},
                  {"choices": [{"delta": {}, "finish_reason": "stop"}]}), "skip"),
])
def test_unusable_model_output_retries_then_applies_on_failure(bad, policy, waits):
    driver, requests = driver_for(bad, bad, stream=bad.body.startswith(b"data:"), on_failure=policy,
                                  retry=Retry(waits=["1"]))
    with driver:
        if policy == "skip":
            turn(driver)
            assert output(driver).finish == "failed"
        else:
            with pytest.raises(sdk.Fail) as error:
                turn(driver)
            assert error.value.code == "provider_unavailable"
        assert [row["fault"] for row in driver.evidence[0]["attempts"]] == ["invalid_reply"] * 2
        assert len(requests) == 2


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("type_fields", [{}, {"type": None}])
def test_tool_call_with_function_accepts_missing_type(stream, type_fields):
    call = {"id": "first", "function": {"name": "report", "arguments": '{"n":4}'}, **type_fields}
    if stream:
        reply = stream_reply({"choices": [{
            "delta": {"tool_calls": [{"index": 0, **call}]}, "finish_reason": "tool_calls",
        }]})
        follow_up = stream_reply({"choices": [{"delta": {"content": "Done."}, "finish_reason": "stop"}]})
    else:
        reply = answer(text=None, finish="tool_calls", tool_calls=[call])
        follow_up = answer()
    driver, requests = driver_for(reply, follow_up, stream=stream, on_failure="skip")
    with driver:
        turn(driver)
        assert output(driver).finish == "tool_calls"
        result, = output(driver).message.content
        assert (result.id, result.name, result.arguments) == ("first", "report", {"n": 4})
        assert len(requests) == 1
        turn(driver, tool_prompt("first"), at=2)
        assert output(driver).finish == "stop"
        replayed, = json.loads(requests[1].body)["messages"][1]["tool_calls"]
        assert replayed == {**call, "type": "function"}
        stored, = driver.state.history.entries[1].raw["tool_calls"]
        assert stored == ({key: value for key, value in call.items() if key != "type"} if stream else call)


def test_schema_tool_name_with_dot_passes_through_on_receipt():
    driver, requests = driver_for(calling(("first", "functions.lookup")), answer())
    with driver:
        turn(driver)
        assert output(driver).message.content[0].name == "functions.lookup"
        turn(driver, tool_prompt("first"), at=2)
        assert json.loads(requests[-1].body)["messages"][1]["tool_calls"][0]["function"]["name"] == "functions.lookup"


@pytest.mark.parametrize("provider_finish", ["stop", "length"])
def test_environment_calls_take_precedence_over_finish_and_format(provider_finish):
    response = answer(text=None, finish=provider_finish, calls=[("first", "lookup", "{}")])
    driver, _ = driver_for(response, response_format=p.ResponseFormat(kind="json_object"))
    with driver:
        turn(driver)
        assert output(driver).finish == "tool_calls"
        assert output(driver).parsed is sdk.ABSENT


@pytest.mark.parametrize(("mode", "environment_call", "error"), [
    ("mixed", True, None),
    ("budget", True, "token budget"), ("budget", False, "token budget"),
    ("tool_rounds", True, "round limit"), ("tool_rounds", False, "round limit"),
])
def test_terminal_attached_round_keeps_text_only_in_message(mode, environment_call, error):
    calls = [("second", "lookup", "{}")]
    if environment_call:
        calls.append(("environment", "report", "{}"))
    terminal = answer(text="Checking.", reasoning_content="Consider the inputs.", finish="tool_calls",
                      calls=calls, usage={"prompt_tokens": 1, "completion_tokens": 1})
    before_terminal = [calling(("first", "lookup"))] if error == "round limit" else []
    driver, _ = driver_for(*before_terminal, terminal, tools=[attached()],
                           max_tool_rounds=1, token_budget=2 if mode == "budget" else None)
    with driver:
        turn(driver, p.Prompt(response_format=p.ResponseFormat(kind="json_object")))
        if mode == "mixed":
            send_result(driver, "second")
        if before_terminal:
            send_result(driver)
        completion = output(driver)
        assert completion.finish == ("tool_calls" if environment_call else mode)
        reasoning, text, *environment = completion.message.content
        assert (reasoning.text, text.text) == ("Consider the inputs.", "Checking.")
        assert [call.id for call in environment] == (["environment"] if environment_call else [])
        attached_call, = completion.steps[-2].content
        assert attached_call.id == "second"
        result, = completion.steps[-1].content
        assert result.is_error == (error is not None)
        assert result.content[0].text == (error or "Local result.")


@pytest.mark.parametrize(("part", "tokens"), [
    (p.PartJson(value={"x": "abcd"}), 3),
    (p.PartToolCall(id="a", name="lookup", arguments={"x": "abcd"}), 3),
    (p.PartToolCall(id="a", name="lookup", invalid_arguments="123456789"), 3),
    (p.PartFile(data=sdk.Object(b"1234567"), filename="example.bin"), 3),
    (p.PartAudio(data=sdk.Object(b"1234567", "audio/wav")), 3),
    (p.PartImage(data=sdk.Object(b"fake", "image/png")), 7),
    (p.PartLink(url="https://assets.example/image", kind="image"), 7),
    (p.PartToolResult(call_id="a", content=[], structured={"x": "abcd"}), 3),
    (p.PartReasoning(opaque={"x": "abcd"}), 3),
])
def test_trim_estimate_counts_message_parts(part, tokens):
    assert estimate(p.Message(role="user", content=[part]), 7) == tokens


@pytest.mark.parametrize(("first_input", "trimmed"), [(1026, 1), (2, 0)])
def test_trimming_uses_last_reported_input_tokens(first_input, trimmed):
    first = answer(text="ok", usage={"prompt_tokens": first_input, "completion_tokens": 1})
    driver, requests = driver_for(first, answer(), max_context_tokens=1028, max_output_tokens=4)
    with driver:
        turn(driver, p.Prompt(messages=[user("Old")]))
        turn(driver, p.Prompt(messages=[user("New")]), at=2)
        assert output(driver).meta["trimmed_turns"] == trimmed
        assert len(json.loads(requests[-1].body)["messages"]) == (1 if trimmed else 3)


@pytest.mark.parametrize("role", ["system", "developer"])
def test_trimming_keeps_entire_current_prompt(role):
    driver, requests = driver_for(answer(text="a" * 4096), answer(), max_context_tokens=1029, max_output_tokens=5)
    with driver:
        turn(driver, p.Prompt(messages=[user("q" * 40)]))
        turn(driver, p.Prompt(messages=[
            user("New rules", role), user("First question " * 4), user("Last question"),
        ]), at=2)
        assert output(driver).meta["trimmed_turns"] == 1
        assert json.loads(requests[-1].body)["messages"] == [
            {"role": role, "content": "New rules"},
            {"role": "user", "content": "First question " * 4},
            {"role": "user", "content": "Last question"},
        ]


@pytest.mark.parametrize("reset", [False, True])
def test_trimming_keeps_only_the_original_leading_instructions(reset):
    target = 1024
    overhead = 974
    seed_usage = {"prompt_tokens": overhead + 3, "completion_tokens": 1}
    replies = [answer(usage=seed_usage)] + [answer(text="a" * 40)] * 12
    if reset:
        replies.insert(0, answer())
    driver, requests = driver_for(*replies, max_context_tokens=target + 10, max_output_tokens=10)
    with driver:
        if reset:
            turn(driver, p.Prompt(messages=[user("Old rules", "system"), user("Old question")]))
        turn(driver, p.Prompt(messages=[user("Rules", "system"), user("Seed")], reset=reset), at=2)
        for index in range(12):
            messages = [
                user(f"state {index} " + "s" * 20, "developer"),
                user(f"q{index} " + "q" * 40),
            ]
            turn(driver, p.Prompt(messages=messages), at=index + 3)

        for request in requests[-12:]:
            sent = json.loads(request.body)["messages"]
            assert overhead + sum((len(row["content"]) + 3) // 4 for row in sent) <= target
        assert [row["role"] for row in sent] == ["system", "developer", "user"]
        assert sent[0]["content"] == "Rules"
        assert sent[-2]["content"] == "state 11 " + "s" * 20
        assert driver.state.history.instructions == 1


def test_trim_then_rollback_does_not_reopen_the_leading_instructions():
    driver, requests = driver_for(answer(), answer(status=400), answer(), answer(),
                                  on_failure="skip", max_context_tokens=1034, max_output_tokens=10)
    with driver:
        turn(driver, p.Prompt(messages=[user("Rules", "system"), user("Original")]))
        turn(driver, p.Prompt(messages=[user("x" * 4096)]), at=2)
        assert output(driver).finish == "failed"
        assert [entry.message.role for entry in driver.state.history.entries] == ["system"]
        turn(driver, p.Prompt(messages=[user("State", "developer"), user("Original")]), at=3)
        turn(driver, p.Prompt(messages=[user("y" * 4096)]), at=4)
        sent = json.loads(requests[-1].body)["messages"]
        assert [row["role"] for row in sent] == ["system", "user"]


def test_trimming_is_not_repeated_between_attached_rounds():
    call = answer(text=None, finish="tool_calls", calls=[("first", "lookup", "{}")],
                  usage={"prompt_tokens": 1024, "completion_tokens": 1})
    driver, requests = driver_for(call, answer(), tools=[attached()],
                                  max_context_tokens=1028, max_output_tokens=4)
    with driver:
        turn(driver, p.Prompt(messages=[user("Old"), user("New")]))
        send_result(driver)
        messages = json.loads(requests[-1].body)["messages"]
        assert [row["role"] for row in messages] == ["user", "user", "assistant", "tool"]
        assert output(driver).meta["trimmed_turns"] == 0


@pytest.mark.parametrize("stream", [False, True])
def test_openrouter_cache_write_usage(stream):
    usage = {"prompt_tokens": 194, "completion_tokens": 2,
             "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 100}}
    reply = stream_reply({"choices": [{"delta": {"content": "Four."}, "finish_reason": "stop"}]},
                         {"choices": [], "usage": usage}) if stream else answer(usage=usage)
    driver, _ = driver_for(reply, stream=stream)
    with driver:
        turn(driver)
        assert output(driver).usage.cache_write_tokens == 100


@pytest.mark.parametrize("bad_usage", [
    {}, [], {"prompt_tokens": None, "completion_tokens": 1},
    {"prompt_tokens": True, "completion_tokens": 1}, {"prompt_tokens": 1, "completion_tokens": -1},
    {"prompt_tokens": 1, "completion_tokens": 1, "prompt_tokens_details": []},
    {"prompt_tokens": 1, "completion_tokens": 1, "completion_tokens_details": {"reasoning_tokens": "1"}},
])
@pytest.mark.parametrize("stream", [False, True])
def test_malformed_usage_is_not_a_reply_failure(bad_usage, stream, waits):
    reply = stream_reply({"choices": [{"delta": {"content": "Four."}, "finish_reason": "stop"}]},
                         {"choices": [], "usage": bad_usage}) if stream else answer(usage=bad_usage)
    driver, requests = driver_for(reply, reply, stream=stream, retry=Retry(waits=["1"]), on_failure="skip")
    with driver:
        turn(driver)
        assert output(driver).finish == "stop"
        assert output(driver).usage is None
        assert driver.evidence[-1]["invalid_usage"] is True
        assert driver.evidence[-1]["usage_estimated"] is True
        assert len(requests) == 1 and waits == []


@pytest.mark.parametrize("arguments", ["", " \t"])
def test_blank_arguments_dispatch_attached_call(arguments):
    response = answer(text=None, finish="tool_calls", calls=[("first", "lookup", arguments)])
    driver, requests = driver_for(response, answer(), tools=[attached()])
    with driver:
        turn(driver)
        call, = driver.outputs(Agent.tool_call)
        assert call.value.arguments == {}
        send_result(driver)
        assert json.loads(requests[-1].body)["messages"][1]["tool_calls"][0]["function"]["arguments"] == arguments
        assert output(driver).finish == "stop"


def test_length_with_response_format_stays_length():
    driver, _ = driver_for(answer(text='{"n":', finish="length"),
                           response_format=p.ResponseFormat(kind="json_object"))
    with driver:
        turn(driver)
        assert output(driver).finish == "length"
        assert output(driver).parsed is sdk.ABSENT


def test_text_and_json_parts_use_deepseek_compatible_strings():
    # DeepSeek's archived request spec uses strings for system content and non-null assistant content.
    parts = [p.PartText(text="Compare"), p.PartJson(value={"a": 1}), p.PartText(text="and answer")]
    roles = ["system", "developer", "user", "assistant"]
    messages = [p.Message(role=role, content=parts) for role in roles]
    messages.append(p.Message(role="assistant", content=[
        *parts, p.PartToolCall(id="first", name="lookup", arguments={}),
    ]))
    messages.append(p.Message(role="tool", content=[p.PartToolResult(call_id="first", content=parts)]))
    driver, requests = driver_for(answer())
    with driver:
        turn(driver, p.Prompt(messages=messages))
        wire = json.loads(requests[0].body)["messages"]
        assert [row["role"] for row in wire] == [*roles, "assistant", "tool"]
        assert all(row["content"] == 'Compare\n{"a":1}\nand answer' for row in wire)


def test_replayed_assistant_content_array_uses_string_and_keeps_reasoning():
    raw_content = [
        {"type": "text", "text": "First"}, {"type": "text", "text": "Second"},
        {"type": "refusal", "refusal": "Declined."},
    ]
    reply = answer(text=raw_content, reasoning_content="Check the inputs.")
    driver, requests = driver_for(reply, answer())
    with driver:
        turn(driver)
        turn(driver, at=2)
        assert json.loads(requests[-1].body)["messages"][1] == {
            "role": "assistant", "content": "First\nSecond", "reasoning_content": "Check the inputs.",
            "refusal": "Declined.",
        }
        assert driver.state.history.entries[1].raw["content"] == raw_content


def test_replayed_assistant_content_array_preserves_provider_specific_parts():
    raw_content = [
        {"type": "thinking", "thinking": [{"type": "text", "text": "Provider thought"}]},
        {"type": "text", "text": "Result."},
        {"type": "refusal", "refusal": "Declined."},
    ]
    reply = answer(text=raw_content, reasoning_details=[{"type": "reasoning.encrypted", "data": "opaque"}])
    driver, requests = driver_for(reply, answer())
    with driver:
        turn(driver)
        turn(driver, at=2)
        replayed = json.loads(requests[-1].body)["messages"][1]
        assert replayed == json.loads(reply.body)["choices"][0]["message"]
        assert driver.state.history.entries[1].raw["content"] == raw_content


@pytest.mark.parametrize("usage", [None, {"prompt_tokens": 3, "completion_tokens": 1100}])
def test_trimming_counts_provider_specific_content_array_parts(usage):
    raw_content = [{"type": "thinking", "thinking": [{"type": "text", "text": "t" * 4400}]},
                   {"type": "text", "text": "Result."}]
    driver, requests = driver_for(answer(text=raw_content, usage=usage), answer(),
                                  max_context_tokens=1034, max_output_tokens=10)
    with driver:
        turn(driver)
        turn(driver, p.Prompt(messages=[user("Next")]), at=2)
        assert output(driver).meta["trimmed_turns"] == 1
        assert json.loads(requests[-1].body)["messages"] == [{"role": "user", "content": "Next"}]


def test_budget_estimate_counts_provider_specific_parts_in_reply_and_replay():
    thinking = {"type": "thinking", "thinking": "é" * 41}
    serialized = json.dumps(thinking, ensure_ascii=False, separators=(",", ":"))
    thinking_cost = (len(serialized) + 3) // 4
    reply = answer(text=[thinking, {"type": "text", "text": "Okay"}])
    driver, _ = driver_for(reply, answer(text="Done"))
    with driver:
        turn(driver, p.Prompt(messages=[user("Test")]))
        assert driver.state.tokens_used == 2 + thinking_cost
        turn(driver, p.Prompt(messages=[user("Next")]), at=2)
        assert driver.state.tokens_used == 6 + 2 * thinking_cost


def test_environment_results_must_precede_other_follow_up_messages():
    driver, requests = driver_for(calling(("first", "lookup"), ("second", "report")), answer())
    with driver:
        turn(driver)
        messages = [*tool_prompt("first").messages, user("Interjection"), *tool_prompt("second").messages]
        with pytest.raises(sdk.Fail) as error:
            turn(driver, p.Prompt(messages=messages), at=2)
        assert error.value.code == "tool_results_first"
        assert len(requests) == 1


@pytest.mark.parametrize(("role", "part"), [
    *((role, part) for role in ("system", "developer", "assistant") for part in (
        p.PartImage(data=sdk.Object(b"fake", "image/png")),
        p.PartAudio(data=sdk.Object(b"fake", "audio/wav")),
        p.PartFile(data=sdk.Object(b"fake"), filename="example.bin"),
        p.PartLink(url="https://assets.example/image", kind="image"),
    )),
    ("user", p.PartLink(url="https://assets.example/document", kind="file")),
])
def test_unsupported_chat_media_is_refused_before_fetch(role, part):
    driver, requests = driver_for(answer(), allow_links=True)
    with driver:
        with pytest.raises(sdk.Fail) as error:
            turn(driver, p.Prompt(messages=[p.Message(role=role, content=[part])]))
        assert error.value.code == "unsupported_part"
        assert requests == []


def test_tool_message_name_is_omitted_and_recorded_as_a_loss():
    driver, requests = driver_for(calling(("first", "lookup")), answer())
    with driver:
        turn(driver)
        prompt = tool_prompt("first")
        turn(driver, replace(prompt, messages=[replace(prompt.messages[0], name="speaker")]), at=2)
        assert json.loads(requests[-1].body)["messages"][-1] == {
            "role": "tool", "tool_call_id": "first", "content": "Found it.",
        }
        assert driver.evidence[-1]["wire_losses"] == ["tool_message_name"]
