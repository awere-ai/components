"""Tool schema translation and validation for both APIs."""

import json
from dataclasses import replace

import awere_sdk as sdk
import pytest

from awere_ai_llm_agent.agent import Agent
from awere_ai_llm_agent.schemas import AttachedTool
from dialect_support import body, both_apis, request, row, text, tool_wire
from test_agent import answer as chat_answer, bind_open, config, driver_for, p, tool, turn, user
from test_anthropic import an_driver, answer, wire


@pytest.mark.parametrize("strict", [False, True])
def test_anthropic_strict_tool_definition(strict):
    driver, requests = an_driver(answer())
    with driver:
        turn(driver, p.Prompt(messages=[user("Question")], tools=[replace(tool("lookup"), strict=strict)]))
        assert request(requests) == body(row("user", text("Question")), tools=[tool_wire(strict=strict)])
        assert driver.evidence[-1]["wire_losses"] == []


@pytest.mark.parametrize("api", ["chat_completions", wire.API])
def test_both_apis_default_tool_schema_to_object(api):
    reply = answer() if api == wire.API else chat_answer()
    schema = {"properties": {"tag": {"type": "string"}}}
    definitions = [p.ToolDefinition(name=name, input_schema=schema) for name in ("local", "remote")]
    driver, requests = driver_for(
        reply, tools=[AttachedTool(tool=definitions[0], instance="local-tool")], **both_apis(api),
    )
    with driver:
        turn(driver, p.Prompt(messages=[user("Read the tag.")], tools=definitions[1:]))
    tools = json.loads(requests[0].body)["tools"]
    sent = ([tool["input_schema"] for tool in tools] if api == wire.API
            else [tool["function"]["parameters"] for tool in tools])
    assert sent == [{**schema, "type": "object"}] * 2
    assert "type" not in definitions[0].input_schema and "type" not in definitions[1].input_schema


@pytest.mark.parametrize("api", ["chat_completions", wire.API])
@pytest.mark.parametrize("source", ["attached", "environment"])
@pytest.mark.parametrize("schema_type", [["null", "object"], ["object"]])
def test_tool_schema_type_list_on_the_wire(api, source, schema_type):
    reply = answer() if api == wire.API else chat_answer()
    properties = {"tag": {"type": ["string", "null"]}}
    definition = p.ToolDefinition(name="lookup", input_schema={"type": schema_type, "properties": properties})
    attached_tools = [AttachedTool(tool=definition, instance="local-tool")] if source == "attached" else []
    environment_tools = [definition] if source == "environment" else None
    driver, requests = driver_for(reply, tools=attached_tools, **both_apis(api))
    with driver:
        turn(driver, p.Prompt(messages=[user("Read the tag.")], tools=environment_tools))
        sent, = json.loads(requests[0].body)["tools"]
        if api == wire.API:
            assert sent["input_schema"] == {"type": "object", "properties": properties}
            assert driver.evidence[0]["wire_losses"] == ["tool_schema_narrowed"]
        else:
            assert sent["function"]["parameters"] == {"type": schema_type, "properties": properties}
            assert driver.evidence[0]["wire_losses"] == []
        assert definition.input_schema == {"type": schema_type, "properties": properties}


@pytest.mark.parametrize("api", ["chat_completions", wire.API])
@pytest.mark.parametrize("schema_type", ["array", None, ["array", "null"]])
def test_both_apis_reject_non_object_tool_schemas_in_config(api, schema_type):
    tool = p.ToolDefinition(name="lookup", input_schema={"type": schema_type})
    with pytest.raises(sdk.Invalid, match="invalid_tool_schema") as config_error:
        Agent().check_config(config(tools=[AttachedTool(tool=tool, instance="local-tool")], **both_apis(api)))
    assert config_error.value.pointer == "/tools/0/tool/input_schema/type"


@pytest.mark.parametrize("api", ["chat_completions", wire.API])
@pytest.mark.parametrize("schema_type", ["array", None, ["array", "null"]])
def test_both_apis_reject_non_object_tool_schemas_at_prompt(api, schema_type):
    tool = p.ToolDefinition(name="lookup", input_schema={"type": schema_type})
    driver, requests = driver_for(**both_apis(api))
    with driver, pytest.raises(sdk.Fail) as prompt_error:
        turn(driver, p.Prompt(messages=[user("Read the tag.")], tools=[tool]))
    assert prompt_error.value.code == "invalid_tool_schema"
    assert requests == []
