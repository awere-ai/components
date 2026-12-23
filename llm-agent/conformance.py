"""Check an unbound agent and its handling of a stray tool result."""

import awere_sdk as sdk

from awere_ai_llm_agent.agent import Agent
from awere_ai_llm_agent.external.awere_ai_messages_tool_result_v1_0 import ToolResult
from awere_ai_llm_agent.schemas import Config

scenario = sdk.Scenario(
    Agent, config=Config(api="chat_completions", model="example-model", max_context_tokens=8192),
    end=2, deterministic=True,
    injections=[sdk.inject(Agent.tool_result, ToolResult(call_id="stray", content=[]), at=1)],
)
