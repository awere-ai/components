"""Public configuration for the LLM agent."""

from functools import cached_property
from typing import Annotated, Literal

import awere_sdk as sdk

from .external.awere_ai_messages_prompt_v1_0 import Name, ResponseFormat, ToolDefinition

type Duration = Annotated[str, sdk.Pattern(r"[0-9]+(/[0-9]*[1-9][0-9]*)?")]
type Positive = Annotated[int, sdk.Min(1)]
type Nonnegative = Annotated[int, sdk.Min(0)]
type TrimFraction = Annotated[str, sdk.Pattern(r"[0-9]*\.[0-9]+")]


class Retry(sdk.Struct):
    waits: list[Duration] | None = None
    retry_after_cap: Duration = "120"
    uncertain: bool = False


class Reasoning(sdk.Struct):
    effort: Annotated[str, sdk.Pattern("[a-z]+")] | None = None
    budget_tokens: Positive | None = None


class Cache(sdk.Struct):
    system: bool = False
    tools: bool = False
    auto: bool = False
    ttl: Literal["5m", "1h"] = "5m"


class AnthropicMessages(sdk.Struct):
    version: str = "2026-10-21"
    beta: list[str] = []
    system_messages: Literal["inline", "refuse"] = "inline"
    drop_mismatched_thinking: bool = False
    cache: Cache | None = None


class ChatCompletions(sdk.Struct):
    token_field: Literal["max_completion_tokens", "max_tokens"] = "max_completion_tokens"
    seed: int | None = None
    stream_usage: bool = True
    tool_images: Literal["follow_up_user", "refuse"] = "follow_up_user"


class AttachedTool(sdk.Struct):
    tool: ToolDefinition
    instance: Name


@sdk.schema(id="awere-ai.llm-agent.config", version="1.0")
class Config(sdk.Struct):
    """Agent behavior and settings for the selected dialect."""

    api: Literal["chat_completions", "anthropic_messages"]
    model: Annotated[str, sdk.MinLength(1)]
    max_context_tokens: Positive
    path: str | None = None
    scheme: Literal["https", "http"] = "https"
    port: Annotated[int, sdk.Min(1), sdk.Max(65535)] | None = None
    expect_model: list[str] | None = None
    system: str | None = None
    max_output_tokens: Positive | None = None
    output_reserve: Positive = 4096
    trim_to: TrimFraction = "0.7"
    temperature: float | None = None
    top_p: float | None = None
    stop: sdk.JsonValue | sdk.Absent = sdk.ABSENT
    reasoning: Reasoning | None = None
    response_format: ResponseFormat | None = None
    stream: bool = False
    extra_body: dict[str, sdk.JsonValue] = {}
    max_images_resent: Nonnegative = 4
    image_token_estimate: Nonnegative = 1000
    tools: list[AttachedTool] = []
    max_tool_rounds: Nonnegative = 8
    tool_timeout: Duration = "60"
    allow_links: bool = False
    retry: Retry | None = None
    token_budget: Nonnegative | None = None
    on_failure: Literal["fail", "skip"] = "fail"
    anthropic_messages: AnthropicMessages | None = None
    chat_completions: ChatCompletions | None = None

    @cached_property
    def anthropic_settings(self) -> AnthropicMessages:
        return self.anthropic_messages or AnthropicMessages()

    @cached_property
    def chat_settings(self) -> ChatCompletions:
        return self.chat_completions or ChatCompletions()

    @property
    def endpoint_path(self) -> str:
        if self.path is not None:
            return self.path
        return "/v1/chat/completions" if self.api == "chat_completions" else "/v1/messages"
