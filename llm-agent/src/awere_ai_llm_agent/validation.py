"""Restrictions the neutral message schemas leave to the consumer."""

from urllib.parse import urlsplit

import awere_sdk as sdk

from .external.awere_ai_messages_prompt_v1_0 import (
    PartAudio, PartFile, PartImage, PartLink, PartReasoning, PartRefusal, PartText,
    PartToolCall, PartToolResult, ToolChoiceRequired, ToolChoiceTool,
)
from .wire import REGISTRY, anthropic_messages
from .wire.chat_completions import AUDIO_FORMAT


THINKING_BUDGET_ERROR = "reasoning.budget_tokens must be at least 1024 and below max_output_tokens"
FORCED_THINKING_ERROR = "Anthropic manual thinking cannot be combined with a forced tool choice"


def valid_thinking_budget(budget, output_limit):
    return budget is None or output_limit is not None and 1024 <= budget < output_limit


def check_anthropic_settings(config, prompt):
    if prompt.response_format is not None and prompt.response_format.kind == "json_object":
        raise sdk.Fail("Anthropic Messages requires a JSON schema", code="invalid_response_format")
    reasoning = config.reasoning
    if reasoning is None:
        return
    if not valid_thinking_budget(reasoning.budget_tokens, prompt.max_output_tokens or config.max_output_tokens):
        raise sdk.Fail(THINKING_BUDGET_ERROR, code="invalid_reasoning_budget")
    if reasoning.budget_tokens is not None and isinstance(prompt.tool_choice, (ToolChoiceRequired, ToolChoiceTool)):
        raise sdk.Fail(FORCED_THINKING_ERROR, code="tool_choice_with_thinking")


def check_tool_name(name, config):
    if not REGISTRY[config.api].TOOL_NAME.fullmatch(name):
        raise sdk.Fail(f"Invalid tool name {name!r} for {config.api}", code="invalid_tool_name")


def _check_link(part, config):
    if not config.allow_links:
        raise sdk.Fail("Link parts require allow_links", code="link_not_allowed")
    try:
        url = urlsplit(part.url)
        valid = url.scheme == "https" and url.hostname and not url.username and not url.password
    except ValueError:
        valid = False
    if not valid or any(char.isspace() for char in part.url):
        raise sdk.Fail("Link parts require an absolute HTTPS URL", code="link_not_allowed")


def check_tool_content(parts, config):
    for part in parts:
        if isinstance(part, (PartToolCall, PartToolResult, PartReasoning)):
            raise sdk.Fail("Tool results cannot contain calls, results or reasoning",
                           code="invalid_tool_result")
        _check_part(part, config)
        if config.api == "anthropic_messages":
            continue
        if isinstance(part, (PartAudio, PartFile)):
            raise sdk.Fail("This part cannot be sent in a Chat Completions tool result",
                           code="unsupported_part")
        if isinstance(part, PartImage) or isinstance(part, PartLink) and part.kind == "image":
            if config.tool_images == "refuse":
                raise sdk.Fail("Tool result images are disabled", code="unsupported_part")


def _check_part(part, config):
    anthropic = config.api == "anthropic_messages"
    if isinstance(part, PartToolCall):
        if (part.arguments is None) == (part.invalid_arguments is None):
            raise sdk.Fail("A tool call needs exactly one arguments field", code="invalid_tool_arguments")
        if anthropic:
            anthropic_messages.check_call_id(part.id)
            if part.arguments is None:
                raise sdk.Fail("Anthropic tool inputs must be objects", code="invalid_tool_arguments")
        else:
            check_tool_name(part.name, config)
    elif isinstance(part, PartToolResult):
        if anthropic:
            anthropic_messages.check_call_id(part.call_id)
        check_tool_content(part.content, config)
    elif isinstance(part, PartLink):
        if not anthropic and part.kind == "file":
            raise sdk.Fail("Chat Completions requires inline data for files", code="unsupported_part")
        _check_link(part, config)
        if part.kind == "file" and part.media_type not in (None, "application/pdf"):
            raise sdk.Fail("Anthropic document URLs must point to a PDF", code="unsupported_part")
    elif isinstance(part, PartAudio):
        if anthropic:
            raise sdk.Fail("Anthropic Messages does not carry audio", code="unsupported_part")
        if part.data.media_type not in AUDIO_FORMAT:
            raise sdk.Fail("Chat Completions audio must be WAV or MP3", code="unsupported_part")
    elif anthropic and isinstance(part, PartImage) and part.data.media_type not in anthropic_messages.IMAGE_TYPES:
        raise sdk.Fail("Unsupported Anthropic image media type", code="unsupported_part")
    elif anthropic and isinstance(part, PartFile):
        if (part.media_type or part.data.media_type) not in anthropic_messages.DOCUMENT_TYPES:
            raise sdk.Fail("Anthropic documents must be PDF or plain text", code="unsupported_part")


def check_message(message, config):
    if message.role == "tool" and not message.content:
        raise sdk.Fail("Empty tool message", code="empty_message")
    if message.role in ("user", "system", "developer") and not any(
        not isinstance(part, PartText) or part.text.strip() for part in message.content
    ):
        raise sdk.Fail(f"Empty {message.role} message", code="empty_message")
    for part in message.content:
        if isinstance(part, (PartReasoning, PartRefusal, PartToolCall)) and message.role != "assistant":
            raise sdk.Fail("Only assistant messages carry reasoning, refusals or calls", code="invalid_role")
        if isinstance(part, PartToolResult) and message.role != "tool":
            raise sdk.Fail("Only tool messages carry tool results", code="invalid_role")
        if message.role == "tool" and not isinstance(part, PartToolResult):
            raise sdk.Fail("A wire tool message needs a tool result", code="unsupported_part")
        if message.role in ("system", "developer", "assistant") and isinstance(
            part, (PartImage, PartAudio, PartFile, PartLink)
        ):
            raise sdk.Fail(f"{config.api} does not carry media in {message.role} messages",
                           code="unsupported_part")
        _check_part(part, config)
