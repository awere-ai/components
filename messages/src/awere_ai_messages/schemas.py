"""The seven AWERE schema documents for LLM conversations and envelopes."""

from __future__ import annotations

from typing import Annotated, Literal

import awere_sdk as sdk


type Name = Annotated[str, sdk.Pattern(r"[A-Za-z0-9][A-Za-z0-9._-]*")]
type ToolName = Annotated[str, sdk.Pattern(r"[A-Za-z0-9_.-]{1,128}")]
type Image = Annotated[
    sdk.Object,
    sdk.MediaTypes(
        "image/avif",
        "image/bmp",
        "image/gif",
        "image/heic",
        "image/heif",
        "image/jpeg",
        "image/png",
        "image/svg+xml",
        "image/tiff",
        "image/webp",
    ),
]
# IANA-registered names, plus the unregistered spellings in common use
# (aiff, mp3, wav, webm and their x- forms).
type Audio = Annotated[
    sdk.Object,
    sdk.MediaTypes(
        "audio/aac",
        "audio/aiff",
        "audio/flac",
        "audio/mp3",
        "audio/mp4",
        "audio/mpeg",
        "audio/ogg",
        "audio/wav",
        "audio/wave",
        "audio/webm",
        "audio/x-aiff",
        "audio/x-wav",
    ),
]
# Logical time as AWERE writes a duration: n or n/d, reduced, in seconds.
type Time = Annotated[str, sdk.Pattern(r"(0|[1-9][0-9]*)(/[1-9][0-9]*)?")]
type Id = Annotated[str, sdk.MinLength(1)]
type File = Annotated[
    sdk.Object,
    sdk.MediaTypes(
        "application/json",
        "application/octet-stream",
        "application/pdf",
        "text/csv",
        "text/html",
        "text/markdown",
        "text/plain",
    ),
]


class Part(sdk.Union, by="type"):
    pass


class TextPart(Part, variant="text"):
    text: str


class ImagePart(Part, variant="image"):
    data: Image
    detail: Literal["auto", "low", "high"] | None = None


class AudioPart(Part, variant="audio"):
    data: Audio


class FilePart(Part, variant="file"):
    data: File
    filename: Annotated[str, sdk.MinLength(1)]
    media_type: str | None = None


class JsonPart(Part, variant="json"):
    value: sdk.JsonValue


class LinkPart(Part, variant="link"):
    # Any absolute URI; which schemes are allowed is the consumer's policy.
    url: Annotated[str, sdk.Pattern(r"[A-Za-z][A-Za-z0-9+.-]*:.+")]
    kind: Literal["image", "file"]
    media_type: str | None = None


class ReasoningPart(Part, variant="reasoning"):
    text: str | None = None
    opaque: sdk.JsonValue | sdk.Absent = sdk.ABSENT
    origin: str | None = None


class RefusalPart(Part, variant="refusal"):
    text: str


class ToolCallPart(Part, variant="tool_call"):
    id: Id
    name: ToolName
    arguments: dict[str, sdk.JsonValue] | None = None
    invalid_arguments: str | None = None


class ToolResultPart(Part, variant="tool_result"):
    call_id: Id
    content: list[Part]
    structured: sdk.JsonValue | sdk.Absent = sdk.ABSENT
    is_error: bool = False


@sdk.schema(id="awere-ai.messages.message", version="1.0")
class Message(sdk.Struct):
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: list[Part]
    name: Name | None = None


@sdk.schema(id="awere-ai.messages.tool", version="1.0")
class ToolDefinition(sdk.Struct):
    name: ToolName
    title: str | None = None
    description: str | None = None
    input_schema: dict[str, sdk.JsonValue]
    output_schema: dict[str, sdk.JsonValue] | None = None
    strict: bool | None = None
    annotations: sdk.JsonValue | sdk.Absent = sdk.ABSENT


class ToolChoice(sdk.Union, by="mode"):
    pass


class AutoToolChoice(ToolChoice, variant="auto"):
    pass


class NoneToolChoice(ToolChoice, variant="none"):
    pass


class RequiredToolChoice(ToolChoice, variant="required"):
    pass


class NamedToolChoice(ToolChoice, variant="tool"):
    name: ToolName


class ResponseFormat(sdk.Struct):
    kind: Literal["json_schema", "json_object"]
    name: ToolName | None = None
    schema: dict[str, sdk.JsonValue] | None = None
    strict: bool = True


@sdk.schema(id="awere-ai.messages.prompt", version="1.0")
class Prompt(sdk.Struct):
    id: Id | None = None
    reset: bool = False
    messages: list[Message] = []
    tools: list[ToolDefinition] | None = None
    tool_choice: ToolChoice | None = None
    parallel_tool_calls: bool | None = None
    response_format: ResponseFormat | None = None
    max_output_tokens: Annotated[int, sdk.Min(1)] | None = None
    state: sdk.JsonValue | sdk.Absent = sdk.ABSENT


class Usage(sdk.Struct):
    input_tokens: Annotated[int, sdk.Min(0)]
    output_tokens: Annotated[int, sdk.Min(0)]
    cached_input_tokens: Annotated[int, sdk.Min(0)] | None = None
    cache_write_tokens: Annotated[int, sdk.Min(0)] | None = None
    reasoning_tokens: Annotated[int, sdk.Min(0)] | None = None


@sdk.schema(id="awere-ai.messages.completion", version="1.0")
class Completion(sdk.Struct):
    prompt_id: Id | None = None
    message: Message
    steps: list[Message] = []
    finish: Literal[
        "stop",
        "length",
        "tool_calls",
        "content_filter",
        "refusal",
        "tool_rounds",
        "budget",
        "invalid_output",
        "failed",
    ]
    parsed: sdk.JsonValue | sdk.Absent = sdk.ABSENT
    usage: Usage | None = None
    model: str | None = None
    meta: sdk.JsonValue | sdk.Absent = sdk.ABSENT


@sdk.schema(id="awere-ai.messages.tool-call", version="1.0")
class ToolCall(sdk.Struct):
    call_id: Id
    name: ToolName
    arguments: dict[str, sdk.JsonValue]


@sdk.schema(id="awere-ai.messages.tool-result", version="1.0")
class ToolResult(sdk.Struct):
    call_id: Id
    content: list[Part]
    structured: sdk.JsonValue | sdk.Absent = sdk.ABSENT
    is_error: bool = False


class Address(sdk.Union, by="kind"):
    pass


class DirectAddress(Address, variant="direct"):
    members: Annotated[list[Name], sdk.MinLength(1)]


class ChannelAddress(Address, variant="channel"):
    channel: Name


@sdk.schema(id="awere-ai.messages.envelope", version="1.0")
class Envelope(sdk.Struct):
    id: Id
    sender: Name
    to: Address
    time: Time
    content: list[Part]
    reply_to: Id | None = None
