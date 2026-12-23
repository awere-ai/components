"""Public room and echo configuration."""

from typing import Annotated, Literal

import awere_sdk as sdk

from .external.awere_ai_messages_envelope_v1_0 import Address, Name

type Duration = Annotated[str, sdk.Pattern(r"(0|[1-9][0-9]*)(/[1-9][0-9]*)?")]


class Channel(sdk.Struct):
    name: Name
    members: sdk.JsonValue
    topic: str | None = None


class Opening(sdk.Struct):
    sender: Name
    to: Address
    text: str


LIMITS = ("max_turns", "max_turns_per_member", "max_messages", "max_posts", "max_text")


@sdk.schema(id="awere-ai.chat-room.config", version="1.0")
class Config(sdk.Struct):
    members: Annotated[list[Name], sdk.MaxLength(64)]
    channels: list[Channel] = []
    direct: bool = False
    posting: Literal["text", "tools"] = "text"
    post_to: Address | None = None
    tool_choice: sdk.JsonValue = "auto"
    data_schema: sdk.JsonValue | sdk.Absent = sdk.ABSENT
    unprompted: bool = False
    opening: list[Opening] = []
    first: list[Name] | None = None
    policy: Literal["reactive", "round_robin"] = "reactive"
    order: list[Name] | None = None
    rounds: int = 5
    latency: Duration = "0"
    max_turns: int = 100
    max_turns_per_member: int = 20
    max_messages: int = 200
    max_posts: int = 4
    max_text: int = 4096


@sdk.schema(id="awere-ai.chat-room.echo-config", version="1.0")
class EchoConfig(sdk.Struct):
    template: str = "{you} heard {n} message(s)"
    leave_after: int | None = None
    strict: bool = True
