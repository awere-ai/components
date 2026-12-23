"""Provider wire interface and registry."""

import re
from collections.abc import Collection
from dataclasses import dataclass
from typing import Protocol

import awere_sdk as sdk

from ..external.awere_ai_messages_completion_v1_0 import Usage
from ..external.awere_ai_messages_prompt_v1_0 import Message, Prompt
from ..history import Entry
from ..schemas import Config


def tool_input_schema(schema):
    if "type" not in schema:
        return {**schema, "type": "object"}
    kind = schema["type"]
    if kind != "object" and not (isinstance(kind, list) and "object" in kind):
        raise sdk.Fail("Tool input schemas must include type object", code="invalid_tool_schema")
    return schema


def fill_call_ids(
    ids: list[str | None], used: Collection[str], count: int,
) -> tuple[list[str], int, tuple[str, ...]]:
    """Reserve incoming IDs before generating replacements within this reply."""
    incoming = set(ids)
    assigned = set()
    result, filled = [], []
    for call_id in ids:
        if not call_id or call_id in used or call_id in assigned:
            while True:
                count += 1
                call_id = f"awere_{count}"
                if call_id not in used and call_id not in incoming:
                    break
            filled.append(call_id)
        assigned.add(call_id)
        result.append(call_id)
    return result, count, tuple(filled)


@dataclass
class Reply:
    message: Message
    finish: str
    usage: Usage | None
    model: str | None
    raw: dict | list[dict]
    invalid_usage: bool = False
    continue_turn: bool = False
    wire_notes: tuple[str, ...] = ()
    call_id_count: int = 0
    filled_call_ids: tuple[str, ...] = ()
    provider_finish: str | None = None
    input_transformations: list[sdk.JsonValue] | None = None
    thinking_prefix_edited: bool = False


class Wire(Protocol):
    TOOL_NAME: re.Pattern[str]
    CALL_ID: re.Pattern[str] | None

    def headers(self, config: Config) -> dict[str, str]: ...

    def request(
        self, history: list[Entry], prompt: Prompt, config: Config, *, leading_instructions: int | None = None,
    ) -> tuple[dict, list[str]]: ...

    def parse(self, body: bytes, *, used_ids: Collection[str] = (), call_id_count: int = 0) -> Reply: ...

    def parse_stream(self, body: bytes, *, used_ids: Collection[str] = (), call_id_count: int = 0) -> Reply: ...


from . import anthropic_messages, chat_completions

REGISTRY: dict[str, Wire] = {
    chat_completions.API: chat_completions,
    anthropic_messages.API: anthropic_messages,
}

RESERVED = {codec.API: codec.reserved for codec in (chat_completions, anthropic_messages)}
