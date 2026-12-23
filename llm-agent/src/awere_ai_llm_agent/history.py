"""Conversation entries, complete-exchange trimming and image limits."""

import json
from dataclasses import dataclass, field, replace
from fractions import Fraction

import awere_sdk as sdk

from .external.awere_ai_messages_prompt_v1_0 import (
    Message, PartAudio, PartFile, PartImage, PartJson, PartLink, PartReasoning,
    PartRefusal, PartText, PartToolCall, PartToolResult,
)
from .schemas import Config

INSTRUCTIONS = ("system", "developer")
THINKING_BLOCKS = ("thinking", "redacted_thinking")


@dataclass
class Entry:
    message: Message
    raw: dict | list[dict] | None = None
    api: str | None = None
    model: str | None = None
    neutral_only: bool = False
    images_sent: bool = False
    system_folded: bool = False

    def replays_raw(self, api: str, model: str) -> bool:
        return (self.raw is not None and not self.neutral_only and self.api == api
                and (api == "anthropic_messages" or self.model == model))

    def call_ids(self):
        return (part.id for part in self.message.content if isinstance(part, PartToolCall))


def rewrite_call_ids(message: Message, aliases: dict[str, str]) -> Message:
    if not aliases:
        return message
    content = []
    for part in message.content:
        if isinstance(part, PartToolCall) and part.id in aliases:
            part = replace(part, id=aliases[part.id])
        elif isinstance(part, PartToolResult) and part.call_id in aliases:
            part = replace(part, call_id=aliases[part.call_id])
        content.append(part)
    return replace(message, content=content)


@dataclass
class History:
    entries: list[Entry] = field(default_factory=list)
    last_input: int | None = None
    accounted: int = 0
    instructions: int = 0
    instructions_closed: bool = False
    system: str | None = None
    thinking_floor: int = 0
    thinking_floor_reason: str | None = None

    def raise_thinking_floor(self, reason: str) -> None:
        self.thinking_floor = self.assistant_count()
        self.thinking_floor_reason = reason

    def assistant_count(self) -> int:
        return sum(entry.message.role == "assistant" for entry in self.entries)

    def request_entries(self, config: Config) -> tuple[list[Entry], int]:
        if config.api != "anthropic_messages" or not self.thinking_floor:
            return self.entries, 0
        remaining = self.thinking_floor
        entries = self.entries.copy()
        omitted = 0
        for index, entry in enumerate(entries):
            if not remaining:
                break
            if entry.message.role != "assistant":
                continue
            remaining -= 1
            if entry.api == "anthropic_messages" and isinstance(entry.raw, list):
                raw = [block for block in entry.raw if block["type"] not in THINKING_BLOCKS]
                omitted += len(entry.raw) - len(raw)
                message = replace(entry.message, content=[
                    part for part in entry.message.content if not isinstance(part, PartReasoning)
                ])
                entries[index] = replace(entry, message=message, raw=raw)
        return entries, omitted

    def extend_prompt(self, messages: list[Message]) -> None:
        if not self.instructions_closed:
            for message in messages:
                if message.role not in INSTRUCTIONS:
                    break
                self.instructions += 1
        self.entries.extend(Entry(message) for message in messages)

    def starts_with_assistant_or_tool(self) -> bool:
        return (self.instructions < len(self.entries)
                and self.entries[self.instructions].message.role in ("assistant", "tool"))

    def drop_leading_assistant_and_tool(self) -> None:
        leading = self.instructions
        end = leading
        while end < len(self.entries) and self.entries[end].message.role != "user":
            end += 1
        del self.entries[leading:end]

    def trim(self, target: int, config: Config, prefix: list[Entry], protected_start: int) -> tuple[int, range]:
        entries = self.entries
        estimated, _ = self.request_entries(config)
        cost = [estimate_entry(entry, config) for entry in estimated]
        if self.last_input is None:
            total = sum(cost) + sum(estimate_entry(entry, config) for entry in prefix)
        else:
            total = self.last_input + sum(cost[self.accounted:])
        if total <= target:
            return 0, range(0)
        target *= Fraction(config.trim_to)

        leading = self.instructions
        # Inline Anthropic instructions belong to the preceding user turn.
        # Chat Completions keeps instructions immediately before a user with that user.
        boundaries = [leading]
        exchange_start = leading
        pending = set()
        for index in range(leading, len(entries)):
            boundary = index if config.api == "anthropic_messages" else exchange_start
            if boundary > protected_start:
                break
            message = entries[index].message
            if boundary > leading and message.role == "user" and not entries[index].system_folded and not pending:
                boundaries.append(boundary)
            if message.role not in INSTRUCTIONS:
                exchange_start = index + 1
            for part in message.content:
                if isinstance(part, PartToolCall):
                    pending.add(part.id)
                elif isinstance(part, PartToolResult):
                    pending.discard(part.call_id)

        removed = leading
        turns = 0
        for boundary in boundaries[1:]:
            if total <= target:
                break
            total -= sum(cost[removed:boundary])
            removed = boundary
            turns += 1
        if turns:
            if self.last_input is not None:
                self.last_input = max(0, self.last_input - sum(cost[leading:min(self.accounted, removed)]))
            self.accounted -= max(0, min(self.accounted, removed) - leading)
            del entries[leading:removed]
            self.raise_thinking_floor("trim")
        return turns, range(leading, removed)


def _text_cost(text):
    return (len(text) + 3) // 4


def _json_cost(value):
    return _text_cost(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False))


def estimate_entry(entry: Entry, config: Config) -> int:
    replay_raw = entry.replays_raw(config.api, config.model)
    cost = estimate(
        entry.message, config.image_token_estimate,
        reasoning_text=replay_raw, reasoning_opaque=replay_raw,
    )
    if replay_raw and isinstance(entry.raw, dict):
        content = entry.raw.get("content")
        if isinstance(content, list):
            # Text and refusals already contribute through the neutral message.
            cost += sum(_json_cost(part) for part in content if part["type"] not in ("text", "refusal"))
    return cost


def estimate(
    message: Message, image_tokens: int, *, reasoning_text: bool = True, reasoning_opaque: bool = True,
) -> int:
    def part_cost(part):
        if isinstance(part, PartImage) or isinstance(part, PartLink) and part.kind == "image":
            return image_tokens
        if isinstance(part, (PartFile, PartAudio)):
            # Each group of up to three bytes produces four base64 characters.
            return (len(part.data.data) + 2) // 3
        if isinstance(part, PartJson):
            return _json_cost(part.value)
        if isinstance(part, PartLink):
            return _text_cost(part.url)
        if isinstance(part, PartToolCall):
            if part.arguments is not None:
                return _json_cost(part.arguments)
            return _text_cost(part.invalid_arguments or "")
        if isinstance(part, PartToolResult):
            cost = sum(part_cost(child) for child in part.content)
            has_text = any(isinstance(child, PartJson) or
                           isinstance(child, (PartText, PartRefusal)) and child.text for child in part.content)
            if part.structured is not sdk.ABSENT and not has_text:
                cost += _json_cost(part.structured)
            return cost
        if isinstance(part, PartReasoning):
            opaque = _json_cost(part.opaque) if reasoning_opaque and part.opaque is not sdk.ABSENT else 0
            return (_text_cost(part.text or "") if reasoning_text else 0) + opaque
        return _text_cost(part.text)

    return sum(part_cost(part) for part in message.content)


def limit_images(entries: list[Entry], limit: int) -> tuple[list[Entry], int]:
    def is_image(part):
        return isinstance(part, PartImage) or isinstance(part, PartLink) and part.kind == "image"

    count = sum(
        sum(is_image(child) for child in part.content) if isinstance(part, PartToolResult) else is_image(part)
        for entry in entries for part in entry.message.content
    )
    if count <= limit:
        return entries, 0
    remaining = (limit + 1) // 2
    omitted = 0

    def visit(part, images_sent):
        nonlocal remaining, omitted
        if isinstance(part, PartToolResult):
            return replace(part, content=[visit(child, images_sent) for child in reversed(part.content)][::-1])
        if not is_image(part):
            return part
        if remaining:
            remaining -= 1
            return part
        if not images_sent:
            return part
        omitted += 1
        if isinstance(part, PartLink):
            return PartText(text="[image omitted: linked image]")
        data = part.data
        return PartText(text=f"[image omitted: {data.media_type}, {len(data.data)} bytes, {data.digest}]")

    limited = []
    for entry in reversed(entries):
        message = entry.message
        content = [visit(part, entry.images_sent) for part in reversed(message.content)][::-1]
        limited.append(replace(entry, message=replace(message, content=content)))
    return limited[::-1], omitted
