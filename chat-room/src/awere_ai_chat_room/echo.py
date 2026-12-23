"""A deterministic participant for exercising a room without a provider."""

from collections import Counter
from dataclasses import dataclass, field

import awere_sdk as sdk

from . import protocol
from .external import awere_ai_messages_completion_v1_0 as completion
from .external import awere_ai_messages_prompt_v1_0 as prompt
from .schemas import EchoConfig


@dataclass
class EchoState:
    turns: int = 0
    pending: dict[str, list[str]] = field(default_factory=dict)
    tools: dict[str, list[str]] = field(default_factory=dict)
    left: bool = False


def _header_count(messages):
    count = 0
    for message in messages:
        if message.role != "user":
            continue
        index = 0
        while index < len(message.content):
            part = message.content[index]
            index += 1
            if isinstance(part, prompt.PartText) and protocol.HEADER.fullmatch(part.text):
                count += 1
                # A room header is followed by the post's text and optional JSON.
                if index < len(message.content) and isinstance(message.content[index], prompt.PartText):
                    index += 1
    return count


def _check_message(message):
    if message.role == "tool" and not message.content:
        raise sdk.Fail("Empty tool message", code="empty_message")
    if message.role in ("user", "system", "developer") and not any(
        not isinstance(part, prompt.PartText) or part.text.strip() for part in message.content
    ):
        raise sdk.Fail(f"Empty {message.role} message", code="empty_message")
    for part in message.content:
        if isinstance(part, (prompt.PartReasoning, prompt.PartRefusal, prompt.PartToolCall)):
            if message.role != "assistant":
                raise sdk.Fail("Only assistant messages carry reasoning, refusals or calls", code="invalid_role")
        if isinstance(part, prompt.PartToolCall) and (part.arguments is None) == (part.invalid_arguments is None):
            raise sdk.Fail("A tool call needs exactly one arguments field", code="invalid_tool_arguments")
        if isinstance(part, prompt.PartToolResult):
            if message.role != "tool":
                raise sdk.Fail("Only tool messages carry tool results", code="invalid_role")
            if any(isinstance(item, (prompt.PartToolCall, prompt.PartToolResult, prompt.PartReasoning))
                   for item in part.content):
                raise sdk.Fail("Tool results cannot contain calls, results or reasoning", code="invalid_tool_result")
        elif message.role == "tool":
            raise sdk.Fail("A wire tool message needs a tool result", code="unsupported_part")


def _check_prompt(value, pending):
    for message in value.messages:
        _check_message(message)
    environment = Counter([] if value.reset else pending)
    in_prompt = Counter()
    last_calls = Counter()
    seen_other_role = False
    for message in value.messages:
        if message.role != "tool":
            seen_other_role = True
            last_calls = Counter(part.id for part in message.content if isinstance(part, prompt.PartToolCall))
            for call_id, count in last_calls.items():
                if call_id in environment or call_id in in_prompt or count > 1:
                    raise sdk.Fail(f"Tool call ID {call_id!r} is already used", code="call_id_reused")
            in_prompt.update(last_calls)
            continue
        for part in message.content:
            call_id = part.call_id
            if call_id in in_prompt:
                if call_id not in last_calls or in_prompt[call_id] > last_calls[call_id]:
                    raise sdk.Fail("Only tool messages may follow a call before its result", code="tool_result_order")
                last_calls[call_id] -= 1
                unanswered = in_prompt
            elif call_id in environment:
                if seen_other_role:
                    raise sdk.Fail("Environment tool results must come first", code="tool_results_first")
                unanswered = environment
            else:
                raise sdk.Fail(f"No pending tool call {call_id!r}", code="tool_result_not_pending")
            if not unanswered[call_id]:
                raise sdk.Fail(f"Tool call {call_id!r} must have exactly one result", code="missing_tool_result")
            unanswered[call_id] -= 1
    if any(environment.values()) or any(in_prompt.values()):
        raise sdk.Fail("The Prompt must answer every tool call once", code="missing_tool_result")


class Echo(sdk.Component[EchoConfig, EchoState]):
    deterministic = True
    lookahead = "0"
    prompt = sdk.In(prompt.Prompt)
    completion = sdk.Out(completion.Completion)

    def check_config(self, config: EchoConfig) -> None:
        if config.leave_after is not None and config.leave_after < 1:
            raise sdk.Invalid("/leave_after", "must be at least 1")
        try:
            config.template.format(you="member", n=0)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
            raise sdk.Invalid("/template", f"invalid echo template: {error}") from None

    def initialize(self, ctx, config):
        return EchoState()

    def restore(self, ctx, config, state, *, previous: EchoConfig | None):
        if previous is None or not isinstance(state, EchoState):
            raise sdk.Refuse("foreign_snapshot: Echo requires a snapshot from this component")
        return state

    @prompt.handler
    def answer(self, ctx, incoming):
        value = incoming.value
        info = value.state if isinstance(value.state, dict) else {}
        sender = incoming.sender
        if self.config.strict:
            _check_prompt(value, self.state.pending.get(sender, []))
        self.state.turns += 1
        self._consume_results(ctx, sender, value)
        if value.tools is not None or value.reset:
            self.state.tools[sender] = [tool.name for tool in value.tools or []]
        you = info.get("you")
        text = self.config.template.format(
            you=you if isinstance(you, str) else ctx.instance, n=_header_count(value.messages),
        )
        parts = self._reply(value, info, text, set(self.state.tools.get(sender, [])))
        calls = [part.id for part in parts if isinstance(part, completion.PartToolCall)]
        if calls:
            self.state.pending[sender] = calls
        ctx.emit(self.completion, completion.Completion(
            prompt_id=value.id, finish="tool_calls" if calls else "stop",
            message=completion.Message(role="assistant", content=parts),
        ))

    def _consume_results(self, ctx, sender, value):
        pending = set(self.state.pending.pop(sender, []))
        if value.reset:
            pending.clear()
        for message in value.messages:
            if self.config.strict and message.role == "assistant":
                pending.update(part.id for part in message.content if isinstance(part, prompt.PartToolCall))
            if message.role == "tool":
                for part in message.content:
                    if isinstance(part, prompt.PartToolResult):
                        code = "tool_result" if part.call_id in pending else "unexpected_tool_result"
                        pending.discard(part.call_id)
                        ctx.evidence({"code": code, "call_id": part.call_id, "is_error": part.is_error})
        for call_id in sorted(pending):
            ctx.evidence({"code": "missing_tool_result", "call_id": call_id})

    def _reply(self, value, info, text, offered):
        if not offered:
            return [completion.PartText(text=text)]
        if isinstance(value.tool_choice, prompt.ToolChoiceNone):
            return []
        if isinstance(value.tool_choice, prompt.ToolChoiceTool):
            offered &= {value.tool_choice.name}
        channels = info.get("channels")
        direct_to = info.get("direct_to")
        address = None
        if isinstance(channels, list) and channels and isinstance(channels[0], str):
            address = protocol.channel_address(channels[0])
        elif isinstance(direct_to, list) and direct_to and isinstance(direct_to[0], str):
            address = protocol.direct_address([direct_to[0]])

        calls = []
        if "send" in offered and address is not None and (
            text.strip() or isinstance(value.tool_choice, prompt.ToolChoiceTool)
        ):
            calls.append(("send", {"to": address, "text": text}))
        leave_after = self.config.leave_after
        if "leave" in offered and (
            isinstance(value.tool_choice, prompt.ToolChoiceTool)
            or (not self.state.left and leave_after is not None and self.state.turns >= leave_after)
        ):
            self.state.left = True
            if value.parallel_tool_calls is False:
                calls.clear()
            calls.append(("leave", {}))
        if not calls and "pass" in offered:
            calls.append(("pass", {}))
        return [
            completion.PartToolCall(id=f"echo_{self.state.turns}_{index}", name=name, arguments=args)
            for index, (name, args) in enumerate(calls, start=1)
        ]
