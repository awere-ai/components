"""The room's acceptance, visibility, and turn scheduling."""

import json
import re
from copy import deepcopy
from dataclasses import dataclass, field
from fractions import Fraction

import awere_sdk as sdk

from . import jsonschema_subset, protocol
from .external import awere_ai_messages_completion_v1_0 as completion
from .external import awere_ai_messages_envelope_v1_0 as envelope
from .external import awere_ai_messages_prompt_v1_0 as prompt
from .schemas import LIMITS, Config

DERIVE_FIELDS = {*LIMITS, "latency", "policy", "rounds", "tool_choice"}
REACTIVE_PAGE_SIZE = 256


@dataclass
class Post:
    envelope: envelope.Envelope
    readers: list[str]


@dataclass
class Member:
    turns: int = 0
    outstanding: str | None = None
    answered: list[str] = field(default_factory=list)
    cursor: int = 0
    last_post: int = 0
    accepted: list[str] = field(default_factory=list)
    post_feedback: list[str] = field(default_factory=list)
    results: list[prompt.PartToolResult] = field(default_factory=list)
    left: bool = False


@dataclass
class State:
    members: dict[str, Member]
    started: bool = False
    turns: int = 0
    round_slot: int = 0
    post_count: int = 0
    posts: list[Post] = field(default_factory=list)
    sequences: dict[str, int] = field(default_factory=dict)
    outcome: str | None = None


def _unique(values, pointer, allowed=None, *, field=""):
    seen = set()
    for index, value in enumerate(values):
        if allowed is not None and value not in allowed:
            raise sdk.Invalid(f"{pointer}/{index}{field}", f"unknown member {value!r}")
        if value in seen:
            raise sdk.Invalid(f"{pointer}/{index}{field}", f"duplicate name {value!r}")
        seen.add(value)


def _channels(config):
    return {entry.name: list(config.members if entry.members == "all" else entry.members)
            for entry in config.channels}


def _text_channel(config):
    if isinstance(config.post_to, envelope.AddressChannel):
        return config.post_to.channel
    return config.channels[0].name if config.channels and config.post_to is None else None


class Room(sdk.Component[Config, State]):
    deterministic = True
    lookahead = "0"
    inbox = sdk.In(completion.Completion)
    deliver = sdk.Out(prompt.Prompt)
    posted = sdk.Out(envelope.Envelope)
    start = sdk.Timer()

    def check_config(self, config: Config) -> None:
        _unique(config.members, "/members")
        _unique([channel.name for channel in config.channels], "/channels", field="/name")
        for index, channel in enumerate(config.channels):
            if channel.name in config.members:
                raise sdk.Invalid(f"/channels/{index}/name", f"name_clash: {channel.name!r} is also a member")
            if channel.members == "all":
                continue
            pointer = f"/channels/{index}/members"
            if not isinstance(channel.members, list):
                raise sdk.Invalid(pointer, 'expected a list of member names or "all"')
            for offset, member in enumerate(channel.members):
                if not isinstance(member, str) or not re.fullmatch(protocol.NAME, member):
                    raise sdk.Invalid(f"{pointer}/{offset}", "expected a member name")
            _unique(channel.members, pointer, config.members)
        channels = _channels(config)
        if config.posting == "text":
            if config.direct:
                raise sdk.Invalid("/direct", "direct messages require tools posting")
            if config.data_schema is not sdk.ABSENT:
                raise sdk.Invalid("/data_schema", "structured data requires tools posting")
            name = _text_channel(config)
            pointer = "/post_to" if config.post_to is not None else ""
            if name not in channels:
                raise sdk.Invalid(pointer, "text posting needs a channel in post_to or a first channel")
            if set(channels[name]) != set(config.members):
                raise sdk.Invalid(pointer, "every member must be able to post to the text channel")
        elif protocol.tool_choice(config.tool_choice) is None:
            raise sdk.Invalid("/tool_choice", "expected auto, none, required, or a named room tool")
        if config.data_schema is not sdk.ABSENT:
            try:
                jsonschema_subset.check(config.data_schema, plain=True)
            except (ValueError, RecursionError) as error:
                raise sdk.Invalid("/data_schema", str(error)) from None
        if config.first is not None:
            _unique(config.first, "/first", config.members)
        if config.order is not None:
            _unique(config.order, "/order", config.members)
            if set(config.order) != set(config.members):
                raise sdk.Invalid("/order", "order must be a permutation of members")
        if len(config.opening) > REACTIVE_PAGE_SIZE:
            raise sdk.Invalid("/opening", f"too_many_openings: at most {REACTIVE_PAGE_SIZE} opening messages")
        for index, opening in enumerate(config.opening):
            pointer = f"/opening/{index}/to"
            if isinstance(opening.to, envelope.AddressChannel):
                if opening.to.channel not in channels:
                    raise sdk.Invalid(f"{pointer}/channel", "unknown opening channel")
            else:
                if not config.direct:
                    raise sdk.Invalid(pointer, "direct opening messages require direct = true")
                _unique(opening.to.members, f"{pointer}/members", config.members)
        for limit in (*LIMITS, "rounds"):
            if getattr(config, limit) < 1:
                raise sdk.Invalid(f"/{limit}", "must be at least 1")

    def initialize(self, ctx, config):
        ctx.set_timer(self.start, after=0)
        return State(members={name: Member() for name in config.members})

    def restore(self, ctx, config, state, *, previous):
        if previous is None:
            raise sdk.Refuse("config_schema_changed: the snapshot uses a different config schema")
        current = config.to_json()
        prior = previous.to_json()
        for name in sorted((current.keys() | prior.keys()) - DERIVE_FIELDS):
            if json.dumps(current.get(name), sort_keys=True) != json.dumps(prior.get(name), sort_keys=True):
                raise sdk.Refuse(f"config_change_not_allowed: cannot change {name}")
        if config.max_turns < state.turns:
            raise sdk.Refuse("turns_already_used: max_turns is below the number of turns already used")
        if any(config.max_turns_per_member < member.turns for member in state.members.values()):
            raise sdk.Refuse("member_turns_already_used: max_turns_per_member is below past usage")
        if config.max_messages < state.post_count:
            raise sdk.Refuse("messages_already_posted: max_messages is below past usage")
        if config.rounds * len(config.members) < state.round_slot:
            raise sdk.Refuse("rounds_already_used: rounds is below the round-robin slots already used")
        if config.policy == "round_robin" and sum(
            member.outstanding is not None for member in state.members.values()
        ) > 1:
            raise sdk.Refuse("prompts_outstanding: round_robin can resume with at most one outstanding Prompt")
        return state

    def advance(self, ctx, batch):
        if self.state.outcome is not None:
            return
        if any(self.start.matches(event) for event in batch.timers):
            self._open(ctx)
        for incoming in batch.inputs:
            if self.inbox.matches(incoming):
                self._receive(ctx, incoming.sender, incoming.value)
        if self.state.started:
            self._schedule(ctx)

    def _open(self, ctx):
        self.state.started = True
        config = self.config
        for opening in config.opening:
            try:
                self._post(ctx, opening.sender, opening.to, opening.text, opening=True)
            except sdk.SchemaError as error:
                ctx.evidence({"code": "invalid_envelope", "sender": opening.sender, "reason": str(error)})
        if config.policy == "reactive":
            first = config.first
            if first is None:
                readers = {name for post in self.state.posts for name in post.readers}
                first = [name for name in config.members if not config.opening or name in readers]
            self._deliver_ready(ctx, first)

    def _post(self, ctx, sender, to, text, *, data=sdk.ABSENT, opening=False):
        if isinstance(to, envelope.AddressChannel):
            readers = [name for name in _channels(self.config)[to.channel] if name != sender]
            conversation = protocol.channel_address(to.channel)
        else:
            readers = [name for name in to.members if name != sender]
            participants = set(to.members)
            if sender in self.state.members:
                participants.add(sender)
            conversation = "@" + "+".join(sorted(participants))

        state = self.state
        number = state.sequences.get(conversation, 0) + 1
        parts = [envelope.PartText(text=text)] if opening or text.strip() else []
        if data is not sdk.ABSENT:
            parts.append(envelope.PartJson(value=deepcopy(data)))
        value = envelope.Envelope(
            id=f"{conversation}/{number}", sender=sender, to=to, time=str(Fraction(ctx.now)),
            content=parts,
        )
        state.sequences[conversation] = number
        state.posts.append(Post(value, readers))
        if not opening:
            state.post_count += 1
            for name in readers:
                state.members[name].last_post = len(state.posts)
        ctx.emit(self.posted, value)
        ctx.evidence({"code": "opening" if opening else "posted", "id": value.id,
                      "sender": sender, "position": len(state.posts)})
        return value.id

    def _receive(self, ctx, name, value):
        def evidence(code, **details):
            ctx.evidence({"code": code, "member": name, "prompt_id": value.prompt_id, **details})

        state = self.state
        member = state.members.get(name)
        if member is None:
            evidence("unknown_sender")
            return
        if value.prompt_id is not None and value.prompt_id in member.answered:
            evidence("duplicate_completion")
            return
        if member.left:
            evidence("member_left")
            return
        if value.prompt_id is None:
            if not self.config.unprompted:
                evidence("missing_prompt_id")
                return
            if state.turns >= self.config.max_turns or member.turns >= self.config.max_turns_per_member:
                evidence("unprompted_turn_limit")
                return
            state.turns += 1
            member.turns += 1
        elif member.outstanding != value.prompt_id:
            evidence("wrong_prompt_id")
            return
        else:
            member.answered.append(value.prompt_id)
            member.outstanding = None

        for step in value.steps:
            self._check_parts(step, evidence, check_arguments=True)
        valid_message = self._check_parts(value.message, evidence)
        if value.message.role != "assistant":
            evidence("invalid_completion_role", role=value.message.role)
            valid_message = False

        text = "\n".join(part.text for part in value.message.content
                         if isinstance(part, completion.PartText))
        calls = [part for part in value.message.content if isinstance(part, completion.PartToolCall)]
        failed = value.finish == "failed"
        if failed:
            evidence("completion_failed")
        if self.config.posting == "text":
            if text.strip():
                self._text_post(ctx, name, text, evidence, valid_message=valid_message, failed=failed)
        elif valid_message and not failed:
            if text:
                evidence("free_text", text=text)
            if not calls:
                evidence("pass")

        sends = 0
        leave = False
        for call in calls:
            if call.name == "send":
                sends += 1
            result, leaving = self._call(
                ctx, name, call, sends, evidence, valid_message=valid_message, failed=failed,
            )
            member.results.append(result)
            leave |= leaving
        if leave:
            member.left = True
            if member.outstanding is not None:
                evidence("outstanding_abandoned", prompt_id=member.outstanding)
                member.outstanding = None
            evidence("left")

    @staticmethod
    def _check_parts(message, evidence, *, check_arguments=False):
        valid = True
        for part in message.content:
            if (isinstance(part, (completion.PartReasoning, completion.PartRefusal, completion.PartToolCall))
                    and message.role != "assistant"):
                evidence("invalid_part_role", role=message.role, part=type(part).__name__)
                valid = False
            if check_arguments and isinstance(part, completion.PartToolCall) and (
                (part.arguments is None) == (part.invalid_arguments is None)
            ):
                evidence("invalid_arguments", call_id=part.id, tool=part.name)
                valid = False
            if isinstance(part, completion.PartToolResult):
                if message.role != "tool":
                    evidence("invalid_part_role", role=message.role, part="tool_result")
                    valid = False
                if any(isinstance(item, (completion.PartToolCall, completion.PartToolResult,
                                         completion.PartReasoning)) for item in part.content):
                    evidence("invalid_result_content", call_id=part.call_id)
                    valid = False
        return valid

    def _text_post(self, ctx, name, text, evidence, *, valid_message, failed):
        member = self.state.members[name]
        config = self.config
        if failed:
            code, reason = "completion_failed", "the Completion failed"
        elif not valid_message:
            code, reason = "invalid_completion", "the Completion message is invalid"
        elif len(text) > config.max_text:
            unit = "character" if config.max_text == 1 else "characters"
            code, reason = "text_too_long", f"limit {config.max_text} {unit}"
        elif self.state.post_count >= config.max_messages:
            unit = "post" if config.max_messages == 1 else "posts"
            code, reason = "message_limit", f"limit {config.max_messages} {unit}"
        else:
            try:
                to = envelope.AddressChannel(channel=_text_channel(config))
                post_id = self._post(ctx, name, to, text)
            except sdk.SchemaError as error:
                code, reason = "invalid_envelope", str(error)
            else:
                member.accepted.append(post_id)
                member.post_feedback.append(f"Your post was accepted as {post_id}.")
                return
        if not failed:  # The failed Completion was already recorded.
            evidence(code, reason=reason)
        member.post_feedback.append(f"Your post was not accepted: {code} ({reason}).")

    def _call(self, ctx, name, call, sends, evidence, *, valid_message, failed):
        code, text, leaving = self._apply_call(
            ctx, name, call, sends, valid_message=valid_message, failed=failed,
        )
        if code is not None:
            evidence(code, tool=call.name, call_id=call.id, reason=text)
        return prompt.PartToolResult(
            call_id=call.id, content=[prompt.PartText(text=text)], is_error=code is not None,
        ), leaving

    def _apply_call(self, ctx, name, call, sends, *, valid_message, failed):
        config = self.config
        if config.posting != "tools" or call.name not in protocol.TOOLS:
            return "no_such_tool", "no such tool", False
        if call.name == "send" and sends > config.max_posts:
            return "post_limit", "too many send calls in this Completion", False
        if call.invalid_arguments is not None or call.arguments is None:
            return "invalid_arguments", "expected a valid arguments object", False
        if not valid_message:
            return "invalid_call_message", "tool call is in an invalid Completion message", False
        if failed:
            return "completion_failed_call", "the Completion failed", False

        args = call.arguments
        if call.name in ("pass", "leave"):
            if args:
                return "invalid_arguments", f"{call.name} takes no arguments", False
            leaving = call.name == "leave"
            return None, "left the room" if leaving else "passed", leaving

        if not {"to", "text"} <= args.keys() <= {"to", "text", "data"} or not isinstance(args["text"], str):
            return "invalid_arguments", "send requires to and text, with optional data", False
        channels = _channels(config)
        to = protocol.parse_address(args["to"], channels, self.state.members)
        if to is None:
            return "invalid_address", "expected a known channel or direct address", False
        if isinstance(to, envelope.AddressChannel):
            if name not in channels[to.channel]:
                return "channel_forbidden", f"not a member of #{to.channel}", False
        else:
            if not config.direct:
                return "direct_disabled", "direct messages are disabled", False
            recipients = [recipient for recipient in to.members if recipient != name]
            if not recipients:
                return "self_address", "a direct post needs a recipient other than yourself", False
            if all(self.state.members[recipient].left for recipient in recipients):
                return "recipients_left", "all direct recipients have left the room", False
        data = args.get("data", sdk.ABSENT)
        has_text = bool(args["text"].strip())
        if not has_text and data is sdk.ABSENT:
            return "empty_post", "a post needs nonblank text or data", False
        if has_text and len(args["text"]) > config.max_text:
            return "text_too_long", "text exceeds max_text", False
        if data is not sdk.ABSENT and config.data_schema is not sdk.ABSENT:
            try:
                valid = jsonschema_subset.validates(data, config.data_schema)
            except RecursionError:
                valid = False
            if not valid:
                return "invalid_data", "data does not match data_schema", False
        if self.state.post_count >= config.max_messages:
            return "message_limit", "the room has reached max_messages", False
        try:
            post_id = self._post(ctx, name, to, args["text"], data=data)
        except sdk.SchemaError as error:
            return "invalid_envelope", str(error), False
        self.state.members[name].accepted.append(post_id)
        return None, f"accepted as {post_id}", False

    def _schedule(self, ctx):
        state = self.state
        config = self.config
        if all(member.left for member in state.members.values()):
            self._end(ctx, "left", "all members have left")
            return
        outstanding = any(member.outstanding is not None for member in state.members.values())
        if state.turns >= config.max_turns or state.post_count >= config.max_messages:
            if not outstanding:
                reason = "max_turns" if state.turns >= config.max_turns else "max_messages"
                self._end(ctx, "limit", reason)
            return
        if config.policy == "round_robin":
            if not outstanding:
                self._next_round(ctx)
            return

        ready = []
        blocked = False
        for name in config.members:
            member = state.members[name]
            if member.left or member.outstanding is not None or member.last_post <= member.cursor:
                continue
            if member.turns >= config.max_turns_per_member:
                blocked = True
            else:
                ready.append(name)
        self._deliver_ready(ctx, ready)
        if not outstanding and not ready:
            if blocked or all(member.left or member.turns >= config.max_turns_per_member
                              for member in state.members.values()):
                self._end(ctx, "limit", "max_turns_per_member")
            else:
                self._end(ctx, "quiescent", "no member has an outstanding Prompt or a new post")

    def _next_round(self, ctx):
        config = self.config
        state = self.state
        order = config.members if config.order is None else config.order
        end_slot = config.rounds * len(order)
        if all(member.left or member.turns >= config.max_turns_per_member for member in state.members.values()):
            self._end(ctx, "limit", "max_turns_per_member")
            return
        while state.round_slot < end_slot:
            name = order[state.round_slot % len(order)]
            state.round_slot += 1
            member = state.members[name]
            if not member.left and member.turns < config.max_turns_per_member:
                # Another turn for this member needs a slot for each other
                # still-eligible member, regardless of what they say on it.
                # With unprompted turns a peer can leave before its next slot.
                turns_to_next = 1 if config.unprompted else 1 + sum(
                    other != name and not peer.left and peer.turns < config.max_turns_per_member
                    for other, peer in state.members.items()
                )
                final = (state.round_slot + len(order) > end_slot
                         or state.turns + 1 + turns_to_next > config.max_turns)
                self._deliver(ctx, name, final=final)
                return
        self._end(ctx, "limit", "rounds")

    def _deliver_ready(self, ctx, names):
        remaining = self.config.max_turns - self.state.turns
        for name in names[:remaining]:
            self._deliver(ctx, name, final=len(names) >= remaining)

    def _deliver(self, ctx, name, *, final=False):
        state = self.state
        config = self.config
        member = state.members[name]
        channels = [channel for channel, members in _channels(config).items() if name in members]
        visible = [(position, post) for position, post in enumerate(
            state.posts[member.cursor:], start=member.cursor + 1,
        ) if name in post.readers]
        page = visible[:REACTIVE_PAGE_SIZE] if config.policy == "reactive" else visible
        more = len(visible) - len(page)
        member.cursor = page[-1][0] if more else len(state.posts)

        messages = []
        if member.results:
            messages.append(prompt.Message(role="tool", content=member.results))
            member.results = []
        parts = []
        # Unprompted completions spend turns without answering a Prompt.
        if not member.answered:
            channel = _text_channel(config) if config.posting == "text" else next(iter(channels), None)
            location = f" in #{channel}" if channel else ""
            parts.append(prompt.PartText(text=f"[room] You are {name}{location}."))
            if not page and not member.post_feedback:
                parts.append(prompt.PartText(text="No messages yet."))
        parts.extend(prompt.PartText(text=line) for line in member.post_feedback)
        member.post_feedback = []
        for _, post in page:
            value = post.envelope
            parts.append(prompt.PartText(text=(
                f"[{value.id} · {value.sender} → {protocol.display_address(value.to)}"
                f" · t={protocol.display_time(value.time)}]"
            )))
            for part in value.content:
                if isinstance(part, envelope.PartText):
                    parts.append(prompt.PartText(text=part.text))
                else:
                    parts.append(prompt.PartJson(value=deepcopy(part.value)))
        if not parts:
            parts.append(prompt.PartText(text="[room] No new messages."))
        messages.append(prompt.Message(role="user", content=parts))

        member.turns += 1
        state.turns += 1
        member.outstanding = f"p{state.turns}"
        direct_to = [other for other in config.members
                     if other != name and not state.members[other].left] if config.direct else []
        tools_mode = config.posting == "tools"
        ctx.emit(self.deliver, prompt.Prompt(
            id=member.outstanding, messages=messages,
            tools=protocol.definitions(channels, direct_to, config) if tools_mode else [],
            tool_choice=protocol.tool_choice(config.tool_choice) if tools_mode else None,
            state={
                "turn": state.turns, "you": name, "channels": channels, "direct_to": direct_to,
                "accepted": member.accepted, "more": more,
                "last": (final or member.turns >= config.max_turns_per_member
                         or state.turns >= config.max_turns),
                "limits": {limit: getattr(config, limit) for limit in LIMITS},
            },
        ), to=name, after=config.latency)
        member.accepted = []

    def _end(self, ctx, outcome, reason):
        self.state.outcome = outcome
        ctx.evidence({"code": "end", "outcome": outcome, "reason": reason, "turns": self.state.turns,
                      "posts": self.state.post_count})
        ctx.end(outcome, reason)
