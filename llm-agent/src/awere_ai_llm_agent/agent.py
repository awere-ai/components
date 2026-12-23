"""A deterministic LLM agent backed by mediated provider exchanges."""

import json
import os
from collections import Counter
from dataclasses import dataclass, field, fields, replace
from datetime import date
from fractions import Fraction

import awere_sdk as sdk

from . import jsonschema_subset, retry, validation
from .external import awere_ai_messages_completion_v1_0 as completions
from .external import awere_ai_messages_prompt_v1_0 as prompts
from .external.awere_ai_messages_tool_call_v1_0 import ToolCall
from .external.awere_ai_messages_tool_result_v1_0 import ToolResult
from .history import INSTRUCTIONS, Entry, History, estimate_entry, limit_images, rewrite_call_ids
from .schemas import Config, Retry
from .sse import StreamError
from .wire import REGISTRY, RESERVED, Reply, anthropic_messages, fill_call_ids, tool_input_schema

PROVIDER_TOKEN = "AWERE_LLM_PROVIDER_TOKEN"
PROVIDER_KEY = "AWERE_LLM_PROVIDER_KEY"
AUTH = {
    "provider": ("authorization", "Bearer ", PROVIDER_TOKEN),
    "provider_key": ("x-api-key", "", PROVIDER_KEY),
}
NEEDS = (*AUTH, "provider_open")
MIN_INPUT_TOKENS = 1024
CONTEXT_TOO_SMALL = f"Reserve at least {MIN_INPUT_TOKENS} tokens for input after the output reserve"
DERIVE_FIELDS = frozenset({
    "api", "model", "path", "scheme", "port",
    "anthropic_version", "anthropic_beta", "cache",
    "anthropic_system_messages", "anthropic_drop_mismatched_thinking", "trim_to",
    "max_output_tokens", "max_context_tokens", "output_reserve", "token_field", "seed", "stop", "reasoning",
    "response_format", "stream", "stream_usage", "temperature", "top_p", "extra_body",
    "tools", "max_tool_rounds", "tool_timeout", "tool_images", "max_images_resent",
    "image_token_estimate", "allow_links", "retry", "token_budget", "on_failure",
    "expect_model", "system",
})


def _part_in_binding(part, binding):
    """The three port schemas each embed their own copy of Part."""
    values = {item.name: getattr(part, item.name) for item in fields(part)}
    if "content" in values:
        values["content"] = [_part_in_binding(item, binding) for item in values["content"]]
    return getattr(binding, type(part).__name__)(**values)


def _completion_message(message):
    return _message_in_binding(message, completions)


def _message_in_binding(message, binding):
    return binding.Message(
        role=message.role, name=message.name,
        content=[_part_in_binding(part, binding) for part in message.content],
    )


def _input_capacity(config, output_limit=None):
    reserve = output_limit or config.max_output_tokens or config.output_reserve
    return config.max_context_tokens - reserve


def _prompt_trim_target(prompt, config):
    target = _input_capacity(config, prompt.max_output_tokens)
    if target < MIN_INPUT_TOKENS:
        raise sdk.Fail(CONTEXT_TOO_SMALL, code="context_too_small")
    return target


def _budget_exhausted(state, config):
    return config.token_budget is not None and state.tokens_used >= config.token_budget


@dataclass
class PendingCall:
    call_id: str
    instance: str
    name: str
    result: prompts.PartToolResult | None = None

    def error(self, text: str):
        self.result = prompts.PartToolResult(
            call_id=self.call_id, content=[prompts.PartText(text=text)], is_error=True,
        )


@dataclass
class Turn:
    prompt: prompts.Prompt
    trimmed_turns: int
    trimmed_images: int = 0
    rounds: int = 0
    pending: list[PendingCall] = field(default_factory=list)
    step_indices: list[int] = field(default_factory=list)
    usage: completions.Usage | None = None
    model: str | None = None
    history_start: int = 0
    had_leading_assistant_or_tool: bool = False
    previous_environment_calls: list[str] = field(default_factory=list)
    pause_start: int | None = None
    system_moved: int = 0
    provider_finish: str | None = None


@dataclass
class State:
    history: History = field(default_factory=History)
    environment_tools: list[prompts.ToolDefinition] = field(default_factory=list)
    unanswered: list[str] = field(default_factory=list)
    queue: list[prompts.Prompt] = field(default_factory=list)
    active: Turn | None = None
    ready_scheduled: bool = False
    call_id_count: int = 0
    call_ids: dict[str, bool] = field(default_factory=dict)
    call_id_aliases: dict[str, str] = field(default_factory=dict)
    dispatch_ids: dict[str, bool] = field(default_factory=dict)
    derive_evidence: list[dict[str, str]] = field(default_factory=list)
    failure_code: str | None = None
    tokens_used: int = 0

    @classmethod
    def for_config(cls, config):
        return cls(history=History(system=config.system))

    def record_reply(self, entry):
        for previous in self.history.entries:
            previous.images_sent = True
        self.call_ids.update(dict.fromkeys(entry.call_ids(), True))
        self.history.entries.append(entry)

    def record_open_calls(self, message):
        self.unanswered = list(Entry(message).call_ids())


class Agent(sdk.Component[Config, State]):
    deterministic = True
    lookahead = "0"
    prompt = sdk.In(prompts.Prompt)
    completion = sdk.Out(completions.Completion)
    tool_call = sdk.Out(ToolCall)
    tool_result = sdk.In(ToolResult)
    tool_timeout = sdk.Timer()
    arm_timeout = sdk.Timer()
    ready = sdk.Timer()
    fail_call = sdk.Timer()
    network = tuple(
        sdk.Need(
            need, bound=True, optional=True,
            credentials=(sdk.Mediated(
                need, header=header, prefix=prefix or None, environment=environment,
            ),),
        )
        for need, (header, prefix, environment) in AUTH.items()
    ) + (sdk.Need("provider_open", bound=True, optional=True),)

    def check_config(self, config: Config) -> None:
        incompatible = (
            ("cache", "anthropic_version", "anthropic_beta")
            if config.api == "chat_completions"
            else ("seed", "token_field", "stream_usage", "tool_images")
        )
        for name in incompatible:
            if getattr(config, name) is not None:
                raise sdk.Invalid(f"/{name}", f"{name} does not apply to {config.api}")
        extra_choice = config.extra_body.get("tool_choice")
        if (config.api == "anthropic_messages" and config.reasoning is not None
                and config.reasoning.budget_tokens is not None
                and isinstance(extra_choice, dict) and extra_choice.get("type") in ("any", "tool")):
            raise sdk.Invalid("/extra_body/tool_choice",
                              f"tool_choice_with_thinking: {validation.FORCED_THINKING_ERROR}")
        blocked = set(config.extra_body) & RESERVED[config.api]
        if blocked:
            names = ", ".join(sorted(blocked))
            raise sdk.Invalid("/extra_body", f"reserved request fields: {names}")
        if config.api == "anthropic_messages":
            version = anthropic_messages.version_header(config)
            try:
                parsed_version = date.fromisoformat(version)
                if parsed_version.isoformat() != version:
                    raise ValueError
            except ValueError:
                raise sdk.Invalid("/anthropic_version", "use a date in YYYY-MM-DD format") from None
            if parsed_version >= anthropic_messages.VERSION_2026_10_21:
                for setting in ("temperature", "top_p"):
                    if getattr(config, setting) is not None:
                        raise sdk.Invalid(f"/{setting}", f"unsupported_for_version: {setting} is unavailable in {version}")
                if "top_k" in config.extra_body:
                    raise sdk.Invalid("/extra_body/top_k", f"unsupported_for_version: top_k is unavailable in {version}")
            if config.max_output_tokens is None:
                raise sdk.Invalid("", "max_output_tokens is required for Anthropic Messages")
            if config.response_format is not None and config.response_format.kind == "json_object":
                raise sdk.Invalid("/response_format", "json_object is not supported by Anthropic Messages")
        if _input_capacity(config) < MIN_INPUT_TOKENS:
            raise sdk.Invalid("/max_context_tokens", f"context_too_small: {CONTEXT_TOO_SMALL}")
        if not Fraction(1, 10) <= Fraction(config.trim_to) < 1:
            raise sdk.Invalid("/trim_to", "use a decimal fraction from 0.1 up to, but excluding, 1")
        path = config.endpoint_path
        if not path.startswith("/") or path.startswith("//") or any(
            char in "?#" or char.isspace() or ord(char) < 32 for char in path
        ):
            raise sdk.Invalid("/path", "use an absolute path within the provider route")
        if config.reasoning is not None and config.reasoning.budget_tokens is not None:
            if config.api == "chat_completions":
                raise sdk.Invalid("/reasoning/budget_tokens", "Chat Completions uses reasoning effort")
            if config.reasoning.effort is not None:
                raise sdk.Invalid("/reasoning/budget_tokens", "choose reasoning effort or a token budget")
            if not validation.valid_thinking_budget(config.reasoning.budget_tokens, config.max_output_tokens):
                raise sdk.Invalid("/reasoning/budget_tokens", validation.THINKING_BUDGET_ERROR)
        stop = config.stop
        if stop is not sdk.ABSENT and stop is not None and not (
            isinstance(stop, str) or isinstance(stop, list) and all(isinstance(item, str) for item in stop)
        ):
            raise sdk.Invalid("/stop", "use a string or a list of strings")
        try:
            jsonschema_subset.check_format(config.response_format)
        except (ValueError, RecursionError) as error:
            raise sdk.Invalid("/response_format", str(error)) from None
        seen = set()
        for index, attached in enumerate(config.tools):
            name = attached.tool.name
            pointer = f"/tools/{index}/tool/name"
            if not REGISTRY[config.api].TOOL_NAME.fullmatch(name):
                raise sdk.Invalid(pointer, f"invalid tool name for {config.api}")
            if name in seen:
                raise sdk.Invalid(pointer, "duplicate attached tool name")
            seen.add(name)
            try:
                tool_input_schema(attached.tool.input_schema)
            except sdk.Fail as error:
                raise sdk.Invalid(f"/tools/{index}/tool/input_schema/type",
                                  f"invalid_tool_schema: {error.message}") from None
        waits, cap = retry.schedule(config.retry or Retry())
        if sum(max(wait, cap) for wait in waits) > 1800:
            raise sdk.Invalid("/retry", "maximum retry waiting must be at most 1800 seconds")

    def initialize(self, ctx: sdk.Context, config: Config) -> State:
        self._check_scheme(ctx, config)
        return State.for_config(config)

    def restore(
        self, ctx: sdk.Context, config: Config, state: State, *, previous: Config | None,
    ) -> State:
        if previous is None:
            raise sdk.Refuse("the snapshot uses a different config schema")
        for item in fields(config):
            if item.name not in DERIVE_FIELDS and getattr(config, item.name) != getattr(previous, item.name):
                raise sdk.Refuse(f"config_change_not_allowed: set_config cannot change {item.name}")
        if config != previous:
            attachments = {item.tool.name: item.instance for item in config.tools}
            environment = state.environment_tools
            if state.active is not None:
                for call in state.active.pending:
                    if call.result is None and attachments.get(call.name) != call.instance:
                        raise sdk.Refuse(f"tool_pending: {call.name!r} is awaiting a result from {call.instance!r}")
                environment = environment + (state.active.prompt.tools or [])
            for tool in environment:
                if tool.name in attachments:
                    raise sdk.Refuse(f"tool_name_conflict: {tool.name!r} is an environment tool")
        self._check_scheme(ctx, config)
        if previous.api != config.api:
            try:
                self._convert_history(state, config)
            except sdk.Fail as error:
                raise sdk.Refuse(f"history_incompatible: {error.code}") from None
        else:
            if any(getattr(config, name) != getattr(previous, name)
                   for name in ("max_context_tokens", "max_output_tokens", "output_reserve")):
                pending_prompts = state.queue
                if state.active is not None:
                    pending_prompts = [state.active.prompt, *pending_prompts]
                try:
                    for prompt in pending_prompts:
                        _prompt_trim_target(prompt, config)
                except sdk.Fail as error:
                    raise sdk.Refuse(f"{error.code}: {error.message}") from None
            if (config.api == "anthropic_messages" and previous.anthropic_system_messages == "inline"
                    and config.anthropic_system_messages == "refuse" and any(
                        entry.message.role in INSTRUCTIONS
                        for entry in state.history.entries[state.history.instructions:]
                    )):
                raise sdk.Refuse("history_incompatible: system_position")
            if previous.tools != config.tools:
                state.history.raise_thinking_floor("tools_changed")
        # The top-level system comes from history.system until the next reset.
        # Compare JSON values on the wire, where booleans and numbers are distinct.
        if json.dumps(previous.extra_body, sort_keys=True) != json.dumps(config.extra_body, sort_keys=True):
            state.history.raise_thinking_floor("extra_body_changed")
        if (previous.api, previous.model) != (config.api, config.model):
            state.history.last_input = None
            state.history.accounted = 0
            # AWERE 0.9 accepts evidence during advance. Carry it across the checkpoint.
            state.derive_evidence.append({
                "event": "derive", "old_api": previous.api, "new_api": config.api,
                "old_model": previous.model, "new_model": config.model,
            })
        return state

    def _convert_history(self, state, config):
        codec = REGISTRY[config.api]
        if state.active is not None and state.active.pause_start is not None:
            raise sdk.Fail("A paused Anthropic turn requires its original API", code="paused_turn")
        entries = [replace(entry, neutral_only=True) for entry in state.history.entries]
        aliases = state.call_id_aliases.copy()
        count = state.call_id_count
        rewritten = {}
        if codec.CALL_ID is not None:
            history_ids = [call_id for entry in entries for call_id in entry.call_ids()]
            queued_ids = [part.id for prompt in state.queue for message in prompt.messages
                          for part in message.content if isinstance(part, prompts.PartToolCall)]
            current_ids = dict.fromkeys(history_ids + queued_ids)
            invalid = [call_id for call_id in current_ids if not codec.CALL_ID.fullmatch(call_id)]
            # An earlier alias can now be an explicit call ID in the history or queue.
            missing = [call_id for call_id in invalid if call_id not in aliases or aliases[call_id] in current_ids]
            used = set(state.call_ids).union(current_ids, aliases.values())
            replacements, count, _ = fill_call_ids([None] * len(missing), used, count)
            aliases.update(zip(missing, replacements, strict=True))
            rewritten = {call_id: aliases[call_id] for call_id in invalid}

        # Also validate results already received for an attached round still in progress.
        check_entries = entries.copy()
        if state.active is not None:
            received = [call.result for call in state.active.pending if call.result is not None]
            if received:
                check_entries.append(Entry(prompts.Message(role="tool", content=received)))
        check_entries = [
            replace(entry, message=rewrite_call_ids(entry.message, rewritten)) for entry in check_entries
        ]
        for entry in check_entries:
            validation.check_message(entry.message, config)
        for tool in state.environment_tools:
            validation.check_tool_name(tool.name, config)
        prompt = self._request_prompt(state, config)
        for tool in prompt.tools:
            validation.check_tool_name(tool.name, config)
        if isinstance(prompt.tool_choice, prompts.ToolChoiceTool):
            validation.check_tool_name(prompt.tool_choice.name, config)
        _prompt_trim_target(prompt, config)
        if config.api == "anthropic_messages":
            validation.check_anthropic_settings(config, prompt)
        # The codec also checks sequence and encoding constraints across the full history.
        codec.request(check_entries, prompt, config, leading_instructions=state.history.instructions)

        instructions_closed = (state.history.instructions_closed or state.active is not None
                               or len(entries) > state.history.instructions)
        for queued in state.queue:
            messages = self._check_prompt(queued, config, rewritten, tool_conflict_code="tool_name_conflict")
            if config.api == "anthropic_messages":
                messages, _ = self._arrange_anthropic_prompt(messages, instructions_closed and not queued.reset, config)
            # Remembered tools and tools from earlier Prompts are checked when their definitions are seen.
            effective = replace(queued, tools=[item.tool for item in config.tools] + (queued.tools or []))
            body, _ = codec.request([Entry(message) for message in messages], effective, config)
            if config.api == "anthropic_messages":
                self._check_anthropic_request_end(body)
            instructions_closed = True

        state.history.entries = entries
        state.history.raise_thinking_floor("id_rewrite" if rewritten else "api_switch")
        state.call_id_count = count
        state.call_id_aliases = aliases
        state.call_ids.update(dict.fromkeys(rewritten.values(), True))
        state.derive_evidence.extend(
            {"event": "call_id_rewritten", "old_call_id": old, "call_id": new}
            for old, new in rewritten.items()
        )

    @staticmethod
    def _check_scheme(ctx, config):
        needs = [need for need in NEEDS if need in ctx.network_bindings]
        if config.scheme == "http" and len(needs) == 1 and needs[0] != "provider_open":
            raise sdk.Fail("HTTP requires the keyless provider_open need", code="insecure_provider")

    def _endpoint(self, ctx):
        bound = [(need, ctx.network_bindings[need]) for need in NEEDS if need in ctx.network_bindings]
        if len(bound) != 1:
            raise sdk.Fail("Bind exactly one of provider, provider_key or provider_open",
                           code="provider_binding")
        (need, host), = bound
        headers = REGISTRY[self.config.api].headers(self.config)
        if need in AUTH:
            header, prefix, variable = AUTH[need]
            placeholder = os.environ.get(variable)
            if not placeholder:
                raise sdk.Fail("The provider credential placeholder is missing",
                               code="provider_credential")
            headers[header] = prefix + placeholder
        authority = f"[{host}]" if ":" in host else host
        if self.config.port is not None:
            authority += f":{self.config.port}"
        return f"{self.config.scheme}://{authority}{self.config.endpoint_path}", headers

    def advance(self, ctx: sdk.Context, batch: sdk.Batch) -> None:
        for record in self.state.derive_evidence:
            ctx.evidence(record)
        self.state.derive_evidence.clear()
        if any(self.fail_call.matches(event) for event in batch.timers):
            code = self.state.failure_code
            message = {
                "provider_unavailable": "The provider did not return a usable reply",
                "model_mismatch": "The returned model did not match expect_model",
            }[code]
            raise sdk.Fail(message, code=code)
        if any(self.tool_timeout.matches(event) for event in batch.timers):
            self._timeout(ctx)
        for event in batch.inputs:
            if self.prompt.matches(event):
                self._enqueue(ctx, event.value)
            elif self.tool_result.matches(event):
                self._receive_tool(ctx, event)
        if any(self.arm_timeout.matches(event) for event in batch.timers):
            active = self.state.active
            if active is not None and active.pending:
                ctx.set_timer(self.tool_timeout, after=self.config.tool_timeout)
        if any(self.ready.matches(event) for event in batch.timers):
            self.state.ready_scheduled = False
            if self.state.active is None and self.state.queue:
                self._begin(self.state, self.config, self.state.queue.pop(0))
            if self.state.active is not None:
                self._call_provider(ctx)

    def _wake(self, ctx):
        if not self.state.ready_scheduled and self.state.failure_code is None:
            self.state.ready_scheduled = True
            ctx.set_timer(self.ready, after=0)

    def _enqueue(self, ctx, prompt):
        # A scenario may start without a binding. The first input requires one.
        self._endpoint(ctx)
        prompt = self._check_incoming_prompt(self.state, self.config, prompt)
        self.state.queue.append(prompt)
        if self.state.active is None:
            self._wake(ctx)

    @classmethod
    def _check_incoming_prompt(cls, state, config, prompt):
        aliases = state.call_id_aliases if REGISTRY[config.api].CALL_ID is not None else {}
        cls._check_prompt(prompt, config, aliases)
        return replace(prompt, state=sdk.ABSENT)

    @staticmethod
    def _check_prompt(prompt, config, aliases, *, tool_conflict_code="duplicate_tool"):
        _prompt_trim_target(prompt, config)
        messages = [rewrite_call_ids(message, aliases) for message in prompt.messages]
        for message in messages:
            validation.check_message(message, config)
        if config.api == "anthropic_messages":
            validation.check_anthropic_settings(config, prompt)
        attached = {item.tool.name for item in config.tools}
        names = set()
        for tool in prompt.tools or []:
            validation.check_tool_name(tool.name, config)
            tool_input_schema(tool.input_schema)
            if tool.name in attached or tool.name in names:
                code = tool_conflict_code if tool.name in attached else "duplicate_tool"
                raise sdk.Fail(f"Duplicate tool name {tool.name!r}", code=code)
            names.add(tool.name)
        if isinstance(prompt.tool_choice, prompts.ToolChoiceTool):
            validation.check_tool_name(prompt.tool_choice.name, config)
        try:
            jsonschema_subset.check_format(prompt.response_format)
        except (ValueError, RecursionError) as error:
            raise sdk.Fail(str(error), code="invalid_response_format") from None
        return messages

    @staticmethod
    def _arrange_anthropic_prompt(messages, instructions_closed, config):
        later = []
        last_user = None
        for index, message in enumerate(messages):
            if message.role not in INSTRUCTIONS:
                instructions_closed = True
                if message.role in ("user", "tool"):
                    last_user = index
            elif instructions_closed:
                later.append(index)
        moved = 0
        if later:
            if config.anthropic_system_messages == "refuse":
                raise sdk.Fail("System and developer messages must come first", code="system_position")
            if last_user is None:
                raise sdk.Fail("Inline instructions require a user or tool-result turn in the Prompt",
                               code="system_position")
            instruction_indices = set(later)
            order = [index for index in range(len(messages)) if index not in instruction_indices]
            insertion = order.index(last_user) + 1
            moved = sum(old != new for new, old in enumerate(later, insertion))
            order[insertion:insertion] = later
            messages = [messages[index] for index in order]
        if messages and messages[-1].role == "assistant":
            raise sdk.Fail("Anthropic Prompts cannot end with an assistant message", code="assistant_last")
        return messages, moved

    @staticmethod
    def _check_anthropic_request_end(request):
        messages = request["messages"]
        if messages and messages[-1]["role"] == "assistant":
            raise sdk.Fail("Anthropic requests cannot end with an assistant message", code="assistant_last")

    @staticmethod
    def _system_prefix(state):
        system = state.history.system
        if system is None:
            return []
        return [Entry(prompts.Message(role="system", content=[prompts.PartText(text=system)]))]

    @classmethod
    def _begin(cls, state, config, prompt):
        target = _prompt_trim_target(prompt, config)
        messages = prompt.messages
        moved = 0
        if config.api == "anthropic_messages":
            messages, moved = cls._arrange_anthropic_prompt(
                messages, state.history.instructions_closed and not prompt.reset, config,
            )
        previous_calls = [] if prompt.reset else state.unanswered
        environment = Counter(previous_calls)
        aliases = state.call_id_aliases if REGISTRY[config.api].CALL_ID is not None else {}
        seen_ids = {aliases.get(call_id, call_id) for call_id in previous_calls}
        if not prompt.reset:
            seen_ids.update(aliases.get(call_id, call_id) for entry in state.history.entries
                            for call_id in entry.call_ids())
        in_prompt = Counter()
        last_calls = Counter()
        seen_other_role = False
        for message in messages:
            if message.role != "tool":
                seen_other_role = True
                last_calls = Counter(part.id for part in message.content if isinstance(part, prompts.PartToolCall))
                for call_id, count in last_calls.items():
                    wire_id = aliases.get(call_id, call_id)
                    if wire_id in seen_ids or count > 1:
                        raise sdk.Fail(f"Tool call ID {call_id!r} is already used", code="call_id_reused")
                    seen_ids.add(wire_id)
                in_prompt.update(last_calls)
                continue
            for part in message.content:
                call_id = part.call_id
                if call_id in in_prompt:
                    if call_id not in last_calls or in_prompt[call_id] > last_calls[call_id]:
                        raise sdk.Fail("Only tool messages may follow a call before its result",
                                       code="tool_result_order")
                    last_calls[call_id] -= 1
                    pending = in_prompt
                elif call_id in environment:
                    if seen_other_role:
                        raise sdk.Fail("Environment tool results must come first", code="tool_results_first")
                    pending = environment
                else:
                    raise sdk.Fail(f"No pending tool call {call_id!r}",
                                   code="tool_result_not_pending")
                if not pending[call_id]:
                    raise sdk.Fail(f"Tool call {call_id!r} must have exactly one result", code="missing_tool_result")
                pending[call_id] -= 1
        if any(environment.values()) or any(in_prompt.values()):
            raise sdk.Fail("The Prompt must answer every tool call once", code="missing_tool_result")
        if prompt.reset:
            state.history = History(system=config.system)
        state.unanswered = []
        history = state.history
        start = len(history.entries)
        had_leading_assistant_or_tool = history.starts_with_assistant_or_tool()
        history.extend_prompt(messages)
        state.call_ids.update(dict.fromkeys(in_prompt, True))
        trimmed = 0
        if not _budget_exhausted(state, config):
            trimmed, removed = history.trim(
                target, config, cls._system_prefix(state), start,
            )
            start -= len(removed)
            if prompt.tools is not None and prompt.tools != state.environment_tools:
                history.raise_thinking_floor("tools_changed")
        state.active = Turn(
            replace(prompt, messages=[]), trimmed, history_start=start,
            had_leading_assistant_or_tool=had_leading_assistant_or_tool,
            previous_environment_calls=previous_calls,
            system_moved=moved,
        )

    @staticmethod
    def _request_prompt(state, config):
        active = state.active
        prompt = active.prompt if active is not None else prompts.Prompt()
        # A Prompt's replacement tool list takes effect in history only after it completes.
        environment = prompt.tools if prompt.tools is not None else state.environment_tools
        tools = [item.tool for item in config.tools] + environment
        choice = prompt.tool_choice
        if (active is not None and active.rounds
                and isinstance(choice, (prompts.ToolChoiceRequired, prompts.ToolChoiceTool))):
            choice = prompts.ToolChoiceAuto()
        return replace(prompt, tools=tools, tool_choice=choice)

    @classmethod
    def _prepare_request(cls, state, config):
        active = state.active
        history = state.history
        codec = REGISTRY[config.api]
        history.entries, omitted = limit_images(history.entries, config.max_images_resent)
        active.trimmed_images += omitted
        if omitted:
            history.raise_thinking_floor("image_note")
            history.last_input = None
            history.accounted = 0
        if config.api == "anthropic_messages":
            anthropic_messages.fold_inline_system(history, config)
        entries, thinking_omitted = history.request_entries(config)
        prefix = cls._system_prefix(state)
        entries = prefix + entries
        if codec.CALL_ID is not None and state.call_id_aliases:
            entries = [
                replace(entry, message=rewrite_call_ids(entry.message, state.call_id_aliases))
                for entry in entries
            ]
        prompt = cls._request_prompt(state, config)
        _prompt_trim_target(prompt, config)
        if config.api == "anthropic_messages":
            validation.check_anthropic_settings(config, prompt)
        request, losses = codec.request(entries, prompt, config, leading_instructions=len(prefix) + history.instructions)
        if config.api == "anthropic_messages" and active.pause_start is None:
            cls._check_anthropic_request_end(request)
        body = json.dumps(request, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        return body, entries, losses, omitted, thinking_omitted

    def _call_provider(self, ctx):
        config = self.config
        active = self.state.active
        history = self.state.history
        if _budget_exhausted(self.state, config):
            message = (history.entries[-1].message if active.pause_start is not None
                       else prompts.Message(role="assistant", content=[]))
            self._finish(ctx, message, "budget", rollback=active.rounds == 0)
            return
        endpoint, headers = self._endpoint(ctx)
        body, entries, losses, omitted, thinking_omitted = self._prepare_request(self.state, config)
        reasoning_dropped = losses.count("reasoning") + losses.count("opaque_reasoning")
        reply, attempts, failure = self._exchange(ctx, endpoint, headers, body)
        model_check = "not_checked"
        if reply is not None:
            if reply.model is None:
                model_check = "unverified"
            elif config.expect_model is not None:
                model_check = "matched" if reply.model in config.expect_model else "mismatch"
                if model_check == "mismatch":
                    failure = "model_mismatch"
        evidence = {
            "event": "provider_call", "prompt_id": active.prompt.id, "round": active.rounds,
            "attempts": attempts, "expect_model": model_check,
            "model": reply.model if reply is not None else None,
            "trimmed_turns": active.trimmed_turns, "trimmed_images": omitted, "wire_losses": losses,
        }
        if thinking_omitted:
            evidence["thinking_omitted"] = {"count": thinking_omitted, "reason": history.thinking_floor_reason}
        if active.system_moved and active.rounds == 0:
            evidence["system_moved"] = active.system_moved
        if reply is not None:
            losses.extend(reply.wire_notes)
            if reply.provider_finish is not None:
                active.provider_finish = reply.provider_finish
                evidence["unknown_finish"] = reply.provider_finish
            if (config.api == "anthropic_messages" and anthropic_messages.drop_mismatched_thinking(config)
                    and reply.input_transformations is not None):
                evidence["input_transformations"] = reply.input_transformations
            if reply.usage is None:
                evidence["usage_estimated"] = True
            if reply.invalid_usage:
                evidence["invalid_usage"] = True
        ctx.evidence(evidence)
        if reasoning_dropped:
            ctx.evidence({"event": "reasoning_dropped", "count": reasoning_dropped,
                          "prompt_id": active.prompt.id, "round": active.rounds})
        if failure is not None:
            if failure == "provider_unavailable" and config.on_failure == "skip":
                self._finish(ctx, prompts.Message(role="assistant", content=[]), "failed", rollback=True)
            else:
                self.state.failure_code = failure
                ctx.set_timer(self.fail_call, after=0)
            return
        reply_entry = Entry(reply.message, raw=reply.raw, api=config.api, model=config.model)
        self.state.call_id_count = reply.call_id_count
        for call_id in reply.filled_call_ids:
            ctx.evidence({"event": "call_id_filled", "call_id": call_id,
                          "prompt_id": active.prompt.id, "round": active.rounds})
        if reply.usage is not None:
            history.last_input = reply.usage.input_tokens
            history.accounted = len(history.entries)
            active.usage = _sum_usage(active.usage, reply.usage)
            self.state.tokens_used += reply.usage.input_tokens + reply.usage.output_tokens
        else:
            input_tokens = sum(estimate_entry(entry, config) for entry in entries)
            self.state.tokens_used += input_tokens + estimate_entry(reply_entry, config)
        active.model = reply.model
        self.state.record_reply(reply_entry)
        if config.api == "anthropic_messages":
            if reply.filled_call_ids:
                history.raise_thinking_floor("id_rewrite")
            elif reply.thinking_prefix_edited:
                history.raise_thinking_floor("rollback")
        self._process_reply(ctx, reply)

    def _exchange(self, ctx, endpoint, headers, body):
        config = self.config
        codec = REGISTRY[config.api]
        policy = config.retry or Retry()
        waits, cap = retry.schedule(policy)
        attempts = []
        for number in range(len(waits) + 1):
            attempt = {"status": None, "fault": None}
            attempts.append(attempt)
            after = None
            try:
                response = ctx.fetch("POST", endpoint, headers=headers, body=body)
            except sdk.NetworkError as error:
                attempt.update(status=error.status, outcome=error.outcome, resolved=error.resolved)
                fault = retry.network_fault(error, policy.uncertain)
            except ConnectionError:
                fault = retry.Fault("connection_error", True)
            else:
                attempt["status"] = response.status
                fault = retry.http_fault(response)
                if fault is None:
                    try:
                        parse = codec.parse_stream if config.stream else codec.parse
                        return parse(
                            response.body, used_ids=self.state.call_ids, call_id_count=self.state.call_id_count,
                        ), attempts, None
                    except StreamError as error:
                        fault = retry.Fault(error.code, True)
                    except (ValueError, KeyError, TypeError, AttributeError, RecursionError, sdk.SchemaError):
                        fault = retry.Fault("invalid_reply", True)
                after = retry.retry_after(response.header("retry-after"), cap)
            attempt["fault"] = fault.code
            if not fault.retryable or number == len(waits):
                return None, attempts, "provider_unavailable"
            retry.wait(waits[number] if after is None else after)

    def _process_reply(self, ctx, reply: Reply):
        active = self.state.active
        over_budget = _budget_exhausted(self.state, self.config)
        attached = {item.tool.name: item.instance for item in self.config.tools}
        tool_calls = [part for part in reply.message.content if isinstance(part, prompts.PartToolCall)]
        if reply.continue_turn and not tool_calls:
            if active.pause_start is None:
                active.pause_start = len(self.state.history.entries) - 1
            if over_budget:
                self._finish(ctx, reply.message, "budget")
            elif active.rounds >= self.config.max_tool_rounds:
                self._finish(ctx, reply.message, "tool_rounds")
            else:
                active.rounds += 1
                self._wake(ctx)
            return
        active.pause_start = None
        calls = [part for part in tool_calls if part.name in attached]
        if not calls:
            self._finish(ctx, reply.message, reply.finish)
            return
        active.step_indices.append(len(self.state.history.entries) - 1)
        limited = active.rounds >= self.config.max_tool_rounds
        if over_budget or limited:
            for part in calls:
                pending = PendingCall(part.id, attached[part.name], part.name)
                pending.error("token budget" if over_budget else "round limit")
                active.pending.append(pending)
            self._collect(ctx, "budget" if over_budget else "tool_rounds")
            return
        active.rounds += 1
        for part in calls:
            pending = PendingCall(part.id, attached[part.name], part.name)
            self.state.dispatch_ids[part.id] = True
            active.pending.append(pending)
            if part.arguments is None:
                pending.error("invalid tool arguments")
            else:
                ctx.emit(self.tool_call, ToolCall(
                    call_id=pending.call_id, name=part.name, arguments=part.arguments,
                ), to=pending.instance)
        # Separate the scheduling of a timeout and any continuation from the charged fetch.
        ctx.set_timer(self.arm_timeout, after=0)
        if all(call.result is not None for call in active.pending):
            self._collect(ctx)

    def _receive_tool(self, ctx, event):
        active = self.state.active
        result = event.value
        pending = next((
            call for call in active.pending
            if call.call_id == result.call_id and call.instance == event.sender and call.result is None
        ), None) if active is not None else None
        if pending is None:
            ctx.evidence({
                "event": "ignored_tool_result", "call_id": result.call_id, "sender": event.sender,
                "reason": (
                    "late_or_unmatched_sender" if result.call_id in self.state.dispatch_ids else "unknown_call"
                ),
            })
            return
        content = [_part_in_binding(part, prompts) for part in result.content]
        validation.check_tool_content(content, self.config)
        pending.result = prompts.PartToolResult(
            call_id=pending.call_id, content=content, structured=result.structured,
            is_error=result.is_error,
        )
        if all(call.result is not None for call in active.pending):
            ctx.cancel_timer(self.tool_timeout)
            self._collect(ctx)

    def _timeout(self, ctx):
        active = self.state.active
        if active is not None and active.pending:
            for call in active.pending:
                if call.result is None:
                    call.error("tool timeout")
            self._collect(ctx)

    def _collect(self, ctx, finish=None):
        active = self.state.active
        entries = self.state.history.entries
        message = entries[active.step_indices[-1]].message
        attached_ids = {call.call_id for call in active.pending}
        result_message = prompts.Message(role="tool", content=[call.result for call in active.pending])
        active.pending = []
        active.step_indices.append(len(entries))
        entries.append(Entry(result_message))
        remaining = replace(
            message,
            content=[part for part in message.content if
                     not isinstance(part, prompts.PartToolCall) or part.id not in attached_ids],
        )
        has_environment = any(isinstance(part, prompts.PartToolCall) for part in remaining.content)
        if finish is not None or has_environment:
            self._finish(ctx, remaining, finish or "tool_calls", final_step=active.step_indices[-2])
        else:
            self._wake(ctx)

    def _finish(self, ctx, message, finish, *, final_step=None, rollback=False):
        state = self.state
        active = state.active
        state.record_open_calls(message)
        if state.unanswered:
            finish = "tool_calls"
        parsed = sdk.ABSENT
        format = active.prompt.response_format or self.config.response_format
        if format is not None and finish == "stop":
            text = "".join(part.text for part in message.content if isinstance(part, prompts.PartText))
            schema = format.schema if format.kind == "json_schema" else {"type": "object"}
            try:
                value = jsonschema_subset.loads(text)
                if jsonschema_subset.validates(value, schema):
                    parsed = value
                else:
                    finish = "invalid_output"
            except (ValueError, RecursionError):
                finish = "invalid_output"
        meta = {"error": "provider_unavailable"} if finish == "failed" else {
            "trimmed_turns": active.trimmed_turns, "trimmed_images": active.trimmed_images,
        }
        if active.provider_finish is not None and finish != "failed":
            meta["provider_finish"] = active.provider_finish
        steps = []
        history = state.history.entries
        removed_pause = active.pause_start is not None and finish in ("budget", "tool_rounds")
        if removed_pause:
            count = len(history) - active.pause_start
            del history[active.pause_start:]
            state.history.thinking_floor = min(state.history.thinking_floor, state.history.assistant_count())
            state.history.last_input = None
            state.history.accounted = 0
            ctx.evidence({"event": "paused_assistant_removed", "count": count, "finish": finish,
                          "prompt_id": active.prompt.id, "round": active.rounds})
        for assistant, results in zip(active.step_indices[::2], active.step_indices[1::2]):
            result = history[results].message
            ids = {part.call_id for part in result.content}
            step = history[assistant].message
            steps.extend((
                _completion_message(replace(step, content=[
                    part for part in step.content
                    if (part.id in ids if isinstance(part, prompts.PartToolCall) else assistant != final_step)
                ])),
                _completion_message(result),
            ))
        ctx.emit(self.completion, completions.Completion(
            prompt_id=active.prompt.id, message=_completion_message(message), steps=steps,
            finish=finish, usage=active.usage, model=active.model, parsed=parsed, meta=meta,
        ))
        self._close_turn(state, self.config, finish, rollback=rollback, removed_pause=removed_pause)
        if state.queue:
            self._wake(ctx)

    @classmethod
    def _close_turn(cls, state, config, finish, *, rollback=False, removed_pause=False):
        if rollback:
            omitted = ("[omitted: token budget used up]" if finish == "budget"
                       else "[omitted after a provider failure]")
            cls._rollback_prompt(state, omitted)
        else:
            # A completed Prompt seals the instruction prefix.
            state.history.instructions_closed = True
            if state.active.prompt.tools is not None:
                state.environment_tools = state.active.prompt.tools
        if config.api == "anthropic_messages":
            anthropic_messages.fold_inline_system(state.history, config, removed_pause=removed_pause)
        state.active = None

    @staticmethod
    def _rollback_prompt(state, omitted):
        active = state.active
        history = state.history
        start = active.history_start
        previous_calls = set(active.previous_environment_calls)
        retained = []
        # Only the Prompt's leading tool messages can answer the previous Completion.
        for entry in history.entries[start:]:
            message = entry.message
            if message.role != "tool":
                break
            content = [
                replace(part, content=[prompts.PartText(text=omitted)],
                        structured=sdk.ABSENT)
                for part in message.content if part.call_id in previous_calls
            ]
            if content:
                retained.append(Entry(replace(message, content=content)))
        history.entries[start:] = retained
        history.instructions = min(history.instructions, start)
        if not active.had_leading_assistant_or_tool and history.starts_with_assistant_or_tool():
            history.drop_leading_assistant_and_tool()
        if retained:
            history.raise_thinking_floor("rollback")
        else:
            history.thinking_floor = min(history.thinking_floor, history.assistant_count())
        history.last_input = None
        history.accounted = 0


def _sum_usage(total, round_usage):
    if total is None:
        return round_usage
    counts = {}
    for item in fields(round_usage):
        current, previous = getattr(round_usage, item.name), getattr(total, item.name)
        if current is None and previous is None:
            counts[item.name] = None
        else:
            counts[item.name] = (current or 0) + (previous or 0)
    return completions.Usage(**counts)
