"""Stable offline helpers for testing components that send Prompts to the agent."""

from dataclasses import replace

import awere_sdk as sdk

from .agent import Agent, State, _budget_exhausted, _message_in_binding
from .external import awere_ai_messages_completion_v1_0 as completions
from .external import awere_ai_messages_prompt_v1_0 as prompts
from .history import Entry
from .schemas import Config, Reasoning

__all__ = ["PromptChecker"]


def _decode_in_binding[T: sdk.Struct](value: sdk.Struct, binding: type[T]) -> T:
    # The SDK has no public converter between bindings.
    from awere_sdk._schemas import codec_of, root_of

    source = root_of(type(value))
    if source is None:
        raise sdk.SchemaError("Expected an awere-ai.messages schema value")
    # Use the SDK's port encoding, which carries Object bytes alongside their references.
    encoded = codec_of(source).to_value(value)
    target = root_of(binding)
    assert target is not None
    return codec_of(target).from_value(encoded)


class PromptChecker:
    """Check one conversation using neutral Prompts and caller-supplied Completions.

    The default config uses Chat Completions. Supply an agent Config to match
    another deployment, or use anthropic_thinking() for offline Messages tests.
    Both built-in configs use the selected dialect's default settings.
    """

    def __init__(self, config: Config | None = None):
        if config is None:
            config = Config(
                api="chat_completions", model="offline", max_context_tokens=100_000,
                max_output_tokens=4096,
            )
        self._config = Config.decode(config.encode())
        Agent().check_config(self._config)
        self._state = State.for_config(self._config)

    @classmethod
    def anthropic_thinking(cls) -> "PromptChecker":
        """Create an offline Anthropic Messages checker with manual thinking."""
        return cls(Config(
            api="anthropic_messages", model="offline", max_context_tokens=100_000,
            max_output_tokens=4096, reasoning=Reasoning(budget_tokens=1024),
        ))

    def accept(self, prompt: sdk.Struct) -> None:
        """Accept a Prompt from any binding, or raise the agent's sdk.Fail.

        A refusal leaves the conversation unchanged. Call complete() after
        each accepted Prompt before checking the next one.
        """
        if self._state.active is not None:
            raise RuntimeError("Record the previous Completion before accepting another Prompt")
        prompt = _decode_in_binding(prompt, prompts.Prompt)
        prompt = Agent._check_incoming_prompt(self._state, self._config, prompt)
        # Turn preparation can trim or rewrite history before a later wire check fails.
        history = self._state.history
        state = replace(
            self._state,
            history=replace(history, entries=[replace(entry) for entry in history.entries]),
            call_ids=self._state.call_ids.copy(),
        )
        Agent._begin(state, self._config, prompt)
        if not _budget_exhausted(state, self._config):
            Agent._prepare_request(state, self._config)
        self._state = state

    def complete(self, completion: sdk.Struct) -> None:
        """Record the assistant message and open calls from any Completion binding."""
        state = self._state
        if state.active is None:
            raise RuntimeError("Accept a Prompt before recording its Completion")
        value = _decode_in_binding(completion, completions.Completion)
        message = _message_in_binding(value.message, prompts)
        rollback = value.finish == "failed" or (
            value.finish == "budget" and _budget_exhausted(state, self._config)
        )
        if not rollback:
            state.record_reply(Entry(message))
        state.record_open_calls(message)
        Agent._close_turn(state, self._config, value.finish, rollback=rollback)
