# Provider preset request limits

AWERE counts mediated requests per agent instance and route. Set the route's
`limits.requests` to cover the upper bound.

```text
Requests ≤ Prompts × (1 + max_tool_rounds) × (1 + len(retry.waits))
Room Prompts per member ≤ max_turns_per_member + 1
```

The first request of a Prompt comes before any tool rounds. The first attempt
of each request comes before any retries. In a room, the extra Prompt covers
the `first` opening.

For 100 turns per member, 8 tool rounds and 4 configured retry waits, the
presets allow `(100 + 1) × (1 + 8) × (1 + 4) = 4545` requests per member.
Recalculate the limit when those settings change. A low cap can cause a
mediator denial mid-run even if every earlier request succeeded.

`anthropic.json` is the only preset that uses `anthropic_messages`. It pins
`anthropic_messages.version` to `"2026-10-21"` and supplies the required
`max_output_tokens`. See [version and sampling rules](../../docs/llm.md#anthropic-common-setting-rules)
for choosing a version on a Messages-compatible server.

The Messages preset's thinking and tool settings follow the
[Anthropic tool choice and model rules](../../docs/llm.md#anthropic-wire-conversion).

OpenRouter and Gemini set `chat_completions.stream_usage: false`. DeepSeek
sets `chat_completions.token_field: "max_tokens"`.

The Chat Completions presets omit the cap and reserve 4096 tokens locally by default.
Set `max_context_tokens` at least 1024 above that cap or reserve. With the
presets' default 4096, the minimum is 5120.
When changing models or APIs at a checkpoint, use the [derive examples](../README.md#continue-from-a-checkpoint-with-another-model).
See [tool result call IDs](../../docs/llm.md#310-attached-tools).

## Test status

- `anthropic.json` is marked `tested against the live service on 2026-12-22`.
  The live tests used `claude-haiku-5-5` with the `provider_key` binding and a
  2,048-token output cap in place of the preset's 4,096-token cap.
- `openrouter.json` is marked `from the documentation, not tested`.
  The live runs used its route and headers with `qwen/qwen3.7-flash` and
  `mistralai/mistral-5-nano`. Those runs requested usage in the stream.
- The remaining presets are marked `from the documentation, not tested`.

[Live test coverage](../../docs/llm.md#tested-against-live-services)
