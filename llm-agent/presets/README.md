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

The Anthropic Messages preset pins `anthropic_version` to `2026-10-21` and
supplies the required `max_output_tokens`. The agent applies the version
rules locally and omits `temperature`, `top_p` and `top_k` at that version.
[Anthropic API versions](https://platform.claude.com/docs/en/api/versioning)

`anthropic.json` is the only preset that uses `anthropic_messages`. The
OpenRouter and vLLM presets both use `chat_completions`. Messages-compatible
servers such as OpenRouter and vLLM leave their accepted `anthropic-version`
values undocumented. Pin `"anthropic_version": "2023-06-01"` in a Messages
preset when the server or the sampling settings require it. [OpenRouter Messages support](https://openrouter.ai/docs/cookbook/coding-agents/claude-code-integration) [vLLM Messages support](https://docs.vllm.ai/en/stable/serving/online_serving/)

For models that reject a forced tool choice, use `auto` with `strict: true`
on the tool definitions. Strict mode constrains the arguments if the model
calls the tool. [Anthropic tool choice and model support](../README.md#anthropic-messages-coverage)

The Chat Completions presets omit the cap and reserve 4096 tokens locally by default.
Set `max_context_tokens` at least 1024 above that cap or reserve. With the
presets' default 4096, the minimum is 5120.
When changing models at a checkpoint, use the [derive example](../README.md#continue-from-a-checkpoint-with-another-model).
In either API, send tool results with the call IDs supplied by the agent.

## Test status

- `anthropic.json` is marked `tested against the live service on 2026-12-22`.
  The live tests used `claude-haiku-5-5` with the `provider_key` binding and a
  2,048-token output cap in place of the preset's 4,096-token cap.
- `openrouter.json` is marked `from the documentation, not tested`.
  The live runs used its route and headers with `qwen/qwen3.7-flash` and
  `mistralai/mistral-5-nano`. They requested usage in the stream. The preset
  sets `stream_usage: false`.
- The remaining presets are marked `from the documentation, not tested`.

[Live test coverage](../../docs/llm.md#tested-against-live-services)
