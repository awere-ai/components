# AWERE LLM agent

`awere-ai.llm-agent.agent` 0.1.0 accepts an AWERE Prompt and emits one
Completion. The agent keeps its own history and uses the AWERE mediator
for turn-based, stateless requests and replies using the wire format selected
by `api`, Chat Completions or Anthropic Messages. The scope excludes realtime
duplex streams, conversations kept by the server, and agents run by the provider.

The [LLM design](../docs/llm.md) describes the shared `awere-ai.messages` 1.0
contract and the agent's behaviour.

## Ports

| Direction | Port | Schema | Behaviour |
|---|---|---|---|
| In | `prompt` | `awere-ai.messages.prompt` 1.0 | Append messages and request a reply. |
| Out | `completion` | `awere-ai.messages.completion` 1.0 | Assistant message, attached-tool steps, usage, finish, and optional parsed output. |
| Out | `tool_call` | `awere-ai.messages.tool-call` 1.0 | Direct a call to the instance from the attached tool definition. |
| In | `tool_result` | `awere-ai.messages.tool-result` 1.0 | Accept a result from the called instance using the emitted `call_id`. |

## Configuration

The config schema is `awere-ai.llm-agent.config` 1.0. Choose
`max_context_tokens` for the model and endpoint. Durations use AWERE strings
in seconds, for example `"60"` or `"1/2"`.

| Setting | Default | Behaviour |
|---|---|---|
| `api` | Required | Selects the wire dialect. |
| `model` | Required | Model identifier, sent as supplied. |
| `max_context_tokens` | Required | Total context before reserving room for output. |
| `path` | Per dialect | Absolute path on the bound route. |
| `scheme` | `https` | Only `provider_open` allows `http`. |
| `port` | Scheme default | Port on the bound host. |
| `expect_model` | Unset | Allowlist of returned model names. A mismatch fails and a missing name is recorded as unverified. |
| `system` | Unset | Prepend a system instruction when the conversation starts or resets. |
| `max_output_tokens` | Unset | Output cap. A Prompt can override it for one turn. |
| `output_reserve` | `4096` | Local trimming reserve when both output limits are unset. |
| `trim_to` | `"0.7"` | Decimal string from `"0.1"` up to but excluding 1. Trim toward this fraction of the input target. |
| `temperature` | Unset | Sampling temperature. |
| `top_p` | Unset | Sampling probability mass. |
| `stop` | Unset | Stop sequence string or array of strings. |
| `reasoning` | Unset | Object with optional `effort` and `budget_tokens`. Effort matches `[a-z]+` and is sent as supplied. |
| `response_format` | Unset | Default structured output format. A Prompt can override it. |
| `stream` | `false` | Request server-sent events (SSE). |
| `extra_body` | `{}` | Additional request fields, passed through as given. The selected dialect refuses its reserved keys and the fields its section lists. |
| `max_images_resent` | `4` | Image count that triggers replacement of older images. |
| `image_token_estimate` | `1000` | Estimated cost per image for trimming and missing usage. |
| `tools` | `[]` | Attached tools as `[{tool: ToolDefinition, instance: Name}]`. |
| `max_tool_rounds` | `8` | Maximum dispatched rounds per Prompt. |
| `tool_timeout` | `"60"` | Logical deadline for attached calls in a round. |
| `allow_links` | `false` | Allow supported link parts with absolute HTTPS URLs. |
| `retry` | `{waits: ["2","10","30","90"], retry_after_cap: "120", uncertain: false}` | Retry schedule and policy for uncertain mediator outcomes. |
| `token_budget` | Unset | Run-wide input and output token limit. |
| `on_failure` | `fail` | Select `fail` or `skip`. |

- `anthropic_messages` selects [Anthropic Messages](#anthropic-messages) and takes the optional `anthropic_messages` object.
- `chat_completions` selects [Chat Completions](#chat-completions) and takes the optional `chat_completions` object.

Both dialect objects may be present, and the agent uses the one named by
`api` while the schema checks the unused object.
When the selected object is absent or `{}`, the agent applies its defaults.
The agent also applies the nonempty retry defaults when
`retry.waits` is omitted.

## Behaviour

- **History and trimming.** The agent trims older exchanges as units,
  protecting the leading instructions, current Prompt and tool pairings.
  The estimate counts replayed reasoning, so the agent can trim a conversation
  before it reaches the provider's context limit.
  [Input target, estimates and Prompt processing](../docs/llm.md#34-one-prompt)
- **Images.** Recorded requests have AWERE's 64 MiB `max_body` ceiling.
  [Image replay limits and history notes](../docs/llm.md#37-images-in-the-history)
- **Links.** A new live exchange may retrieve changed content at the same URL.
  [Link validation and recording](../docs/llm.md#38-links)
- **Tools.** The caller supplies and answers environment tools. Omit
  `Prompt.tools` to keep the previous list or send `[]` to clear it. A reset
  discards history and outstanding environment calls. The agent dispatches
  attached tools, then uses their results to continue the turn.
  [Prompt validation and environment calls](../docs/llm.md#34-one-prompt) ·
  [Attached-tool loop and call IDs](../docs/llm.md#310-attached-tools)
- **Faults and retries.** Retry policy controls which faults permit another
  attempt and the wait before it. With an empty waits list, the agent makes
  one attempt. [Retryable faults, timing and rollback](../docs/llm.md#39-faults-and-retries)
- **Token budget.** The run-wide count survives a reset.
  [Budget limits and usage evidence](../docs/llm.md#34-one-prompt)
- **Streaming.** The agent emits the assembled reply as a single Completion.
  [Streaming and logical time](../docs/llm.md#311-streaming)
- **Structured output.** [Schema keywords, parsing and finish rules](../docs/llm.md#34-one-prompt)

## Network needs and presets

Select one optional need on the instance with `network_bindings` and grant its
route key in `network`. For example, use `"network": ["provider.example"]`
and `"network_bindings": {"provider": "provider.example"}`. The agent reads
the host from the binding.

| Need | Credential position | Instance setup |
|---|---|---|
| `provider` | `authorization: Bearer …` | Add `"credentials": {"provider": "llm-provider"}` and grant the same mediated identity on the route. |
| `provider_key` | `x-api-key` | Add `"credentials": {"provider_key": "llm-provider"}` and grant the same mediated identity on the route. Include `x-api-key` in the route's allowed headers. |
| `provider_open` | Keyless | Bind the route with no credential identity. A loopback route can use the preset's named HTTP pin. |

For a credentialed route define `llm-provider` in `credential_identities` with
`use: "mediated"`, a scope covering the host and path, and a public placeholder.
At launch, `awere run --credential llm-provider=LLM_PROVIDER_SECRET …` reads the
secret from that environment variable. The agent receives AWERE's placeholder.
Use a declared route duration for reproducible logical timing.
[Bind a configurable provider](https://awere.dev/latest/guide/sandbox/bind-a-provider/)

Choose a [preset fragment](../docs/llm.md#4-provider-presets-llm-agentpresets)
and merge its `route` map into `network.routes`. Use its `need` as the binding
name, replace `<model>`, and add `max_context_tokens`.
See [preset test status](presets/README.md#test-status).
The presets allow 600 seconds per request. Use streaming for long replies.
Size `limits.requests` for all turns, attached-tool rounds and retries.
[Request-limit formula and worked example](presets/README.md)

Routes should allow `content-type`, the chosen credential header if applicable,
and any additional application headers. Keep `content-type` and `retry-after`
in the response allowlist. The SDK and mediator manage transport headers.
[Network and credential rules](../docs/llm.md#32-network-and-credentials)

## Continue from a checkpoint with another model

Save this example change set as `another-model.json`.

```json
{
  "format": "awere.change-set",
  "version": 1,
  "changes": [
    {"kind": "set_config", "instance": "agent", "set": {"model": "another-model"}}
  ]
}
```

In a loopback experiment with the route key `provider.test`, derive from a
checkpoint before the next provider request. The next request sends
`"model": "another-model"`.

```sh
awere derive original <checkpoint> --changes another-model.json \
  --source provider.test=live --name another-model --allow-environment-mismatch
```

A derive can change any of the [common settings](#configuration) and the
dialect objects. The resulting config must pass `check_config`. A changed
`system` takes effect with fresh history on the next Prompt with `reset`.
Removing an attached tool or moving it to another instance while its call
is pending gives `tool_pending`. Attaching a tool with a name already in use
by an environment tool gives `tool_name_conflict`. A change to the context
limit, output cap or reserve rechecks the active and queued Prompts at
restore. An input target below 1024 gives `context_too_small`, wrapped in
`history_incompatible` on an API switch.

To switch APIs with `set_config`, use `set` to change `api` and update `path`
and the new dialect's settings as needed. The old object can stay. You can
also supply a complete replacement with `config`. Review the bound route
for the destination API.
Use a whole `config` to unset a typed optional setting such as
`token_budget` or `temperature`, since `set` cannot unset it.

For example, use one of these `changes` entries to switch from
[Anthropic Messages](#anthropic-messages) to [Chat Completions](#chat-completions).

```json
{
  "kind": "set_config",
  "instance": "agent",
  "set": {
    "api": "chat_completions",
    "path": "/v1/chat/completions",
    "chat_completions": {"seed": 7}
  }
}
```

```json
{
  "kind": "set_config",
  "instance": "agent",
  "config": {
    "api": "chat_completions",
    "model": "replacement",
    "max_context_tokens": 4096,
    "output_reserve": 1024,
    "retry": {"waits": []},
    "chat_completions": {"seed": 7}
  }
}
```

A model-only change retains the conversation, subject to the dialect's
[thinking rules](#anthropic-thinking) or [reasoning replay rules](#chat-completions-reasoning).
An API switch uses neutral history for all existing entries, including tool
calls and results. Restore first checks the entire retained history, any
attached results already received, and each queued Prompt against the
destination wire module, before trimming or sending a request. It checks
queued Prompts in order, and a queued `reset` allows a fresh instruction
prefix. Incompatible content or settings, including unsupported media and
queued environment tools that conflict with new attachments, give
`history_incompatible: <code>`. See each dialect's own restore rules for
[Anthropic Messages](#anthropic-restore) and [Chat Completions](#chat-completions-reasoning).

For the provider request, the agent replaces IDs in the history and queued
Prompts that fall outside the destination's pattern with deterministic
`awere_<n>` IDs. It reserves queued call IDs before assigning replacements
and uses the same ID for each call and result. The tools and environment
still answer outstanding calls with their original IDs. Each replacement
records the original and new IDs in `call_id_rewritten`. A change to the
API or model emits one `derive` record with the old and new values on the
next advance.

## Anthropic Messages

Set dialect fields inside `anthropic_messages`.

| Field | Default | Purpose |
|---|---|---|
| `version` | `"2026-10-21"` | Date sent as `anthropic-version`. |
| `beta` | `[]` | Features sent in `anthropic-beta`. |
| `system_messages` | `"inline"` | Select `"inline"` or `"refuse"` for later system and developer instructions. |
| `drop_mismatched_thinking` | `false` | Opt into prefix-mismatch handling while sending thinking. |
| `cache` | Unset | Object with boolean `system`, `tools` and `auto` switches and a `ttl` of `"5m"` or `"1h"`. |

### Anthropic request and coverage

See the [rules for common settings](../docs/llm.md#anthropic-common-setting-rules)
for the default path, required output cap, versioned sampling, structured
output, reasoning budgets and reserved `extra_body` keys. Choose an output cap
with room for both thinking and the answer.

The agent sends Messages turns and content blocks. The
[wire conversion](../docs/llm.md#anthropic-wire-conversion) covers system
and developer placement, images and documents, links, tools, usage, and
version-specific checks on the assembled request. See also
[stream assembly and finish handling](../docs/llm.md#anthropic-streaming-and-finishes).

Bind `provider_key` for the native Messages endpoint, or `provider` for Bearer
authentication. The preset lists both credential headers. [Anthropic preset](presets/anthropic.json)

For offline Prompt validation with manual thinking, use
`PromptChecker.anthropic_thinking()`.

The live tests exercised `claude-haiku-5-5` on the version pinned in the
preset. The [live results](../docs/llm.md#anthropic-messages) list the
scenarios and limits of that coverage.

### Anthropic restore

Two restore refusals apply only to this dialect, a switch during an active
`pause_turn` and an `"inline"` to `"refuse"` change with retained inline
instructions. See [Anthropic restore](../docs/llm.md#anthropic-restore).

### Anthropic thinking

The [thinking floor](../docs/llm.md#anthropic-thinking-floor) defines which
signed and redacted blocks replay, which history or config changes advance
the floor, and what the `drop_mismatched_thinking` beta sends and records.

#### Continue an exported Anthropic run with another key or account

Supply the replacement key through the receiving run's mediated credential
configuration. With a key for the same account, eligible thinking can
continue with the exported history. Thinking from Haiku 5.5, Sonnet 5.5 and
5.6, Opus 5.6, Fable 5.2 and Mythos 5.2 is usable only in the account that
produced it or an account Anthropic considers linked. In another account,
the API drops those blocks without an error, and the model continues without
that reasoning. [Anthropic preserved thinking and accounts](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking#accounts-and-cloud-platforms)

## Chat Completions

Set dialect fields inside `chat_completions`.

| Field | Default | Purpose |
|---|---|---|
| `token_field` | `max_completion_tokens` | Select `max_completion_tokens` or `max_tokens`. |
| `seed` | Unset | Generation seed. |
| `stream_usage` | `true` | Request usage in the stream. |
| `tool_images` | `follow_up_user` | Send tool result images in a following user message or select `refuse`. |

### Chat Completions request and coverage

Bind `provider` for Chat Completions services, or `provider_open` for keyless
local servers.

See the [rules for common settings](../docs/llm.md#chat-completions-common-setting-rules)
for the default path, output limit, reasoning effort, structured output
and reserved `extra_body` keys. An output cap can include hidden reasoning
tokens. A small cap can yield a `length` finish before any visible answer.
To use the endpoint's default cap, leave the cap unset and set
`output_reserve` to the space you want to reserve locally.

The agent sends role-tagged messages and function definitions.
[Wire conversion](../docs/llm.md#chat-completions-wire-conversion) covers media,
tool choices and results, conversion losses, and usage. See also
[stream assembly and finish handling](../docs/llm.md#chat-completions-streaming-and-finishes).

### Chat Completions reasoning

[Reasoning replay and stream assembly](../docs/llm.md#chat-completions-reasoning-replay)
describes which raw fields carry to the next request, what neutral
conversion omits, and how the agent assembles streamed `reasoning_details`.

### Provider notes

| Provider | Notes |
|---|---|
| [OpenRouter](presets/openrouter.json) | Uses `/api/v1/chat/completions`. The preset relies on the service's automatic usage reporting. See [preset test status](presets/README.md#test-status). |
| [DeepSeek](presets/deepseek.json) | Uses `/chat/completions` and `chat_completions.token_field: max_tokens`. In thinking mode with tools, it expects `reasoning_content` for earlier turns and may refuse a model or API switch mid-loop. It requires string content outside user messages. |
| [vLLM](presets/vllm.json) | The preset uses keyless loopback. Tool and reasoning support depends on the configured parsers. Omit image detail when the server does not accept it. |
| [Ollama](presets/ollama.json) | The preset uses keyless loopback. Use image data URLs and omit `tool_choice`. |
| [Gemini](presets/gemini.json) | Uses the beta OpenAI-compatible endpoint at `/v1beta/openai/chat/completions`. The preset disables `chat_completions.stream_usage`. Check which fields the selected model accepts. |
| [OpenAI](presets/openai.json) | Uses the default path and `max_completion_tokens`, which includes reasoning tokens. |

Live coverage used OpenRouter with Qwen and Mistral, including a tool image
and unsigned reasoning replay. [Live results and limits](../docs/llm.md#openrouter-chat-completions)

## Testing a component that talks to the agent

`awere_ai_llm_agent.testing.PromptChecker` is a stable interface of this
package. Use one checker per conversation. `PromptChecker()` uses an offline
Chat Completions config by default. Pass your own agent
`Config` to `PromptChecker(config)` or use the
[manual thinking helper](#anthropic-messages).

```python
from awere_ai_llm_agent.testing import PromptChecker

checker = PromptChecker()
checker.accept(first_prompt)
checker.complete(first_completion)
checker.accept(next_prompt)
```

`accept(prompt)` takes an `awere-ai.messages` Prompt from any binding and
checks its rules and placement in history, including tool-result order and
completeness. It raises `awere_sdk.Fail` with the agent's refusal code and
keeps the existing history on refusal. Call `complete(completion)` after each
accepted Prompt. It takes a Completion from any binding and records the
assistant message and open calls. A failed Completion applies the agent's
history rollback.

The checker works offline with neutral messages. Use the SDK test `Driver`
with a fake provider for tests that depend on raw provider replay, internal
tool rounds, or provider token accounting.

## Build and test

Use public AWERE 0.9.1 with Python 3.12.3 or later and run these commands from
`llm-agent/`. The agent uses only the standard library and the AWERE SDK.

The default build pins the official `docker.io/library/python:3.12-slim`
image for linux/amd64 at
`sha256:c0f2c86bffc717a7b42cb53ff6022ff5f51f25f355ef496fca4b06b316e78fcd`.
It ships `/bin/sh` and Python 3.12.16 as `python3` in `/usr/local/bin`,
meeting AWERE's requirement for `/bin/sh` and `python3` 3.12.3 or later
on `PATH`.

```sh
(cd ../messages && awere-sdk pack)
mkdir -p ../build/schema-cache
cache="$(cd ../build/schema-cache && pwd)"
for schema in message prompt completion tool tool-call tool-result envelope; do
  awere-sdk schema sync "awere-ai.messages.$schema@1.0" --from ../messages/build --cache "$cache"
done
awere-sdk pack --cache "$cache"
awere-sdk check awere_ai_llm_agent.agent:Agent --cache "$cache" --allow-environment-mismatch
pytest -m "not private"
```

The generated bindings are checked in. To resolve their schema documents from
an enclosing AWERE experiment, run `awere install ../messages/build` from
`llm-agent/` inside the initialized experiment, then run `awere-sdk pack`.
The explicit cache recipe also works without an initialized experiment.

The public tests use fake endpoints only. The `slow` test uses OpenSSL to
make an ephemeral CA and a loopback HTTPS server, then runs AWERE at debug,
reruns the recorded exchanges, and verifies both exports. Use
`pytest -m "not slow and not private"` for in-process tests only. To read the
external verbatim archive, run
`AWERE_LLM_PRIVATE_FIXTURES=/path/to/fixture-archive pytest -m private`.

Licensed under Apache-2.0. Third-party fixture notices are in their fixture
directories. [Repository license](../LICENSE)
