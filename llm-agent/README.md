# AWERE LLM agent

`awere-ai.llm-agent.agent` 0.1.0 answers neutral AWERE Prompts through a
mediated Chat Completions or Anthropic Messages endpoint. It keeps conversation history, runs attached
tools, and emits one Completion per Prompt. Provider exchanges are recorded
inputs. The agent declares deterministic behavior given the same inputs and
replies.

## Ports

| Direction | Port | Schema | Behavior |
|---|---|---|---|
| In | `prompt` | `awere-ai.messages.prompt` 1.0 | Append messages and request a reply. Prompts received during tool calls queue in delivery order. |
| Out | `completion` | `awere-ai.messages.completion` 1.0 | Assistant message, attached-tool steps, usage, finish, and optional parsed output. |
| Out | `tool_call` | `awere-ai.messages.tool-call` 1.0 | Directed to the instance from the attached tool definition. |
| In | `tool_result` | `awere-ai.messages.tool-result` 1.0 | Accept a result from the called instance using the emitted `call_id`. |

A Prompt can supply environment tools. Omit `tools` to keep the previous list
or send `[]` to clear it. A Completion returns environment calls to the caller.
The next Prompt must answer every outstanding call once before any other
messages, or reset the conversation. A Prompt can also include complete tool
exchanges by providing an assistant tool call followed by its result, with
only tool messages in between. An intervening role raises `tool_result_order`. Missing
or duplicate results for these calls or pending environment calls raise
`missing_tool_result`. Results with no matching call raise `tool_result_not_pending`.
Attached tools receive calls in parallel and their results are
returned in call order. After the logical tool deadline, a missing result
becomes a tool error. Late and unknown results appear in evidence. A reset
discards history and outstanding environment calls. The run-wide token count
survives a reset.

## Configuration

The config schema is `awere-ai.llm-agent.config` 1.0. Choose
`max_context_tokens` for the model and endpoint. Durations use AWERE strings in
seconds, for example `"60"` or `"1/2"`.

| Setting | Default | Behavior |
|---|---|---|
| `api` | Required | `chat_completions` or `anthropic_messages`. |
| `model` | Required | Provider model identifier. |
| `path` | `/v1/chat/completions` for Chat Completions, `/v1/messages` for Anthropic | Absolute path on the bound route. |
| `scheme`, `port` | `https`, scheme default | The requested authority. Only `provider_open` allows `http`. |
| `anthropic_version`, `anthropic_beta` | `"2026-10-21"`, `[]` for Anthropic | Set the Messages version date and beta features. Pin `anthropic_version` to `"2023-06-01"` when the server or the sampling settings require it. |
| `anthropic_system_messages` | `"inline"` | Select `"refuse"` to reject later system and developer messages locally. |
| `anthropic_drop_mismatched_thinking` | `false` | Enable the Anthropic beta that drops mismatched thinking when a request sets thinking. |
| `expect_model` | Unset | Allowlist of returned model names. A mismatch fails and a missing name is recorded as unverified. |
| `system` | Unset | Prepend a system instruction when the conversation starts or resets. |
| `max_output_tokens` | Unset | Required in Anthropic config. Chat Completions omits the token field when the config and Prompt both leave it unset. A Prompt can override the config for one turn. |
| `output_reserve` | `4096` | Tokens reserved for trimming when the config and Prompt both leave the output limit unset. |
| `token_field` | `max_completion_tokens` | Select `max_completion_tokens` or `max_tokens`. |
| `temperature`, `top_p`, `seed`, `stop` | Unset | Generation settings. `stop` accepts a string or an array of strings. |
| `reasoning` | Unset | Pass `effort` as a lowercase string. Anthropic uses adaptive thinking for effort and also accepts `budget_tokens` on its own. A budget must be at least 1024 and below both the configured and effective Prompt output caps. |
| `cache` | Unset | Anthropic only. Set `system` or `tools` for a breakpoint on the last block or definition, and `auto` for automatic caching. `ttl` accepts `5m` or `1h`. |
| `response_format` | Unset | Default `json_schema` format or, for Chat Completions, `json_object`. A Prompt can override it. |
| `stream`, `stream_usage` | `false`, `true` | Request SSE. `stream_usage` applies to Chat Completions. |
| `extra_body` | `{}` | Provider-specific fields. Agent-owned keys are refused. |
| `max_context_tokens` | Required | Total context. Leave at least 1024 tokens for input after subtracting the configured `max_output_tokens` or, when unset, `output_reserve`. A smaller remainder gives `context_too_small`. |
| `trim_to` | `"0.7"` | Decimal string from `"0.1"` up to but excluding 1. Once above the input target, trim toward this fraction of the target. |
| `max_images_resent`, `image_token_estimate` | `4`, `1000` | Threshold for replacing older images with notes and estimated tokens per image. |
| `tools` | `[]` | Attached tools as `[{tool, instance}]`. Names must be unique across attached and environment tools. |
| `max_tool_rounds`, `tool_timeout` | `8`, `"60"` | Maximum dispatched rounds per Prompt and logical deadline per round. |
| `tool_images` | `follow_up_user` | On Chat Completions, send images from tool results in a following user message, or select `refuse`. |
| `allow_links` | `false` | Allow absolute HTTPS image links and, for Anthropic, PDF document links. |
| `retry` | `{waits: ["2","10","30","90"], retry_after_cap: "120", uncertain: false}` | One retry per wait. An empty waits list disables retries. Enable `uncertain` to retry exchanges whose mediator outcome is uncertain. |
| `token_budget` | Unset | Run-wide input and output limit. The reply that reaches the limit keeps its finish and any parsed output unless attached calls need budget errors or an Anthropic turn is paused. Further Prompts complete with `finish: "budget"` and roll back like `skip`. |
| `on_failure` | `fail` | Fail with `provider_unavailable` or select `skip` to emit a failed Completion. |

API-dependent defaults and nonempty retry defaults are applied by the agent.
The trimming estimate counts replayed reasoning, including both `reasoning`
and `reasoning_details` on Chat Completions, so a conversation may be trimmed
before it reaches the provider's context limit.
Structured output supports `type`, `properties`, `required`,
`additionalProperties`, `items`, `enum`, `const`, `minimum`, `maximum`,
`minLength`, `maxLength`, `minItems` and `maxItems`. Unrecognized
keywords are refused. An otherwise successful structured reply that fails
JSON parsing or validation returns `invalid_output` with its original text.
A truncated reply keeps `finish: "length"`.
Replies without valid usage count estimated request and reply tokens toward
the budget and record `usage_estimated` in the evidence.

On reasoning models, an output cap such as `max_completion_tokens` can include
hidden reasoning tokens. A small cap can yield a `length` finish before any
visible answer. For Chat Completions, leave the cap unset to use the provider's
default and set `output_reserve` to the space you want to reserve locally.
For Anthropic, choose an explicit cap with room for thinking and the answer.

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
  --source provider.test=live --name another-model
```

A derive can also change the API, path, scheme, port, generation settings
listed in Design §3.3, including the Anthropic settings, `cache`, `trim_to`
and `output_reserve`. Tool settings, retry and budget policies, the expected
model and the system instruction can also change. The derived system instruction
takes effect on the next Prompt with `reset`. The new config must pass the destination API's
checks. A change that removes an attached tool or moves it to another instance
while its call is pending is refused with `tool_pending`. Adding an attached
tool whose name is already used by an environment tool gives `tool_name_conflict`.
A change to the context limit or output reserve is refused at restore with
`context_too_small` if it leaves an active or queued Prompt fewer than 1024
input tokens.

The agent records the old and new API and model in `derive` evidence on the
next advance. On an API switch, restore checks the retained history, attached
tool results received so far and every queued Prompt against the destination
API. It refuses incompatible content or Prompt settings with
`history_incompatible: <code>` before any provider request. If a call ID in
history or a queued Prompt falls outside the destination's pattern, the agent
rewrites both the call and result in the provider request and records
`call_id_rewritten`. It reserves IDs from queued Prompts when assigning
replacements. Tools and the environment still answer outstanding calls with
their original IDs.

An Anthropic model switch keeps eligible thinking blocks, including during a
tool loop. On Chat Completions, a model receives its own raw reasoning fields.
Neutral conversion omits reasoning text and opaque reasoning and records the
count as `reasoning_dropped`. DeepSeek in thinking mode with tools expects
`reasoning_content` for earlier turns and may refuse a model or API switch
in the middle of a tool loop.

### Continue an exported Anthropic run with another key or account

Supply the replacement key through the receiving run's mediated credential
configuration. With a key for the same account, eligible thinking can
continue with the exported history. Thinking from Haiku 5.5, Sonnet 5.5 and
5.6, Opus 5.6, Fable 5.2 and Mythos 5.2 is usable only in the account that
produced it or an account Anthropic considers linked. In another account,
the API drops those blocks without an error, and the model continues without
that reasoning. [Anthropic preserved thinking and accounts](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking#accounts-and-cloud-platforms)

## Network needs and presets

Select one optional need on the instance with `network_bindings` and grant its
route key in `network`. For example, an OpenAI instance uses
`"network": ["api.openai.com"]` and
`"network_bindings": {"provider": "api.openai.com"}`. The agent reads the host
from the binding.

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

The [presets](presets/) contain fragments for OpenAI, OpenRouter, Anthropic,
Gemini, DeepSeek, vLLM and Ollama. Merge each preset's `route` map into
`network.routes`, use the preset's `need` as the binding name, replace
`<model>`, and add `max_context_tokens`. See the [preset test status](presets/README.md#test-status).
The Anthropic preset lists both credential headers for the `provider_key`
and `provider` binding options.
The presets allow 600 seconds per request. Use streaming for long replies.
Size `limits.requests` for the whole run, including attached-tool rounds and
retries. AWERE denies later requests mid-run once this cap is reached.
[Request-limit formula and worked example](presets/README.md)

The mediator forwards the listed application headers. Routes should list
`content-type`, the chosen credential header if applicable, and any additional
application headers. Keep `content-type` and `retry-after` in the response
allowlist. The SDK and mediator manage transport headers.

## Anthropic Messages coverage

- Leading system and developer messages become top-level text blocks. With
  `anthropic_system_messages: "inline"`, later instructions go after the
  Prompt's last user message or tool result, in their original order, as
  one `system` turn. The turn ends the request or precedes an assistant
  turn. Evidence records `system_moved` when positions change and
  `developer_as_system` when the agent maps a developer message. A Prompt
  with later instructions needs a user message or tool result in the same
  Prompt. With `"refuse"`, later instructions fail with `system_position`.
  A derive to `"refuse"` with retained inline instructions fails at restore
  with `history_incompatible: system_position`.
  Use this mode for models outside Anthropic's availability list. In
  `"inline"` mode an unsupported model can return a 400, which ends attempts.
  [Inline system message availability](https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages#availability)
- Adjacent turns of the same role merge. Evidence records
  `empty_assistant_omitted` when an empty assistant entry is left off the wire.
  If a user turn would follow inline instructions or the assistant boundary
  disappears, the agent folds the instructions into the preceding user turn
  as `[system] …` text blocks. This includes instructions left by a removed
  paused reply. The fold persists in history and raises the thinking floor
  with reason `system_folded`. A Prompt ending with an assistant message or
  leaving a request assistant-last fails with `assistant_last`. Internal
  pause continuations can end with an assistant message.
- The default API version is `2026-10-21`. From that date onward, config
  validation rejects `temperature`, `top_p` and `extra_body.top_k` with
  `unsupported_for_version`. With an earlier version such as `2023-06-01`,
  those settings are sent when supplied. [Anthropic API versions](https://platform.claude.com/docs/en/api/versioning)
- Messages-compatible servers such as OpenRouter and vLLM leave their accepted
  `anthropic-version` values undocumented. The agent applies the `2026-10-21`
  rules locally and omits `temperature`, `top_p` and `top_k` at that version.
  Pin `anthropic_version` to `"2023-06-01"` when the server or the sampling
  settings require it. [OpenRouter Messages support](https://openrouter.ai/docs/cookbook/coding-agents/claude-code-integration) [vLLM Messages support](https://docs.vllm.ai/en/stable/serving/online_serving/)
- From `2026-10-21` onward, the agent checks the assembled request before
  sending it. A top-level document in an assistant turn fails with
  `document_in_assistant`. Non-empty citations on user text fail with
  `citations_in_user`, including text inside a user search result.
  Assistant text can still replay citations. [Anthropic version migration](https://platform.claude.com/docs/en/api/migration-2026-10-21)
- Binary images and PDFs use base64 sources. UTF-8 text files use document
  text sources. HTTPS links are opt-in. Tool results carry their content and
  error flag in user messages. Unsupported file media types and assistant
  media fail with `unsupported_part` during Prompt validation.
- Streaming assembles text, citations, tool inputs and thinking signatures.
  When input fragments are missing or blank, the agent keeps the opening
  block's input, defaulting to `{}`. An input delta on a text or thinking block
  without an input field makes the reply unusable. A citations delta starts a
  list when the opening value is null.
  Same-format history preserves redacted thinking. A `pause_turn` reply can
  continue within the tool-round and token limits. If a limit interrupts it,
  including when a derive lowers the budget before the next request, the
  Completion keeps the latest pause's content. The agent removes the
  unfinished pause entries from history and records
  `paused_assistant_removed` in the evidence.
- A required or named tool choice with manual extended thinking
  (`reasoning.budget_tokens`) fails with `tool_choice_with_thinking`.
  The agent sends the choice with adaptive thinking, including when
  `reasoning.effort` is set. Fable 5.1 and 5.2, Mythos 5.1 and 5.2, Opus
  5.5 and 5.6, and Sonnet 5.5 and 5.6 return HTTP 400 for forced choices
  under any thinking setting. The agent ends attempts on that response.
  Use `auto` and set `strict: true` on tool definitions to constrain the
  arguments of any calls the model makes.
  A Prompt output cap at or below the thinking budget gives
  `invalid_reasoning_budget`. The effective settings are checked before
  each request, including after a derive. [Anthropic tool choice](https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools#forcing-tool-use)
- Tool definitions carry `strict` when supplied on either API. [Anthropic strict tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/strict-tool-use)
- Usage includes cache reads and writes in the input total and sums all
  provider iterations when supplied as a list. A null iterations value uses
  the top-level counts. Tool definition names use 1–128 ASCII letters,
  digits, underscores and hyphens. The agent replays names received in tool
  calls as received. Tool-use IDs use the definition-name character set and
  must contain at least one character.

## Chat Completions coverage

- System, developer, user, assistant and tool roles. Instructions can appear
  in the middle of the conversation. Tool message names are omitted and
  recorded as a loss.
- Text, image data URLs, HTTPS image links, WAV and MP3 audio, and inline files
  with filename. User messages carry media and image links. Tool result
  images use the configured follow-up behavior. Unsupported media and file
  links are refused with `unsupported_part`.
- Assistant text, refusal and function calls. Function definitions carry
  name, description, parameters and strictness. Tool choice supports automatic,
  none, required and named functions, with optional parallel calls. Required
  and named choices apply to the first request of a Prompt, with `auto` on
  subsequent attached-tool rounds. Environment calls always use
  `finish: "tool_calls"`, including when attached calls reach a limit.
- Text and JSON parts are joined with newlines in one string. User messages
  with media use content arrays. Tool result text and multiple refusals are
  joined with newlines for their string fields.
- Tool result text, JSON fallback for structured content without text, and a
  leading `[error]` line for tool errors. The evidence records conversion losses.
- JSON response formats, both output token field names, temperature, top-p,
  seed, stop and reasoning effort.
- Finish reason, input and output usage, cache reads and writes, and reasoning tokens.
  Same-API, same-model history preserves the provider's raw assistant message, including
  fields such as DeepSeek's `reasoning_content` and OpenRouter's `reasoning_details`.
  Replay converts assistant content arrays containing only text and refusal
  parts to string fields and sends other arrays verbatim. It fills in
  `"type": "function"` for calls with a missing or null type in the request copy.
- Streaming text, refusal, reasoning, indexed function-call deltas, and the
  OpenAI, DeepSeek and OpenRouter terminal usage shapes. AWERE delivers one
  buffered response per exchange. The agent emits one assembled Completion.
  OpenRouter reasoning text and summary fragments with matching index, type
  and format are joined in arrival order before storage and replay. Consistent
  IDs and text signatures are carried into the assembled detail. Encrypted
  entries, unindexed details and groups with ambiguous metadata keep their
  original entries. Replies received without streaming keep their original
  `reasoning_details`.

Both APIs fill missing, empty and repeated tool-call IDs in complete and
streamed replies with `awere_<n>`. The counter survives snapshots and resets.
Use the normalized ID from the Completion or attached-tool call when you reply.
Each fill records `call_id_filled` in the evidence. Request replay uses the
normalized ID for the call and result. Stored raw replies retain the original IDs.
Generated IDs avoid all IDs used during the run. A Prompt's new call IDs must be
unique within that Prompt and the history it retains after applying `reset`.
A collision gives `call_id_reused` before a provider request.

Both APIs send tool input schemas with `"type": "object"` when the type is
absent. For both attached and environment tools, Chat Completions preserves
type lists containing `"object"`, such as `["object", "null"]`. Anthropic
Messages narrows those lists to `"type": "object"` and records
`tool_schema_narrowed` in the provider call's `wire_losses` evidence.
Both APIs accept `"object"` as a type. Other explicit types give `invalid_tool_schema`.

Both APIs deliberately reject user, system or developer Prompt messages with
no parts or only blank text, including on Chat Completions providers that
accept them. A tool message with no parts is also refused. Both checks use
`empty_message`.

The wire format groups text and calls, so it cannot carry their neutral
interleaving. The neutral form also omits logprobs, audio output, free-form tools,
prediction, allowed-tool lists, file IDs, web search options, storage metadata
and service-tier controls. Provider-specific request fields can be passed via
`extra_body` when they do not conflict with agent-owned fields. The agent
requests one choice. Chat Completions tool definitions and caller-supplied
calls use 1–64 ASCII letters, digits, underscores and hyphens. Received calls
can use any name allowed by the neutral `ToolName` schema.

When the input estimate exceeds the target, either API trims whole exchanges
until the estimate is within `trim_to` times the target or only protected
history remains. The original leading instructions, current Prompt and tool
call/result pairs stay together. A Prompt's `max_output_tokens` overrides the
configured reserve and must leave at least 1024 input tokens. A smaller
remainder gives `context_too_small`.

When a request would carry more than `max_images_resent` images, the agent
keeps the newest `ceil(max_images_resent / 2)` images and every image that
still needs its first send. At `0`, only images awaiting their first send
go out. This includes images in the current Prompt and in tool results from
the latest round. Older images that have already been sent become permanent
notes in history.
Recorded request bodies are subject to AWERE's 64 MiB ceiling.

For Anthropic, trimming, replacing images, changing tools, folding inline
instructions, rewriting a tool result or ID, switching APIs and deriving
any change to `extra_body` establish a thinking floor. A derived
`config.system` takes effect with a fresh history at the next reset.
Requests omit the leading run of
thinking and redacted thinking below that floor, keeping text and tool
calls. This also covers edits during a tool loop. Evidence gives the count
and reason in `thinking_omitted`. Appending inline system instructions or
changing only the Anthropic model leaves the floor in place. If
`anthropic_drop_mismatched_thinking` is enabled and the agent sends thinking,
it adds the `thinking-binding-controls-2026-08-01` beta and asks the provider
to drop mismatched blocks. When present, the response's
`input_transformations` array appears in provider-call evidence. The local
floor applies in either mode. [Anthropic prefix checks](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks)

With links enabled, the provider fetches the linked content. The recording
contains the URL and provider reply. A new live exchange may retrieve changed
content at the same URL.

Retries reuse an identical request body. A delta-seconds `Retry-After`
replaces the scheduled wait for that retry and is clamped between one second
and `retry_after_cap`. A cap below one second is treated as one second.
HTTP-date headers are treated as absent because resolving them requires a
clock. The worst-case total wait, given by summing the larger of each
scheduled wait and the cap, may be at most 1800 seconds. Fit the full exchange
and retry time within `watchdog.advance` (3600 s by default).

```text
route timeout × (1 + len(waits)) + Σ max(waits[i], retry_after_cap)
5 × 600 + 480 = 3480 seconds with the preset timeout and default waits
```

HTTP 408, 429 and 5xx, an error envelope in a 200, and stream error events
remain retryable. Chat Completions also retries a choice-level error or
`finish_reason: "error"` and discards any partial reply from that attempt.
[OpenRouter errors](https://openrouter.ai/docs/api-reference/errors-and-debugging)

All other HTTP 4xx replies end attempts immediately,
including the 400 for thinking bound to another conversation. Both APIs
use replies with an unknown finish string and record it as `unknown_finish`
in evidence and `meta.provider_finish` in the Completion. The finish is
`tool_calls` when the reply contains calls and `stop` otherwise. Malformed
replies remain retryable. Mediator errors follow the recorded outcome. `failed` is
retryable, `denied` ends attempts, and `uncertain` requires `retry.uncertain`
to retry. This applies to cut streams reported as uncertain by the mediator.
When an error ends attempts, `on_failure` applies.
Anthropic's `schema_enforcement_failed` completes with `invalid_output` and
keeps the reply's non-tool parts. The agent discards tool calls before
dispatch or delivery to the caller and removes their blocks from both forms
of stored history. Evidence records `tool_calls_discarded` when this occurs.

AWERE 0.9 replays wait again. Skip mode emits `finish: "failed"` with exactly
`{"error":"provider_unavailable"}` as `meta`. It rolls back the failed Prompt's
history additions and tool definitions. Results that answer earlier environment
calls stay paired with the calls, with content replaced by an omission note and
structured data cleared. Completed attached-tool steps still appear in the
failed Completion. Any trimming and the Prompt's explicit reset stay in effect.
If rollback creates a leading assistant or tool message after the leading
instructions, history resumes at the next user message.
A Prompt refused before its first request because the budget is exhausted
skips trimming and uses `[omitted: token budget used up]` for retained results.
If you retry a rolled-back Prompt, omit any environment results it already
supplied. Their calls have been answered. A complete few-shot exchange removed
by the rollback can use the same call IDs on retry.

## Testing a component that talks to the agent

`awere_ai_llm_agent.testing.PromptChecker` is a stable interface of this
package. Use one checker per conversation. `PromptChecker()` defaults to an
offline Chat Completions config. Use `PromptChecker.anthropic_thinking()` for
offline Anthropic Messages with manual thinking, or pass your own agent
`Config` to `PromptChecker(config)`.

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

```sh
(cd ../messages && awere-sdk pack)
mkdir -p ../build/schema-cache
cache="$(cd ../build/schema-cache && pwd)"
for schema in message prompt completion tool tool-call tool-result envelope; do
  awere-sdk schema sync "awere-ai.messages.$schema@1.0" --from ../messages/build --cache "$cache"
done
awere-sdk pack --cache "$cache"
awere-sdk check awere_ai_llm_agent.agent:Agent --cache "$cache"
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
