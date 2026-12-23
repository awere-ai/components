# LLM messages, an LLM agent, and a chat room for AWERE 0.9.1

This document specifies the behaviour of the three packages. The code follows it.

## 0. Overview

The AWERE mediator is the service that makes network requests for components. It supplies credentials and records requests and replies for replay.

| Release | Kind | Purpose |
|---|---|---|
| `awere-ai.messages` | schemas only | Shared, provider-neutral types for messages, Prompts, Completions, tools, and addressed `Envelope` values |
| `awere-ai.llm-agent` | component `awere-ai.llm-agent.agent` | Accepts a Prompt, calls a model through the mediator, and returns a Completion. Supports Chat Completions and Anthropic Messages |
| `awere-ai.chat-room` | components `awere-ai.chat-room.room` and `awere-ai.chat-room.echo` | Routes posts through channels and direct messages according to visibility rules. Echo is a deterministic participant that runs without a model |

A game, tool environment, pipeline, or room can drive the agent by sending Prompts and receiving Completions. The room uses the same interface with each member, whether it is an agent, a script, or a component that relays messages from a person.

All three target AWERE 0.9.1 using `awere`, `awere-sdk`, and `awere-verify` from PyPI. Use Python 3.12.3 or later. Apart from the AWERE SDK, the components use the Python standard library. The runtime image needs `/bin/sh` and Python.

## 1. Schemas in `awere-ai.messages` 1.0

Each root schema has its own version.

- `awere-ai.messages.message` (Message)
- `awere-ai.messages.prompt` (Prompt)
- `awere-ai.messages.completion` (Completion)
- `awere-ai.messages.tool` (ToolDefinition)
- `awere-ai.messages.tool-call` (ToolCall)
- `awere-ai.messages.tool-result` (ToolResult)
- `awere-ai.messages.envelope` (Envelope)

**Embedded copies move together.** Each schema embeds the types it uses. A new minor version of `Part` requires new minor versions of `Message`, `Prompt`, `Completion`, `ToolResult`, and `Envelope`. AWERE 0.9.1 refuses unknown fields. For the same schema ID and major version, upgrade receivers to the sender's minor version or newer before upgrading senders.

```python
Name     = Annotated[str, Pattern(r"[A-Za-z0-9][A-Za-z0-9._-]*")]     # covers every AWERE instance name
ToolName = Annotated[str, Pattern(r"[A-Za-z0-9_.-]{1,128}")]           # the MCP rule, the widest documented
Id       = Annotated[str, MinLength(1)]
Time     = Annotated[str, Pattern(r"(0|[1-9][0-9]*)(/[1-9][0-9]*)?")]  # logical seconds, n or n/d
Image = Annotated[Object, MediaTypes(avif, bmp, gif, heic, heif, jpeg, png, svg+xml, tiff, webp)]
Audio = Annotated[Object, MediaTypes(aac, aiff, flac, mp3, mp4, mpeg, ogg, wav, wave, webm, x-aiff, x-wav)]
File  = Annotated[Object, MediaTypes("application/json", "application/octet-stream", "application/pdf",
                                     "text/csv", "text/html", "text/markdown", "text/plain")]
# AWERE 0.9.1 matches media types exactly. Other files travel as octet-stream with `media_type` set.

class Part(Union, by="type"):
    text        {text: str}
    image       {data: Image, detail: Literal["auto", "low", "high"] | None}
    audio       {data: Audio}
    file        {data: File, filename: str ≥ 1, media_type: str | None}
    json        {value: JsonValue}
    link        {url: absolute URI (any scheme; consumers restrict), kind: Literal["image", "file"], media_type: str | None}
    reasoning   {text: str | None, opaque: JsonValue | None, origin: str | None}         # assistant only
    refusal     {text: str}                                                              # assistant only
    tool_call   {id: Id, name: ToolName, arguments: dict[str, JsonValue] | None,
                 invalid_arguments: str | None}                                          # assistant only
    tool_result {call_id: Id, content: list[Part], structured: JsonValue | None,
                 is_error: bool = False}                                                 # role tool only

class Message:
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: list[Part]
    name: Name | None
```

The agent checks role and content rules.

- `reasoning`, `refusal` and `tool_call` appear only in assistant messages.
- `tool_result` appears only in tool messages.
- A `tool_result`'s content holds no `tool_call`, `tool_result` or `reasoning`.
- A `tool_call` part must supply exactly one of `arguments` and `invalid_arguments`.

The neutral format keeps part order, including text interleaved with tool calls and thinking. Two roles mark instructions.

- **`system`** may appear anywhere in the conversation.
- **`developer`** keeps its role in Chat Completions. Anthropic Messages treats it as [`system`](#anthropic-wire-conversion).

The caller supplies and answers environment tools. The agent dispatches attached tools to AWERE components and collects their results ([§3.10](#310-attached-tools)).

```python
class ToolDefinition:                # = MCP Tool
    name: ToolName; title: str | None; description: str | None
    input_schema: dict[str, JsonValue]; output_schema: dict[str, JsonValue] | None
    strict: bool | None; annotations: JsonValue | None

class ToolChoice(Union, by="mode"): auto {}, none {}, required {}, tool {name: ToolName}
class ResponseFormat:
    kind: Literal["json_schema", "json_object"]; name: ToolName | None
    schema: dict[str, JsonValue] | None; strict: bool = True

class Prompt:
    id: Id | None                        # echoed in the Completion
    reset: bool = False                  # drop the conversation and start a new one
    messages: list[Message] = []         # appended in order
    tools: list[ToolDefinition] | None   # environment tools; None keeps the previous set, [] clears it
    tool_choice: ToolChoice | None
    parallel_tool_calls: bool | None
    response_format: ResponseFormat | None
    max_output_tokens: int ≥ 1 | None
    state: JsonValue | None              # for programmatic participants; never sent to a model

class Usage:
    input_tokens: int ≥ 0; output_tokens: int ≥ 0          # input includes cached and cache-written tokens
    cached_input_tokens: int ≥ 0 | None; cache_write_tokens: int ≥ 0 | None
    reasoning_tokens: int ≥ 0 | None                           # included in output_tokens

class Completion:
    prompt_id: Id | None                 # the Prompt answered; absent = unprompted
    message: Message                     # role assistant; its tool_call parts are the environment's calls
    steps: list[Message] = []            # rounds with attached tools, in order (assistant calls, tool results)
    finish: Literal["stop", "length", "tool_calls", "content_filter", "refusal", "tool_rounds",
                    "budget", "invalid_output", "failed"]
    parsed: JsonValue | None             # structured output, present when it validated
    usage: Usage | None; model: str | None
    meta: JsonValue | None               # derived from the replies and the state only

class ToolCall:   call_id: Id; name: ToolName; arguments: dict[str, JsonValue]
class ToolResult: call_id: Id; content: list[Part]; structured: JsonValue | None
                  is_error: bool = False                   # = MCP CallToolResult

class Address(Union, by="kind"): direct {members: list[Name] ≥ 1}, channel {channel: Name}
class Envelope:
    id: Id; sender: Name; to: Address; time: Time; content: list[Part]; reply_to: Id | None
```
**Final constraints.** In AWERE 0.9.1 every constraint of a 1.0 schema is final. The schemas therefore accept what any provider or tool may use, and each consumer refuses what it can't carry. The schemas set no upper limits on counts or text lengths.

**Size.** A value and its object references must fit AWERE's 16 MiB frame. Image, audio, and file bytes travel outside the frame. AWERE stores those bytes once per digest per run.

**Model Context Protocol (MCP).**

- `ToolDefinition` maps to MCP's `Tool`. The fields `inputSchema`, `outputSchema`, `title`, and `annotations` map one to one.
- `ToolResult` maps to MCP's `CallToolResult`.
  - `content` text, image and audio map to the parts of those kinds.
  - `resource_link` maps to `link`, and an embedded resource to `file`.
  - `structuredContent` maps to `structured`, and `isError` to `is_error`.

## 2. Worked examples

The recorded JSON shows the Prompt, the Completion with the tool call, and the next Prompt with the tool result.

```json
{"id":"p1","messages":[{"role":"user","content":[{"type":"text","text":"Weather in Paris?"}]}],
 "tools":[{"name":"get_weather","description":"Current weather","input_schema":{"type":"object",
   "properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}}],
 "tool_choice":{"mode":"auto"}}
{"prompt_id":"p1","finish":"tool_calls","model":"example-model","usage":{"input_tokens":81,"output_tokens":17},
 "message":{"role":"assistant","content":[{"type":"tool_call","id":"call_1","name":"get_weather",
   "arguments":{"city":"Paris"}}]}}
{"id":"p2","messages":[{"role":"tool","content":[{"type":"tool_result","call_id":"call_1",
   "content":[{"type":"text","text":"14 °C, light rain"}],"structured":{"temp_c":14,"sky":"rain"}}]}]}
```

A recorded image part holds an object reference.

```json
{"id":"p3","messages":[{"role":"user","content":[{"type":"text","text":"What is in this chart?"},
   {"type":"image","detail":"auto","data":{"digest":"sha256:9f2c…","size":48211,"media_type":"image/png"}}]}]}
```
The agent sends an inline image in the provider's wire format.

- Chat Completions uses `{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBOR…","detail":"auto"}}`.
- Anthropic Messages uses `{"type":"image","source":{"type":"base64","media_type":"image/png","data":"iVBOR…"}}`.

## 3. The LLM agent: `awere-ai.llm-agent.agent`

### 3.1 Ports and claims

See the [port and schema table](../llm-agent/README.md#ports). The agent declares `deterministic = True`. Mediator replies are recorded inputs. Completions and state contain no wall-clock values, including retry wait times.

### 3.2 Network and credentials

A network need names the binding the agent uses to reach a provider. Before making a provider request, the agent checks that the run spec binds exactly one of its three [optional needs](../llm-agent/README.md#network-needs-and-presets).

- The wire format (`api`) and credential placement are chosen independently.
- AWERE 0.9.1 allows one credential placement per need. The agent provides a separate need for each placement and one for keyless access.
- The mediator forwards only application headers listed in the route's `request_headers`. It drops others without an error. Every preset therefore lists every header the agent sends for its wire format and credential placement, and the tests check that.

### 3.3 Config (`awere-ai.llm-agent.config` 1.0)

The common config fields are listed below. See the [agent README for their defaults and dialect settings](../llm-agent/README.md#configuration).

| Common field | Used for |
|---|---|
| `api` | Selecting the dialect below |
| `model` | The request's model and the identity recorded with [raw history](#36-verbatim-history) |
| `max_context_tokens` | [Input target](#34-one-prompt) |
| `path` | Path on the [bound route](#32-network-and-credentials) |
| `scheme` | Scheme on the bound route |
| `port` | Port on the bound route |
| `expect_model` | The model check recorded in [provider-call evidence](#34-one-prompt) |
| `system` | The opening instruction prefix |
| `max_output_tokens` | Output cap in the request and [input target](#34-one-prompt) |
| `output_reserve` | Fallback for the [input target](#34-one-prompt) |
| `trim_to` | [History trimming](#34-one-prompt) |
| `temperature` | Sampling, subject to the selected dialect's rules |
| `top_p` | Sampling, subject to the selected dialect's rules |
| `stop` | Stop sequences |
| `reasoning` | Effort or budget, subject to the selected dialect's rules |
| `response_format` | [Structured reply validation](#34-one-prompt) |
| `stream` | [Streaming](#311-streaming) |
| `extra_body` | Additional wire fields, subject to the selected dialect's rules |
| `max_images_resent` | [Image replacement](#37-images-in-the-history) |
| `image_token_estimate` | [Input and missing-usage estimates](#34-one-prompt) |
| `tools` | [Attached-tool dispatch](#310-attached-tools) |
| `max_tool_rounds` | [Round limit](#310-attached-tools) |
| `tool_timeout` | [Attached-call deadline](#310-attached-tools) |
| `allow_links` | [Link validation](#38-links) |
| `retry` | [Retry schedule and eligibility](#39-faults-and-retries) |
| `token_budget` | [Run-wide budget](#34-one-prompt) |
| `on_failure` | [Behaviour after failed attempts](#39-faults-and-retries) |

See [Anthropic Messages](#312-anthropic-messages) or [Chat Completions](#313-chat-completions) for its object and wire rules. See the [checkpoint guide](../llm-agent/README.md#continue-from-a-checkpoint-with-another-model) for config changes at restore.

### 3.4 One Prompt

1. Apply any conversation reset and update the environment tools as described in the [tool loop](../llm-agent/README.md#behaviour).
2. Check the role rules and pair tool calls with results before appending `messages` or requesting a provider reply. Results for pending environment calls from the previous Completion must precede all other messages (`tool_results_first`). A Prompt can also include complete exchanges, such as few-shot examples, by including each assistant tool call before its result in the same Prompt. Its call IDs must be unique within the Prompt and the current history after applying `reset` (`call_id_reused`). Generated IDs avoid all IDs used during the run. Only tool messages may intervene between that assistant message and the result (`tool_result_order`). Each call must receive exactly one result (`missing_tool_result` for missing or duplicate results). A result that matches neither source is refused with `tool_result_not_pending`.
3. If the budget allows a request, estimate the input against `max_context_tokens` minus the Prompt's output limit, the configured output limit, or `output_reserve`, in that order. Both config validation and Prompt processing require an input target of at least 1024 tokens. A smaller target gives `context_too_small` before any provider reply is requested. Once the estimate exceeds the target, trim to at most `trim_to` times the target, or until no eligible exchange remains.
   - Drop the oldest whole exchanges first and keep the count of contiguous system and developer messages at the start of the conversation, including after a reset. See the [protected history](../llm-agent/README.md#behaviour) and the wire rules for instruction placement.
   - Use the last reported input tokens as a baseline when available. Adjust for removed history and estimate new content. Estimate text, serialized JSON, and tool arguments at four characters per token. Estimate files and audio at four base64 characters per token and inline or linked images at `image_token_estimate` each. Count structured tool results sent as fallback text.
4. Apply the [image limit](#37-images-in-the-history).
5. Build and send the request, applying the [fault policy](#39-faults-and-retries).
6. Parse the reply into a neutral assistant Message and save the [raw reply](#36-verbatim-history).
7. Run the [attached calls](#310-attached-tools), if any, and repeat from step 5 for the next round.
8. Emit the Completion and record the provider calls.
   - reported `usage` is summed over all rounds. For the run budget, a reply without usage counts the estimated request input plus estimated reply parts, with `usage_estimated` in the evidence. Malformed usage is treated as missing and also records `invalid_usage`.
   - `meta` includes `trimmed_turns`, `trimmed_images` and the last unknown `provider_finish`, when present.
   - one evidence record per provider call holds the attempts, faults, statuses and expect-model result.

**Finish when environment calls are present.** If `message` holds environment `tool_call` parts, `finish` is `tool_calls`, whatever the provider said. `budget` and `tool_rounds` then apply only to the attached calls, as recorded in `steps`.

**Unusable model output.** The agent treats the following as transient faults. It retries the request and applies `on_failure` when the retries run out.

- a tool name outside the schema's `ToolName`.
- a missing or non-string finish reason.
- malformed tool-call structure.

The agent accepts any received name allowed by `ToolName`. It passes on names such as `functions.lookup` like any other call, even when the wire format would refuse the name in a tool definition.

**Forced tool choice.** A `required` or named `tool_choice` applies to the first request of a Prompt. Later attached-tool rounds use `auto`.

With an effective `response_format`, a reply with finish `stop` gets `parsed` if its JSON parses and validates against the requested format. Validation uses a small checker that supports `type`, `properties`, `required`, `additionalProperties`, `items`, `enum`, `const`, `minimum`, `maximum`, `minLength`, `maxLength`, `minItems` and `maxItems`. A schema with other keywords is refused. A `stop` reply that fails parsing or validation gives `finish = invalid_output`, with the text kept and no `parsed`. A `length` finish stays `length`, with no `parsed`.

**Run-wide budget.** Raising `token_budget` in a derive raises the limit on the carried count. A reply that reaches the limit keeps its finish and any `parsed` output when it needs neither an attached round nor a dialect continuation ([Anthropic](#anthropic-streaming-and-finishes)). Pending attached calls get budget errors. Subsequent Prompts complete with `finish: "budget"` before trimming or making a request and use the [budget rollback](#39-faults-and-retries).

### 3.5 Wire formats

Each wire module provides the same interface.

- `request(history, prompt, config) → body`.
- `parse(body) → (Message, finish, usage, model, raw)`.
- `parse_stream(bytes) → the same`.

The agent's logic uses neutral types. See the [Messages conversion](#anthropic-wire-conversion) and [Chat Completions conversion](#chat-completions-wire-conversion).

A Prompt rejects user, system or developer messages with no parts or only blank text, and tool messages with no parts. These checks report `empty_message`, including on Chat Completions providers that accept them.

Attached and environment tool definitions with no `input_schema.type` get `"type": "object"` on the wire. The agent also accepts an explicit `"object"` or a list containing it. Any other explicit type gives `invalid_tool_schema` when checking attached tools in the config or environment tools in a Prompt. Tool definitions carry `strict` when supplied, including `false`.

A structurally valid reply with an unrecognized finish string maps to `tool_calls` when it contains calls and to `stop` otherwise. Evidence records the raw value as `unknown_finish`. The Completion carries the last such value from the Prompt as `meta.provider_finish`.

### 3.6 Verbatim history

An assistant entry stores its neutral Message, the request's `api` and configured `model`, and the reply's `raw` content. See the [checkpoint guide](../llm-agent/README.md#continue-from-a-checkpoint-with-another-model) for restore checks and history across a model change or API switch.

### 3.7 Images in the history
Every request resends retained history. The mediator records each request body, including base64 image bytes, subject to the [body ceiling](../llm-agent/README.md#behaviour).

When a request would carry more than `max_images_resent` images, the agent keeps the newest `ceil(max_images_resent / 2)` images plus any other images that still need their first send. With a limit of 0, only images awaiting their first send go out, including images in a Prompt and its latest tool round. The agent records their send in history after a usable provider reply. Older inline images become text such as `[image omitted: image/png, 48211 bytes, sha256:9f2c…]`. Linked images become `[image omitted: linked image]`. The notes persist in history across requests and restores. `meta.trimmed_images` counts new replacements across a Prompt's rounds.

### 3.8 Links

- With `allow_links = false`, a Prompt holding a link fails (`link_not_allowed`).
- With `true`, the provider fetches the linked content. The recording covers the URL and provider reply, and each link is noted in the evidence. The linked content stays external.

### 3.9 Faults and retries
**What is retried.** For the faults below, the agent retries with the same request body.

- HTTP 408, 429 and 5xx.
- an error envelope inside HTTP 200.
- an empty or malformed reply, including the [unusable model output cases](#34-one-prompt).
- a stream error.
- a stream body that arrives successfully but lacks its end.

HTTP 4xx replies other than 408 and 429 end attempts immediately. A usable reply with an unknown finish string follows the [finish mapping](#35-wire-formats).

A mediator `sdk.NetworkError` uses its `outcome`. Retry `failed`, decline `denied`, and retry `uncertain` only with `retry.uncertain: true`. This includes cuts reported by the mediator as `upstream_response_truncated`. Each attempt records the outcome. An uncertain error without a retry goes to `on_failure`.

**Waiting.**

- Before retry *i*, wait `retry.waits[i]`. If the failed reply carries `Retry-After` in delta-seconds, wait that instead, at least 1 s and at most `retry_after_cap`. A cap below 1 s is treated as 1 s. The number of retries is always `len(retry.waits)`. An HTTP-date `Retry-After` is ignored, because resolving it needs a clock.
- All waiting happens on the wall clock inside the handler, in one function `wait()`. Logical time does not move.
- In AWERE 0.9.1 a replay waits again.
- Route timeout × (1 + len(`retry.waits`)) + Σ max(`waits[i]`, `retry_after_cap`) must fit within `watchdog.advance` (3600 s by default). The 600 s preset timeout and default waits use 5 × 600 + 480 = 3480 s. `check_config` caps Σ max(`waits[i]`, `retry_after_cap`) at 1800 s.

**When retries run out**

- `on_failure = fail` raises `sdk.Fail` (code `provider_unavailable`).
- `skip` emits a Completion with `finish = failed` and exactly `{"error":"provider_unavailable"}` as `meta`. It rolls back the failed Prompt using these rules.
  - everything it added to the history is removed, including its attached-tool rounds, except its results for the previous Completion's environment calls.
  - those results stay paired with their calls, but their content becomes `[omitted after a provider failure]` and their structured data is cleared.
  - the environment tool list returns to what it was before the Prompt.
  - any trimming done for the failed request and the Prompt's explicit `reset` stay in effect.
  - if rollback leaves an assistant or tool message at the start of the history after the leading instructions, drop messages up to the next user message only if that history did not already start with an assistant or tool message before the Prompt.

  The failed Completion still reports its completed attached-tool steps.

A Prompt refused before its first request because the budget is exhausted uses the same rollback. Its retained results use `[omitted: token budget used up]`. To retry after either rollback, omit environment results that the refused Prompt supplied. Their calls are already answered in history. Complete exchanges removed by rollback can be retried with their original call IDs.

### 3.10 Attached tools

- **Call IDs.** The agent fills missing, empty, and repeated IDs in complete and streamed replies with `awere_<n>`. The counter survives resets and snapshots. Each fill emits `call_id_filled`. The neutral call, dispatch, and replay use the same normalized ID, including across replies. Use the normalized ID from the Completion or attached-tool call when replying. Stored raw replies keep the provider's original IDs.
- **Sending.** The agent sends all attached calls from one reply at once to their instances.
  - A **tool component** is any component with In `call: ToolCall` and Out `result: ToolResult`. It answers `to=input.sender` with `after=` its duration.
- **Collecting.** The agent collects results in call order.
  - A missing result after `tool_timeout` becomes an `is_error` result.
  - A result that arrives late, or for an unknown call, goes to the evidence and is otherwise ignored.
- **Environment calls.** If the reply also holds environment calls, the agent emits their [Completion](#34-one-prompt) after collecting the attached results.
- **Round limit.** At `max_tool_rounds`, outstanding attached calls get `is_error` results ("round limit"). The finish is `tool_rounds` unless the reply also holds [environment calls](#34-one-prompt).
- **Terminal attached round.** When a reply ends the Prompt, the Completion message holds its text, refusal, and reasoning. The matching assistant step holds only its attached calls.
- **Queueing.** The agent queues Prompts that arrive while tools are running and processes them in arrival order.
- **Names.** Attached tools and a Prompt's tools must have distinct names.

### 3.11 Streaming

With SSE the mediator records the full stream as one body. The agent receives the body from `ctx.fetch` after the exchange and rebuilds `raw` from the stream. The exchange has one logical duration.

### 3.12 Anthropic Messages

| Member of `anthropic_messages` | Wire behaviour |
|---|---|
| `version` | Selects the [version rules](#anthropic-common-setting-rules). |
| `beta` | Supplies optional beta features. |
| `system_messages` | Applies the [instruction placement policy](#anthropic-wire-conversion). |
| `drop_mismatched_thinking` | Requests [provider-side mismatch handling](#anthropic-thinking-floor). |
| `cache` | `system` or `tools` adds a cache breakpoint on the last block or definition. `auto` adds top-level `cache_control`. The breakpoint uses the configured `ttl`. |

See the [object defaults](../llm-agent/README.md#anthropic-messages), the [network bindings for Messages](../llm-agent/README.md#anthropic-request-and-coverage) and [Tested against live services](#tested-against-live-services).

#### Anthropic common setting rules

- The default `path` is `/v1/messages`. Config requires `max_output_tokens`, which is sent as `max_tokens`. The agent sends `stop` as `stop_sequences`.
- `temperature`, `top_p` and `extra_body.top_k` give `unsupported_for_version` from version `2026-10-21` onward. The agent compares calendar dates and applies the configured version's rules locally. Earlier versions send those sampling settings when supplied. OpenRouter and vLLM offer Messages-compatible endpoints with undocumented accepted `anthropic-version` values. Check the server you bind and pin `anthropic_messages.version` to `"2023-06-01"` when the server or sampling settings require it. [Anthropic API versions](https://platform.claude.com/docs/en/api/versioning) · [OpenRouter Messages support](https://openrouter.ai/docs/cookbook/coding-agents/claude-code-integration) · [vLLM Messages support](https://docs.vllm.ai/en/stable/serving/online_serving/)
- `response_format` sends `json_schema` as `output_config.format`. Config and Prompt both refuse `json_object`. The Prompt refusal uses `invalid_response_format`.
- Choose either `reasoning.effort` for adaptive thinking or `reasoning.budget_tokens` for manual extended thinking. Efforts include `low`, `medium`, `high`, `xhigh` and `max`. A budget must be at least 1024 and strictly below both the configured and effective Prompt output caps. An invalid effective budget gives `invalid_reasoning_budget`. The agent checks effective settings when enqueueing a Prompt and before each request, including after a derive.
- Reserved `extra_body` keys are `model`, `messages`, `system`, `max_tokens`, `stream`, `tools`, `tool_choice`, `thinking`, `output_config`, `cache_control`, `temperature`, `top_p` and `stop_sequences`.

#### Anthropic wire conversion

- Leading system and developer messages become top-level `system` text blocks. With `system_messages: "inline"`, later instructions from a Prompt go together in their original order, after the Prompt's last user message or tool result. They form one `system` turn outside the tool-use/result pair, directly before an assistant turn or at the end of `messages`. Evidence counts repositioned messages as `system_moved` and records developer conversions as `developer_as_system`. A Prompt with later instructions needs a user message or tool result in the same Prompt. Without one, or with any later instructions in `"refuse"` mode, the agent raises `system_position`. Use `"refuse"` for models outside the availability list. An HTTP 400 for an unsupported inline system message ends attempts under the [common retry rule](#39-faults-and-retries). [Inline system message availability](https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages#availability)
- The agent merges adjacent turns of the same role and records `empty_assistant_omitted` for empty assistant entries it leaves off the wire. If a user turn would follow inline instructions or the assistant boundary disappears, the agent folds the instructions into the preceding user turn as `[system] …` text blocks. A lost boundary at the tail folds when the Prompt completes, including when a paused assistant is removed. The fold persists in history, and later replay records `inline_instructions_as_user_text`. Trimming keeps inline and folded instructions with their preceding user turn. A Prompt ending with an assistant message or leaving a request assistant-last gives `assistant_last`. Internal pause continuations can end with an assistant turn.
- Images and PDFs use base64 sources. UTF-8 plain text files use document text sources. Allowed HTTPS image and PDF links use `url` sources. Unsupported files fail with `unsupported_part` before trimming. Audio also gives `unsupported_part`, as do images, files or media links in a Prompt's assistant messages.
- After replay and role merges, versions dated `2026-10-21` or later check the full request before sending. A top-level document in an assistant turn gives `document_in_assistant`. A document can appear inside an assistant tool result. User text with nonempty citations gives `citations_in_user`, including text inside a user search result. Assistant text can carry replayed citations. [Anthropic version migration](https://platform.claude.com/docs/en/api/migration-2026-10-21)
- Calls and results use `tool_use` and `tool_result` blocks. Results are carried in user messages with their content, including images, and `is_error`. Declared tool names and named choices use 1–128 ASCII letters, digits, underscores and hyphens. Tool-use IDs use the same character set and have at least one character. Replayed calls keep their received names. Tool input type lists containing `"object"` narrow to `"type": "object"`, recorded as `tool_schema_narrowed` in the provider call's `wire_losses`.
- `ToolChoice.required` maps to `any`, and `parallel_tool_calls: false` maps to `disable_parallel_tool_use`. Required and named choices with a manual thinking budget give `tool_choice_with_thinking`, including an attempted override in `extra_body`. The agent sends a forced Prompt choice with adaptive thinking or with reasoning unset. Fable 5.1 and 5.2, Mythos 5.1 and 5.2, Opus 5.5 and 5.6, and Sonnet 5.5 and 5.6 return HTTP 400 for forced choices under any thinking setting. The agent ends attempts on that response under the [common retry rule](#39-faults-and-retries). Use `auto` and set `strict: true` on tools to constrain the arguments of calls the model makes. [Anthropic tool choice](https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools#forcing-tool-use) · [Strict tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/strict-tool-use)
- The agent drops message `name` and records the omission in evidence. Usage adds cache creation and cache reads to input tokens and takes `output_tokens` for output. When `iterations` is a list, usage sums the rows. A null value uses the top-level counts.

#### Anthropic thinking floor

The agent stores the reply's content blocks in `raw`. Signed `thinking` and `redacted_thinking` can replay from matching raw history. Neutral history has no plain reasoning field on this wire.

Anthropic checks a thinking block against the preceding `system`, `tools`, and message content. The local thinking floor is the number of earlier assistant entries whose thinking blocks the agent omits on replay. The agent advances the floor through the current assistant entries, including an open tool loop, after a trim, image replacement, inline instruction fold, change to environment or attached tools, rewrite of a retained tool result during rollback, API switch, or ID rewrite. It also advances the floor if schema enforcement removes a call before thinking in the same entry or a derive changes `extra_body`. The comparison ignores JSON object key order. Requests omit the thinking and redacted thinking below the floor while keeping text and tool calls. The remaining thinking forms a contiguous run. Provider-call evidence counts omitted blocks as `thinking_omitted` and gives the latest reason (`trim`, `image_note`, `system_folded`, `tools_changed`, `extra_body_changed`, `rollback`, `api_switch`, or `id_rewrite`). A reset clears the floor. [Anthropic prefix checks](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks)

Appending inline instructions or changing only the model preserves thinking above the floor, including in an open tool loop. A change to `system` alone also preserves the floor. See [when the new system instruction takes effect](../llm-agent/README.md#continue-from-a-checkpoint-with-another-model). Anthropic discards blocks the destination model or account cannot read. See [account and key changes](../llm-agent/README.md#continue-an-exported-anthropic-run-with-another-key-or-account).

With `drop_mismatched_thinking` enabled and a thinking object in the request, the agent adds `thinking-binding-controls-2026-08-01` to `anthropic-beta` and sends `thinking.block_binding.prefix_mismatch_behavior: "drop_block"`. It records the reply's `input_transformations` array when present. The local floor applies in both modes. A 400 for thinking bound to another conversation follows the [common 4xx rule](#39-faults-and-retries). [Anthropic preserved thinking](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking)

#### Anthropic streaming and finishes

Streaming begins at `message_start`, assembles text, citations, tool inputs and thinking signatures, and reads the stop reason and cumulative usage from `message_delta`. At block stop, joined nonblank `input_json_delta` fragments supply the input. If their total is blank or absent, the agent keeps the opening block's input, defaulting to `{}`. An input delta on a text or thinking block without an input field makes the reply unusable. A citations delta on a null list starts a list. An `event: error` follows the [stream fault policy](#39-faults-and-retries).

| Neutral finish | Anthropic stop reason |
|---|---|
| `stop` | `end_turn`, `stop_sequence` |
| `length` | `max_tokens`, `model_context_window_exceeded` |
| `tool_calls` | `tool_use` |
| `content_filter` | None |
| `refusal` | `refusal` |
| `invalid_output` | `schema_enforcement_failed` |

A schema enforcement failure keeps non-tool reply parts. The agent discards tool calls before dispatch or delivery to the caller and removes the calls from both the neutral message and `raw` in history. Evidence records `tool_calls_discarded` when calls were removed.

A server tool's `pause_turn` continues within the round and token limits and counts against the round limit. If a limit interrupts the turn, the Completion reports `tool_rounds` or `budget` with the latest pause's neutral content. This includes a derive that lowers the budget to the tokens already used or below before the continuation. History removes consecutive paused assistant entries from the unfinished continuation and applies the instruction fold if that removes an assistant boundary. Evidence records `paused_assistant_removed` with the count and finish reason.

#### Anthropic restore

An active `pause_turn` needs its provider-side continuation. An API switch during that pause fails restore with `history_incompatible: paused_turn`. Changing `anthropic_messages.system_messages` from `"inline"` to `"refuse"` with retained inline instructions fails restore with `history_incompatible: system_position`. Switching to Messages can also give `history_incompatible: system_position` when retained instructions cannot be placed on this wire.

### 3.13 Chat Completions

| Member of `chat_completions` | Wire behaviour |
|---|---|
| `token_field` | Names the output limit field on the wire. |
| `seed` | Sent as `seed` when supplied. |
| `stream_usage` | Adds `stream_options.include_usage: true` when streaming unless set to `false`. |
| `tool_images` | Applies the [image policy for tool results](../llm-agent/README.md#chat-completions). |

See the [object defaults and provider notes](../llm-agent/README.md#chat-completions), the [network bindings for Chat Completions](../llm-agent/README.md#chat-completions-request-and-coverage) and [Tested against live services](#tested-against-live-services).

#### Chat Completions common setting rules

- The default `path` is `/v1/chat/completions`. If both the Prompt and config leave `max_output_tokens` unset, the agent omits the output token field. It sends `temperature`, `top_p` and `stop` when supplied.
- `reasoning.effort` is sent as `reasoning_effort`, with values including `none`, `minimal`, `low`, `medium`, `high` and `xhigh`. Config refuses `reasoning.budget_tokens` at `/reasoning/budget_tokens`.
- `response_format` supports `json_schema` and `json_object`.
- Reserved `extra_body` keys are `model`, `messages`, `stream`, `stream_options`, `response_format`, `max_tokens`, `max_completion_tokens`, `tools`, `tool_choice`, `parallel_tool_calls`, `n`, `temperature`, `top_p`, `seed`, `stop` and `reasoning_effort`.

#### Chat Completions wire conversion

- Roles are `system`, `developer`, `user`, `assistant` and `tool`. Instructions can appear in the middle of the conversation. Trimming keeps instructions immediately before a user turn with that turn and preserves their role. Message names are supported for roles other than `tool`. Omitted tool message names record `tool_message_name`.
- A message with only text or JSON parts goes out as a newline-joined string in every role. User messages with media use arrays. These carry image data URLs, opt-in HTTPS image links, WAV and MP3 `input_audio`, and inline `file` with `file_data` and `filename`. Unsupported media, inline media in system, developer or assistant messages, and file links fail with `unsupported_part`. Images in tool results use `tool_images`.
- Assistant messages carry text, refusal and function calls. The wire groups text and calls, losing their interleaving. The agent joins multiple refusals and tool result text with newlines. Structured tool results without text use JSON fallback, and tool errors add a leading `[error]` line. The agent records conversion losses in evidence.
- Function definitions carry `name`, `description`, `parameters` and `strict`. Definitions and caller-supplied calls use 1–64 ASCII letters, digits, underscores and hyphens. Type lists containing `"object"` are preserved for attached and environment tool definitions. Tool choice supports `auto`, `none`, `required` and a named function, with `parallel_tool_calls` support. Empty or blank function arguments decode to `{}`. The original string stays in `raw`.
- Usage includes input and output tokens, cache reads and writes, and reasoning tokens.
- The agent requests one choice. The neutral format has no representation for `n` greater than 1, `logprobs` or `top_logprobs`, `logit_bias`, presence and frequency penalties, audio output (`modalities`, `audio`), custom tools, `prediction`, the `allowed_tools` tool choice, `file_id`, web search options, `store`, `metadata`, `service_tier`, `user`, or the deprecated `functions` and `function_call`. Provider request fields can pass through via `extra_body` subject to its reserved keys.

#### Chat Completions reasoning replay

On the same API and configured model, the agent replays the raw assistant message with its reasoning fields, such as DeepSeek's `reasoning_content` and vLLM's or OpenRouter's `reasoning` and `reasoning_details`. Entries from other models use neutral Messages. Neutral conversion omits reasoning text and opaque reasoning, counting them separately as `reasoning_dropped` on each request that omits either. The Messages thinking floor has no effect on these requests.

Replay converts assistant content arrays of text and refusal parts into string fields and sends other arrays verbatim. It fills in `"type": "function"` for calls with missing or null type in the request copy. For verbatim content arrays, the input estimate counts parts other than text and refusals at four serialized JSON characters per token. The [trim estimate](../llm-agent/README.md#behaviour) counts `reasoning_details` separately from the text in `reasoning_content` or its fallback, `reasoning`.

In streamed replies, OpenRouter `reasoning_details` text and summary fragments with matching index, type and format join in arrival order at stream end. The assembled detail takes the first fragment's position and retains a consistent ID and, for text, signature when supplied. The agent preserves encrypted entries, unindexed details and groups with ambiguous metadata as received. History, Completion records and same-model replay use the assembled details. The recorded HTTP response retains the original SSE, and unstreamed replies retain their original `reasoning_details`.

#### Chat Completions streaming and finishes

- The agent concatenates `delta.content`, refusal text and the `tool_calls[index]` arguments. The role and each indexed call's ID, type and function name keep their first nonempty value. A conflicting later value makes the reply unusable.
- The agent concatenates `reasoning_content` and `reasoning`. Unknown message-level string fields are concatenated, and other unknown fields keep the last value. Null delta fields leave accumulated values in place.
- The agent takes `finish_reason` from the chunk that supplies it. It reads usage from the chunk with `choices: []` (OpenAI) or the last content chunk (DeepSeek, OpenRouter).
- An error envelope in a chunk or at choice level, or `finish_reason: "error"` on either reply path, is a retryable provider fault. If an error arrives after partial output, the failed attempt contributes no assistant content to the Completion or history. [OpenRouter errors](https://openrouter.ai/docs/api-reference/errors-and-debugging)

| Finish reason | Neutral finish |
|---|---|
| `stop` | `stop` or `refusal` with `message.refusal` |
| `length` | `length` |
| `tool_calls`, `function_call` | `tool_calls` |
| `content_filter` | `content_filter` |

## 4. Provider presets (`llm-agent/presets/`)

Presets are available for Anthropic, DeepSeek, Gemini's OpenAI-compatible endpoint, Ollama, OpenAI, OpenRouter, and vLLM. Each file supplies a config fragment, a route with its host, scheme, paths, `request_headers`, `response_headers`, and credential identity, and the need to bind. It also records `source`, `retrieved`, and `status`. Prices and model catalogues are outside the presets' scope.

The status is `tested against the live service on <date>` or `from the documentation, not tested`. Only tested presets are called supported, and only for the configurations and models described in the preset README. [Preset test status](../llm-agent/presets/README.md#test-status)

Size `limits.requests` per agent instance as Prompts × (1 + `max_tool_rounds`) × (1 + len(`retry.waits`)). In a room, allow up to `max_turns_per_member` + 1 Prompts per member to cover the `first` opening. The presets allow 4545 requests for 100 turns, the opening Prompt, and the default round and retry limits.

## 5. The chat room: `awere-ai.chat-room.room`
### 5.1 Ports and posting

- **Ports**
  - Out `deliver: Prompt`, directed with `to=` to one member at a time after `latency`.
  - In `inbox: Completion`. The sender is `input.sender`.
  - Optional Out `posted: Envelope`, undirected. It emits each opening message and each accepted post at acceptance. AWERE 0.9.1 records unconnected emissions in the trajectory with an empty delivery list.
  Connect one `deliver`/`inbox` pair per member.
- **`posting: text`** (the default)
  - The Completion's text parts are posted to the fixed `post_to` address. The default is the first channel. Reasoning and refusal parts are never posted.
  - Empty or whitespace-only text passes.
  - No tools are offered.
  - The next Prompt puts text post feedback before the newly visible posts, in acceptance or refusal order. An acceptance reads `Your post was accepted as #general/4.` A refusal gives its code and reason, for example `Your post was not accepted: text_too_long (limit 4096 characters).`
- **`posting: tools`**
  - The room offers `send{to, text, data?}`, `pass{}` and `leave{}`. The default `tool_choice` is `auto`. A successful reply without calls counts as a pass. Free text goes to the evidence.
  - `send.to` is one string. `#general` names a channel. `@bob` or `@bob, @carol` names direct recipients. The parser trims whitespace around the address and each comma-separated recipient. A bare name resolves to its channel or member. Unknown or invalid names produce `invalid_address`.
  - Tool schemas use `type`, `properties`, `required` and `description`. The `to` field describes the member's allowed addresses. The `data` field is advertised only when `data_schema` is set and then uses that schema.
  - Results in the next Prompt report acceptance or an `is_error` refusal. Blank text without data produces `empty_post`. A data-only post carries a JSON part. A direct send addressed only to its sender produces `self_address`. A direct send with other recipients who have all left produces `recipients_left`. Envelope construction failures produce `invalid_envelope`. Refusals leave the accepted-post total and conversation IDs unchanged.
- **Config check.** Text posting requires a channel all members can post to. Direct addresses and `data_schema` require tools posting. A channel that shares a member's name produces `name_clash`. More than 256 opening messages produces `too_many_openings` in either policy.

### 5.2 Prompts

A member's Prompt holds `messages` in this order.

1. the tool message answering its previous calls, if any, including refusals for calls received in text mode.
2. one nonempty user message with a first-Prompt identity line, if applicable, then text post feedback and the new Envelopes. Each Envelope has a header text part such as `[#general/3 · alice → #general · t=12.5]` or `[@alice+bob+carol/3 · alice → @bob,@carol · t=12.5]`, followed by its content parts.

Each member's first user message starts with `[room] You are alice in #general.` even when there are visible posts. In text mode the line names the `post_to` channel, which defaults to the first channel. In tools mode it names the first channel the member belongs to, or uses `[room] You are alice.` if the member has no channel. A first user message with no posts or feedback adds `No messages yet.` on its own line. Later empty turns contain `[room] No new messages.`

Configure `system` on each LLM agent with its member name and task. The agent keeps those instructions when it trims the first room Prompt from history.

`state` carries `{turn, you, channels, direct_to, accepted, more, last, limits}` for programmatic members.

**IDs** are numbered per conversation.

- `#<channel>/n` for a channel.
- `@<sorted members joined by +>/n` for a direct set.

Every member of a conversation sees all of it, so a member sees no gaps it could read. The room-wide position stays in the room's state and evidence.

### 5.3 Config (`awere-ai.chat-room.config` 1.0)

**Members and channels**

| Field | Default | Meaning |
|---|---|---|
| `members` | required | `list[Name]` ≤ 64 |
| `channels` | `[]` | `[{name, members: list[Name] \| "all", topic?}]` |
| `direct` | false | Allow direct messages (tools mode) |

**Posting**

| Field | Default | Meaning |
|---|---|---|
| `posting` | `text` | `text` or `tools` |
| `post_to` | first channel | Text mode only |
| `tool_choice` | `auto` | Tools mode only |
| `data_schema` | none | Tools mode only |
| `unprompted` | false | Accept Completions without `prompt_id` |

**Opening and turns**

| Field | Default | Meaning |
|---|---|---|
| `opening` | `[]` | Up to 256 entries of `{sender: Name, to: Address, text}`. The sender may be a non-member, such as `host` |
| `first` | see below | Members who get the first Prompt |
| `policy` | `reactive` | `reactive` or `round_robin` |
| `order` | `members` | Round-robin only |
| `rounds` | 5 | Round-robin only |
| `latency` | `"0"` | Logical delay before a Prompt is delivered |

In reactive mode the default `first` is every member who can see an opening message, or all members if there is no opening. Round-robin starts with `order`.

**Limits**

| Field | Default |
|---|---|
| `max_turns` | 100 |
| `max_turns_per_member` | 20 |
| `max_messages` | 200 (accepted posts) |
| `max_posts` | 4 per Completion |
| `max_text` | 4096 |

### 5.4 Who speaks

**`reactive`**

- The members in `first` get a Prompt at t = 0.
- After that, a member gets a Prompt when it can see an unread member post and has no Prompt outstanding. Unread opening messages arrive with that Prompt. Openings alone trigger only the initial `first` selection.
- Pending tool results and text post feedback wait for the next eligible Prompt.
- A Prompt carries the oldest 256 unseen messages, and `more` counts the rest. A member post still unseen after that page can trigger the next Prompt.

**`round_robin`**

- One Prompt at a time, to the next member in `order` that hasn't left. It carries all that member's unseen messages.
- The run ends after `rounds` rounds.

**End.** The room ends when no member has an outstanding Prompt or a new post to see, a limit is reached, or everyone has left. The corresponding outcomes are `quiescent`, `limit`, and `left`.

`last = true` marks a final Prompt when the current allocation, turn limits, or final round prove it is final. In round-robin with `unprompted: true`, the estimate allows for peers to leave before their next slots. Unprompted turns can consume the remaining budget after scheduling, so `last = false` gives no guarantee of another Prompt. Leaving clears any outstanding Prompt and records `outstanding_abandoned` if one was open.

For a run with a fixed policy, let **N** be the member count, **F** the resolved reactive startup selection and **O** the opening count (at most 256). The total number of Prompts is bounded by

- Reactive ≤ min(`max_turns`, N·`max_turns_per_member`, |F| + (N−1)·`max_messages` + N·⌊O/256⌋).
- Round-robin ≤ min(`max_turns`, N·`max_turns_per_member`, N·`rounds`).

After startup, each reactive Prompt either delivers a member post or fills all 256 entries with openings ahead of an unread member post. Each member post is new to at most N−1 readers. Each reader can receive at most ⌊O/256⌋ full pages of openings. Each round-robin slot gives at most one Prompt. Prompts and unprompted turns each spend one room turn and one member turn.

### 5.5 Visibility

- A direct message is seen by its sender and its recipients.
- A channel message is seen by the channel's members.
- Senders learn the ID of their post from the acceptance line or tool result. The room omits their own posts from their later Prompts.

### 5.6 Derive and echo

The room accepts changes to the limits, latency, policy, rounds, and `tool_choice` on derive. The settings apply when the room next schedules a Prompt. Scheduled Prompts keep their content and delivery time.

Echo is strict by default. It checks for empty messages, misplaced results, missing or duplicate results and results without a pending call. Its failures use the agent's corresponding `sdk.Fail` codes. Echo declares the shared Prompt and Completion ports with zero lookahead and runs without a provider.

AWERE 0.9.x accepts a derive that rebinds a member to a different component. The derived run fails at restore. Echo raises `sdk.Refuse` with `foreign_snapshot` when the SDK passes `previous=None` or gives it state from a different component. If the SDK calls the agent's restore hook with `previous=None`, the agent raises `sdk.Refuse` with `the snapshot uses a different config schema`.

A derive can reconfigure a member with `set_config` or move it to a new version of the same component with the same config schema ID. Echo preserves its turn count and pending room calls when reconfigured.

## Tested against live services

The network runs used AWERE 0.9.1 on 2026-12-22 and went through the mediator. Each scenario ran once; the thinking conversation ran in two variants, described below. The runs provide no benchmark results.

### Anthropic Messages

The only model tested was `claude-haiku-5-5`, with `anthropic-version` set to `2026-10-21`. The thinking tests used adaptive thinking, first at effort `medium` and then, with harder questions on turns 3 and 4, at effort `high`. At `medium` the model did not think on turns 3 and 4; at `high` it thought on all five turns.

**Shown**

- The service accepted a forced named tool choice with adaptive thinking.
- A tool returned a PNG. The tool round completed and the model gave a final answer.
- In a five-turn thinking conversation, the service accepted a signed thinking block sent back unchanged on the next turn.
- The service accepted requests after the thinking floor dropped earlier blocks, both after an image note and after a trim.
- After a trim, the service accepted a signed thinking block sent back unchanged: the block from turn 4 was resent byte for byte on turn 5, after turn 4's request had trimmed the first exchange.
- With `prefix_mismatch_behavior: "drop_block"` and its beta header on every request, the service accepted all five requests of the same conversation and reported an empty `input_transformations` array each time.
- The service accepted an inline system message.

**Not shown**

- That `drop_block` actually drops a mismatched block. The agent sent only valid blocks, so nothing was dropped.
- Any other Anthropic model.

### OpenRouter Chat Completions

The runs streamed replies from `qwen/qwen3.7-flash` and `mistralai/mistral-5-nano`.

**Shown**

- A tool returned a PNG and completed a full tool round.
- Two room members made six alternating posts.
- A derive changed one member's model. It continued with the same history and omitted the previous model's reasoning.
- Each member's earlier replies were sent back with their streamed `reasoning_details` assembled into one entry per reasoning block, matching the plain `reasoning` text, and the service accepted every such request (Qwen in the discussion, Mistral after the derive).

The tool round ran with an earlier build that sent streamed reasoning back as received, one entry per fragment; the discussion and the derive ran with the published build.

**Not shown**

The live replay checks covered only unsigned reasoning from Qwen and Mistral. Signed reasoning is untested.

### Other providers

The other providers' presets come from documentation only.

## 6. Left out

- Token-by-token streaming between components.
- Further turn-taking policies.
- Threads, edits, reactions and posting images from the room.
- Membership changes during a run.
- The OpenAI Responses API and the native Gemini API.
- History summarization, prices, and cost in currency.

## 7. Examples (in `examples/llm/`)

1. **Discussion.** Two agents post in one channel in text mode. Their `system` instructions name their roles and ask for one or two sentences per post. A derive between turns changes one member's model with `set_config`. The agent keeps its conversation and uses the new model on its next request. [Run Discussion](../examples/llm/discussion/README.md)
2. **Tool and image.** A task asks for a chart. The agent calls an attached `chart` tool component that returns a PNG. The example runs once per wire format. [Run Tool and image](../examples/llm/tool-image/README.md)

The agent README shows how to continue a conversation with another model from a checkpoint. The loopback debug test verifies the next request's `model` for both APIs. [Agent checkpoint example](../llm-agent/README.md#continue-from-a-checkpoint-with-another-model)

Both examples use loopback providers that serve documented response structures. Both pass `awere-verify` in debug and at L2. Discussion derives from a checkpoint. Tool and image restores from one. The L2 runners use Apptainer by default and also accept Bubblewrap. [Run the examples at L2](../examples/llm/README.md#run-at-l2)

The live specs reserve 2,048 output tokens per response. Haiku 5.5 can spend that allowance on thinking as well as visible text when `thinking` is omitted. The response cap and the run-wide token budget are separate settings.

## 8. Tests and fixtures

Wire tests use provider documentation examples. Where the source licence allows copying, the fixtures include the original examples and a licence notice. Other fixtures use minimal bodies with the same structure and link to the documentation page. If the documentation supplies only a schema, the test follows that schema and says so.
