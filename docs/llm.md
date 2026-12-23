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
- **`developer`** keeps its role in Chat Completions. Anthropic Messages treats it as `system` (§3.5).

The caller supplies and answers environment tools. The agent dispatches attached tools to AWERE components and collects their results (§3.10).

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

- The agent receives `prompt: Prompt` and emits `completion: Completion`.
- For attached tools, it emits `tool_call: ToolCall` with `to=<instance>` and receives `tool_result: ToolResult`.
- The agent declares `deterministic = True`. Mediator replies are recorded inputs. Completions and state contain no wall-clock values, including retry wait times.

### 3.2 Network and credentials

A network need names the binding the agent uses to reach a provider. The agent declares three optional needs. It starts only when the run spec binds exactly one.

| Need | Placement | For |
|---|---|---|
| `provider` | `authorization: Bearer <key>` | OpenAI-style services and Anthropic |
| `provider_key` | `x-api-key: <key>` | Anthropic |
| `provider_open` | none | Keyless local servers |

- The wire format (`api`) and the placement are chosen independently.
- AWERE 0.9.1 allows one credential placement per need. The agent provides a separate need for each placement and one for keyless access.
- The mediator forwards only application headers listed in the route's `request_headers`. It drops others without an error. Every preset therefore lists every header the agent sends for its wire format and credential placement, and the tests check that.

### 3.3 Config (`awere-ai.llm-agent.config` 1.0)

**Wire format and model**

| Field | Default | Meaning |
|---|---|---|
| `api` | required | `chat_completions` or `anthropic_messages` |
| `model` | required | Sent as is |
| `path` | per api | `/v1/chat/completions` or `/v1/messages` |
| `scheme` | `https` | `http` is allowed only with the keyless need `provider_open` |
| `port` | none | Port on the bound host |
| `anthropic_version` / `anthropic_beta` | `"2026-10-21"` / `[]` | Anthropic version date and beta features. |
| `anthropic_system_messages` | `"inline"` | Select `"refuse"` to reject later instructions locally. |
| `anthropic_drop_mismatched_thinking` | `false` | Opt into Anthropic's prefix-mismatch beta while sending thinking. |
| `expect_model` | none | The reply's `model` must be one of these names. A mismatch fails. The agent records a reply with no model as unverified. |

The agent applies the rules of the configured `anthropic_version` locally, whatever the server accepts. Check the `anthropic-version` values your Messages-compatible server accepts. Pin `anthropic_version` to `"2023-06-01"` when the server or your sampling settings require it. [OpenRouter Messages support](https://openrouter.ai/docs/cookbook/coding-agents/claude-code-integration) [vLLM Messages support](https://docs.vllm.ai/en/stable/serving/online_serving/)

**Generation**

| Field | Default | Meaning |
|---|---|---|
| `system` | none | A system message that opens every conversation |
| `max_output_tokens` | unset | Required in the Anthropic config. Chat Completions omits the token field when the Prompt and config both leave it unset. |
| `output_reserve` | 4096 | Local trimming reserve when both output limits are unset. |
| `token_field` | `max_completion_tokens` | Chat Completions only: `max_completion_tokens` or `max_tokens` |
| `temperature`, `top_p` | none | Anthropic versions dated `2026-10-21` or later refuse both with `unsupported_for_version`. |
| `seed` | none | Chat Completions only |
| `stop` | none | |
| `reasoning` | none | `{effort?: string, budget_tokens?: integer}`. Effort matches `[a-z]+` and is sent as supplied. Chat Completions values include `none`, `minimal`, `low`, `medium`, `high` and `xhigh`. Anthropic values include `low`, `medium`, `high`, `xhigh` and `max`. Anthropic also accepts a token budget instead of effort. |
| `cache` | none | Anthropic only: `{system, tools, auto: bool, ttl: "5m"\|"1h"}` |
| `response_format` | none | Default when a Prompt sets none |
| `stream` / `stream_usage` | false / true | With Chat Completions streaming, the agent sends `stream_options.include_usage: true` unless `stream_usage` is false. |
| `extra_body` | `{}` | Provider fields passed through unchecked. Keys the agent sets for the chosen api are refused (§3.5) |

**Context and tools**

| Field | Default | Meaning |
|---|---|---|
| `max_context_tokens` | required | Total context before the output reserve. |
| `trim_to` | `"0.7"` | Decimal string in [0.1, 1). The fraction of the input target to aim for once the estimate exceeds that target. |
| `max_images_resent` | 4 | Image count that triggers permanent replacement of older images (§3.7). |
| `image_token_estimate` | 1000 | Image cost in the trimming and missing-usage estimates |
| `tools` | `[]` | Attached tools: `[{tool: ToolDefinition, instance: Name}]` |
| `max_tool_rounds` | 8 | |
| `tool_timeout` | `"60"` | Logical seconds per attached call |
| `tool_images` | `follow_up_user` | Chat Completions only: how images in tool results travel, `follow_up_user` or `refuse` |
| `allow_links` | false | Allow `link` parts (§3.8) |

**Faults and limits**

| Field | Default | Meaning |
|---|---|---|
| `retry` | `{waits: ["2","10","30","90"], retry_after_cap: "120", uncertain: false}` | §3.9 |
| `token_budget` | none | Total tokens (input + output) for the whole run. Counted from the reported usage, or from the trimming estimate when a reply reports none, which is noted in the evidence. A `reset` doesn't clear it. A derive with `set_config` can raise it. The reply that uses it up keeps its own finish and `parsed` unless it has attached calls or pauses an Anthropic turn. Pending attached calls get budget errors, and a paused turn ends with `budget`. Subsequent Prompts are refused before history trimming or any provider request, with `finish = budget` and rollback as in §3.9. |
| `on_failure` | `fail` | `fail` or `skip` |

Chat Completions refuses `cache`, `anthropic_version` and `anthropic_beta`. It ignores the Anthropic system-message and mismatch policies. Anthropic requires `max_output_tokens` and refuses `seed`, `token_field`, `stream_usage`, `tool_images` and a `json_object` response format. Version comparisons use calendar dates. Versions dated `2026-10-21` or later also refuse `extra_body.top_k` with `unsupported_for_version`. Earlier versions keep the sampling settings. [Anthropic API versions](https://platform.claude.com/docs/en/api/versioning)

For Messages versions from `2026-10-21` onward, the agent checks the assembled request after replay and role merges. A top-level assistant document gives `document_in_assistant`. User text with citations gives `citations_in_user`, including text inside a user search result. Both errors occur before the provider call. Assistant text can carry replayed citations, and a document can appear inside an assistant tool result. [Anthropic version migration](https://platform.claude.com/docs/en/api/migration-2026-10-21)

The context must leave at least 1024 tokens for input after reserving the configured `max_output_tokens` or, when unset, `output_reserve`. A smaller remainder gives `context_too_small`. The same minimum applies when a Prompt overrides the reserve with its own `max_output_tokens`.

An AWERE derive starts a new run from a checkpoint and can apply a `set_config` change. For the agent, it can set the fields below. The resulting config must pass `check_config` for its API.

- `api`, `model`, `path`, `scheme`, `port`
- `anthropic_version`, `anthropic_beta`, `anthropic_system_messages`, `anthropic_drop_mismatched_thinking`, `cache`
- `max_output_tokens`, `max_context_tokens`, `output_reserve`, `trim_to`, `token_field`, `seed`, `stop`, `reasoning`, `response_format`, `stream`, `stream_usage`, `temperature`, `top_p`, `extra_body`
- `max_tool_rounds`, `tool_timeout`, `tool_images`, `max_images_resent`, `image_token_estimate`, `allow_links`
- `retry`, `token_budget`, `on_failure`, `expect_model`, `system`
- `tools`. Removing a tool or moving it to another instance while a call to it is pending is refused with `tool_pending`. Attaching a tool with a name already used by an environment tool is refused with `tool_name_conflict`.

The thinking floor is the number of earlier assistant entries whose Anthropic thinking blocks are omitted on replay (§3.6). A changed `system` takes effect on the next Prompt that resets the conversation. Until then, the agent uses the existing instruction prefix and keeps the thinking floor. Changing from Anthropic `"inline"` to `"refuse"` with retained inline instructions fails at restore with `history_incompatible: system_position`.

A derive that changes the context limit or output reserve rechecks the input target of the active Prompt and every queued Prompt at restore. A target below 1024 refuses the restore with `context_too_small`. An API switch reports the same code within `history_incompatible`.

### 3.4 One Prompt

1. If `reset` is set, drop the history.
2. Check the role rules and pair tool calls with results before appending `messages` or requesting a provider reply. Results for pending environment calls from the previous Completion must precede all other messages (`tool_results_first`). A Prompt can also include complete exchanges, such as few-shot examples, by including each assistant tool call before its result in the same Prompt. Its call IDs must be unique within the Prompt and the current history after applying `reset` (`call_id_reused`). Generated IDs avoid all IDs used during the run. Only tool messages may intervene between that assistant message and the result (`tool_result_order`). Each call must receive exactly one result (`missing_tool_result` for missing or duplicate results). A result that matches neither source is refused with `tool_result_not_pending`.
3. If the run's token budget is exhausted, emit a budget Completion and roll back (§3.9). Otherwise estimate the input against `max_context_tokens` minus the Prompt's output limit, the configured output limit, or `output_reserve`, in that order. A target below 1024 fails with `context_too_small` before requesting a provider reply. On both APIs, when the estimate exceeds the target, trim to at most `trim_to` times that target, or until no eligible exchange remains.
   - drop the oldest whole exchanges, keeping an assistant's calls with their results. Preserve every message from the current Prompt.
   - keep the contiguous system and developer messages at the start of the conversation, including after a reset. History stores their count. Anthropic inline instructions stay with the preceding user turn, including folded instructions. Chat Completions instructions immediately before a user turn stay with that turn and keep their original role.
   - use the last reported input tokens as a baseline when available. Adjust for removed history and estimate new content. Estimate text, serialized JSON, and tool arguments at four characters per token. Estimate files and audio at four base64 characters per token and each inline or linked image at `image_token_estimate`. Count structured tool results sent as fallback text. For verbatim Chat Completions content arrays, count all parts other than text and refusals at four serialized JSON characters per token. The estimate counts replayed reasoning, including both `reasoning` and `reasoning_details` on Chat Completions. This can trim history before the provider's context limit requires it.
4. Apply the image limit (§3.7).
5. Build the request with the wire module. Send it, with faults handled as in §3.9.
6. Parse the reply into a neutral assistant Message and keep the provider's verbatim message beside it (§3.6).
7. Run the attached calls, if any (§3.10), and repeat from step 5 for the next round.
8. Emit the Completion and record the provider calls.
   - reported `usage` is summed over all rounds. For the run budget, a reply without usage counts the estimated request input plus estimated reply parts, with `usage_estimated` in the evidence. Malformed usage is treated as missing and also records `invalid_usage`.
   - `meta` includes `trimmed_turns`, `trimmed_images` and the last unknown `provider_finish`, when present.
   - one evidence record per provider call holds the attempts, faults, statuses and expect-model result.

**Finish when environment calls are present.** If `message` holds environment `tool_call` parts, `finish` is `tool_calls`, whatever the provider said. `budget` and `tool_rounds` then apply only to the attached calls, as recorded in `steps`.

**Unusable model output.** The agent treats the following as transient faults. It retries the request and applies `on_failure` when the retries run out.

- a tool name outside the schema's `ToolName`.
- a missing or non-string finish reason.
- malformed tool-call structure.

A name the schema allows but the wire format's sending rule doesn't (for example `functions.lookup`) is accepted on receipt and passed on like any other call.

**Forced tool choice.** A `required` or named `tool_choice` applies to the first request of a Prompt. Later attached-tool rounds use `auto`.

When the Prompt sets a `response_format`, `parsed` is the reply's JSON, provided it validates against the schema. Validation uses a small checker that supports `type`, `properties`, `required`, `additionalProperties`, `items`, `enum`, `const`, `minimum`, `maximum`, `minLength`, `maxLength`, `minItems` and `maxItems`. A schema with other keywords is refused. A reply that does not validate gives `finish = invalid_output`, with the text kept and no `parsed`. A `length` finish stays `length`, with no `parsed`.

### 3.5 Wire formats

Each wire module provides the same interface.

- `request(history, prompt, config) → body`.
- `parse(body) → (Message, finish, usage, model, raw)`.
- `parse_stream(bytes) → the same`.

The agent's logic knows only the neutral types.

For both APIs, a Prompt rejects user, system or developer messages with no parts or only blank text, and tool messages with no parts. These checks report `empty_message`.

Tool definitions with no `input_schema.type` get `"type": "object"` on the wire. Chat Completions sends type lists containing `"object"` unchanged. Anthropic Messages narrows those lists to `"type": "object"` and records `tool_schema_narrowed` in the provider call's `wire_losses` evidence. Other explicit types give `invalid_tool_schema` when checking attached tools in the config or environment tools in a Prompt.

**Chat Completions coverage.** The conversions preserve meaning without requiring identical bytes.

- roles `system`, `developer`, `user`, `assistant` and `tool`. Message names are supported for roles other than `tool`.
- content parts `text`, `image_url` (data URL and https URL), `input_audio`, and `file` with `file_data` and `filename`.
- the assistant's `content`, `refusal` and function `tool_calls`.
- tool messages with text content.
- function `tools` (`name`, `description`, `parameters`, `strict`).
- `tool_choice` (`none`, `auto`, `required`, a named function) and `parallel_tool_calls`.
- `response_format`.
- `max_completion_tokens` or `max_tokens`, `temperature`, `top_p`, `seed`, `stop`.
- `stream` and `stream_options.include_usage`.
- `finish_reason`.
- `usage`, including cache reads, cache writes and reasoning tokens.
- vendor reasoning fields, carried verbatim in `raw` (§3.6).

**Chat Completions fields outside the neutral format.** Request fields in this list can pass through `extra_body`, subject to the reserved keys below.

- `n` > 1.
- `logprobs` and `top_logprobs`.
- `logit_bias`, presence and frequency penalties.
- audio output (`modalities`, `audio`).
- custom (free-form) tools.
- predicted output (`prediction`).
- the `allowed_tools` tool choice.
- `file_id`.
- web search options.
- `store`, `metadata`, `service_tier`, `user`.
- the deprecated `functions` and `function_call`.

**Limits of conversion to Chat Completions.**

- the order of text relative to tool calls in one reply.
- images in tool results (`tool_images`: sent in a following user message, or refused).
- `is_error` (a leading `[error]` line).
- `structured` without text (sent as JSON text).
- tool message names (omitted and noted as `tool_message_name` in the evidence).
- opaque reasoning from another model or API (dropped and counted in the evidence).

A message containing only text or JSON parts goes out as a newline-joined string in every role. DeepSeek and some other providers require strings outside user messages. Neutral conversion uses content arrays for user messages that carry media. It also joins tool result text and multiple refusals with newlines. Empty or blank function arguments decode to `{}`. The agent keeps the original string in `raw`. User messages can carry media and image links. Tool images follow the rule above. Inline media in system, developer, or assistant messages and file links fail with `unsupported_part`.

**Anthropic Messages conversion.**

- Leading system and developer messages become top-level `system` text blocks. With the default `anthropic_system_messages: "inline"`, the agent places a Prompt's later instructions together after its last user or tool-result message, in their original order. They go on the wire as one `system` turn with text blocks, directly before an assistant turn or at the end of `messages`. The placement keeps instructions outside the tool-use/result pair. Evidence records the number of repositioned messages as `system_moved` and each developer conversion under `developer_as_system`. A Prompt with later instructions and no user or tool-result turn fails with `system_position`, as does any later instruction in `"refuse"` mode. With `"inline"`, the provider determines model support. [Mid-conversation system messages](https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages#availability)
- The agent omits empty assistant history with `empty_assistant_omitted`. If a user turn would follow inline instructions or omitting an assistant removes the boundary, the agent folds the instructions into the preceding user turn as `[system] …` text blocks. A lost boundary at the tail folds when the Prompt completes, including when a paused assistant is removed. The fold persists in history. Replaying a folded instruction records `inline_instructions_as_user_text`. A Prompt ending with an assistant message, or leaving the resulting request ending with one, fails with `assistant_last`. A provider's paused turn can continue with an assistant message at the end.
- `image` becomes a base64 source.
- `file` becomes a `document` for PDF or UTF-8 plain text. A Prompt with an unsupported file media type fails with `unsupported_part` before trimming.
- The agent refuses `audio`.
- `link` becomes an image or PDF document `url` source. Assistant messages in a Prompt reject images, files, audio, and media links with `unsupported_part`.
- `tool_call` and `tool_result` become `tool_use` and `tool_result` blocks, including images and `is_error` in tool results. The tool-definition name pattern applies to declared tools and named choices. Replayed `tool_use` blocks keep their received names.
- Tool definitions carry `strict` when supplied, including `false`. [Strict tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/strict-tool-use)
- `reasoning` preserves signed `thinking` and `redacted_thinking` in the matching raw replay. The API has no plain reasoning field for neutral replay.
- `refusal` maps to the `refusal` stop reason.
- The agent drops `name` and records the omission in the evidence.
- `ToolChoice.required` becomes `any`, and `parallel_tool_calls = false` becomes `disable_parallel_tool_use`. A required or named choice gives `tool_choice_with_thinking` when `reasoning.budget_tokens` selects manual extended thinking. This also applies to an attempted override in `extra_body`. With adaptive thinking or with reasoning unset, the agent sends a forced Prompt choice and handles any model-specific 400 as in §3.9. [Anthropic tool choice](https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools#forcing-tool-use)
- thinking with `reasoning.budget_tokens` requires a budget of at least 1024 and below the configured `max_output_tokens`. A Prompt whose effective output cap violates that bound fails with `invalid_reasoning_budget`. The agent checks effective Anthropic settings at enqueue and before each request, including for a queued Prompt after a derive.
- `response_format` json_schema becomes `output_config.format`.
- Usage sums input, cache creation and cache reads into the input total and takes `output_tokens` for output. When `iterations` is supplied as a list, usage sums the rows. A null value uses the top-level counts.

**Finish reasons**

| Neutral | Chat Completions | Anthropic |
|---|---|---|
| stop | `stop` | `end_turn`, `stop_sequence` |
| length | `length` | `max_tokens`, `model_context_window_exceeded` |
| tool_calls | `tool_calls` (`function_call`) | `tool_use` |
| content_filter | `content_filter` | none |
| refusal | `stop` with `message.refusal` | `refusal` |
| invalid_output | none | `schema_enforcement_failed` |

`pause_turn` from server tools is replayed as a continuation and counts against the round limit. See §3.9 for history cleanup at the limits.

Both APIs use a structurally valid reply with an unrecognized finish string. It maps to `tool_calls` when the reply contains calls and to `stop` otherwise. Evidence records the raw value as `unknown_finish`. The Completion carries the last such value from the Prompt as `meta.provider_finish`.

Chat Completions recognizes `finish_reason: "error"` as a provider fault on both reply paths. See §3.9.

**Reserved `extra_body` keys.** The agent rejects these keys in `extra_body`.

- Chat Completions reserves `model`, `messages`, `stream`, `stream_options`, `response_format`, `max_tokens`, `max_completion_tokens`, `tools`, `tool_choice`, `parallel_tool_calls`, `n`, `temperature`, `top_p`, `seed`, `stop`, and `reasoning_effort`.
- Anthropic Messages reserves `model`, `messages`, `system`, `max_tokens`, `stream`, `tools`, `tool_choice`, `thinking`, `output_config`, `cache_control`, `temperature`, `top_p`, and `stop_sequences`.

### 3.6 Verbatim history

An assistant entry stores its neutral Message, the request's `api` and configured `model`, and the provider's `raw` assistant message (Chat Completions) or content blocks (Anthropic). Anthropic schema enforcement failures filter the stored blocks as described in §3.9. The request copy uses normalized tool-call IDs. Chat Completions replay also converts text and refusal arrays to strings as in §3.5 and fills an absent or null function-call type.

Anthropic checks a thinking block against the `system`, `tools`, and message content that preceded it. The agent advances the thinking floor through the current assistant entries, including an open tool loop, after a trim, image replacement, inline instruction fold, change to environment or attached tools, rewrite of a retained result during rollback, API switch, or ID rewrite. It also advances the floor when a schema rejection removes a call before thinking in the same entry or a derive changes `extra_body`. The comparison ignores JSON object key order. Requests omit `thinking` and `redacted_thinking` below the floor and keep other blocks, including text and tool calls. The remaining thinking forms a contiguous run. The provider-call evidence records the count as `thinking_omitted` with the latest reason (`trim`, `image_note`, `system_folded`, `tools_changed`, `extra_body_changed`, `rollback`, `api_switch`, or `id_rewrite`). A reset clears the floor. [Anthropic prefix checks](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks)

Appending inline instructions or changing only the Anthropic model preserves thinking above the floor, including in an open tool loop. Anthropic discards blocks the destination model or account cannot read. With mismatch handling enabled and a thinking object in the request, the agent adds `thinking-binding-controls-2026-08-01` to `anthropic-beta` and sends `thinking.block_binding.prefix_mismatch_behavior: "drop_block"`. It records the response's `input_transformations` array when present. The local floor applies in either mode. [Anthropic preserved thinking](https://platform.claude.com/docs/en/build-with-claude/preserved-thinking)

Within Chat Completions, a request to the same configured model replays its own raw reasoning fields, including DeepSeek's `reasoning_content` and vLLM's or OpenRouter's `reasoning` and `reasoning_details`. Entries from other models use neutral Messages. Neutral conversion omits both reasoning text and opaque reasoning. Each request that omits either records `reasoning_dropped`, counting the text and opaque values separately. DeepSeek in thinking mode with tools requires `reasoning_content` for earlier turns, so the provider may refuse a switch to DeepSeek in the middle of a tool loop.

An API switch uses neutral history for all existing entries, including tool calls and their results. During restore, the agent checks the entire retained history, attached results received so far, and every queued Prompt against the destination wire module before trimming or sending a request. Queued Prompts are checked in order, and a queued `reset` allows a fresh instruction prefix. Incompatible content or settings, such as invalid inline instruction placement in retained history, unsupported media or a queued environment tool that conflicts with a new attachment, refuse the snapshot with `history_incompatible: <code>`. An active Anthropic `pause_turn` needs its provider-side continuation and refuses an API switch with `history_incompatible: paused_turn`. The thinking floor has no effect on Chat Completions requests.

The agent replaces IDs in the history and queued Prompts that fail the destination pattern with deterministic `awere_<n>` IDs in provider requests. It reserves queued call IDs before assigning replacements and uses the same ID for each call and its result. Outstanding calls continue to accept results with the IDs originally sent to the environment or attached tools. Each replacement records `call_id_rewritten` with the original and new IDs. A derive that changes the API or model emits one `derive` record with the old and new values on the next advance.

### 3.7 Images in the history
Every request resends retained history. Image bytes travel as base64 and each request body is recorded. AWERE's `max_body` is at most 64 MiB.

When a request would carry more than `max_images_resent` images (default 4), the agent keeps the newest `ceil(max_images_resent / 2)` images plus any other images that still need their first send. With a limit of 0, only images awaiting their first send go out, including images in a Prompt and its latest tool round. The agent records their send in history after a usable provider reply. Older inline images become text such as `[image omitted: image/png, 48211 bytes, sha256:9f2c…]`. Linked images become `[image omitted: linked image]`. The notes persist in history across requests and restores. `meta.trimmed_images` counts new replacements across a Prompt's rounds. On Anthropic a replacement advances the thinking floor (§3.6).

### 3.8 Links
A `link` part makes the provider fetch content that the run does not record.
- With `allow_links = false` (the default), a Prompt holding a link fails (`link_not_allowed`).
- With `true`, the URL is recorded but its content is not, and each link is noted in the evidence. A re-execution against a live provider may then see different content.

### 3.9 Faults and retries
**What is retried.** For the faults below, the agent retries with the same request body.

- HTTP 408, 429 and 5xx.
- an error envelope inside HTTP 200, including a Chat Completions choice-level error or a choice with `finish_reason: "error"`.
- an empty or unparseable reply.
- a stream error (an Anthropic `event: error` or a Chat Completions chunk with an `error` envelope or `finish_reason: "error"`).
- a stream body that arrives successfully but lacks its end.

HTTP 4xx replies other than 408 and 429 are never retried. This includes a 400 for thinking bound to another conversation, an unsupported inline system message or a forced tool choice the model rejects. An unknown finish string in a usable reply follows §3.5. Malformed replies remain retryable.

When a Chat Completions error occurs after partial output, the failed attempt contributes no assistant content to the Completion or history. [OpenRouter errors](https://openrouter.ai/docs/api-reference/errors-and-debugging)

A mediator `sdk.NetworkError` uses its `outcome`. Retry `failed`, decline `denied`, and retry `uncertain` only with `retry.uncertain: true`. This includes cuts reported by the mediator as `upstream_response_truncated`. Each attempt records the outcome. An uncertain error without a retry goes to `on_failure`.

An Anthropic `schema_enforcement_failed` reply completes with `invalid_output` and keeps the non-tool parts. The agent discards the reply's tool calls before dispatch or delivery to the caller. History keeps the remaining assistant parts in both the neutral message and `raw`. Evidence records `tool_calls_discarded` when the reply contained calls.

If a paused Anthropic turn runs out of rounds or tokens, the Completion reports `tool_rounds` or `budget` and includes the latest pause's neutral content. This includes a derive that lowers the budget to the tokens already used or below before the continuation. History removes the consecutive paused assistant entries from the unfinished continuation and folds any instructions that lost that boundary as in §3.5. Evidence records `paused_assistant_removed` with the count and finish reason.

**Waiting.**

- Before retry *i*, wait `retry.waits[i]`. If the failed reply carries `Retry-After` in delta-seconds, wait that instead, at least 1 s and at most `retry_after_cap`. A cap below 1 s is treated as 1 s. The number of retries is always `len(retry.waits)`. An HTTP-date `Retry-After` is ignored, because resolving it needs a clock.
- All waiting happens on the wall clock inside the handler, in one function `wait()`. Logical time does not move.
- In AWERE 0.9.1 a replay waits again.
- Route timeout × (1 + len(`retry.waits`)) + Σ max(`waits[i]`, `retry_after_cap`) must fit within `watchdog.advance` (3600 s by default). The 600 s preset timeout and default waits use 5 × 600 + 480 = 3480 s. `check_config` caps the wait sum at 1800 s.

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

- **Call IDs.** The agent fills missing, empty, and repeated IDs in complete and streamed replies with `awere_<n>`. The counter survives resets and snapshots. Each fill emits `call_id_filled`. The neutral call, dispatch, and replay use the same normalized ID, including across replies. Stored raw replies keep the provider's original IDs.
- **Sending.** The agent sends all attached calls from one reply at once to their instances.
  - A **tool component** is any component with In `call: ToolCall` and Out `result: ToolResult`. It answers `to=input.sender` with `after=` its duration.
- **Collecting.** The agent collects results in call order.
  - A missing result after `tool_timeout` becomes an `is_error` result.
  - A result that arrives late, or for an unknown call, goes to the evidence and is otherwise ignored.
- **Environment calls.** If the reply also holds environment calls, the agent emits a Completion with `finish = tool_calls` after collecting the attached results. The next Prompt must answer every environment call.
- **Round limit.** At `max_tool_rounds`, outstanding attached calls get `is_error` results ("round limit"). The finish is `tool_rounds` unless the reply also holds environment calls (§3.4).
- **Terminal attached round.** When a reply ends the Prompt, the Completion message holds its text, refusal, and reasoning. The matching assistant step holds only its attached calls.
- **Queueing.** The agent queues Prompts that arrive while tools are running and processes them in arrival order.
- **Names.** Attached tools and a Prompt's tools must have distinct names.

### 3.11 Streaming

`stream: true` requests server-sent events (SSE). The mediator records the whole stream as one body. The agent receives it from `ctx.fetch` after the exchange.

- **Chat Completions assembly**
  - `delta.content` and the `tool_calls[index]` arguments are concatenated. The role and each indexed call's id, type and function name keep their first nonempty value. A conflicting later value makes the reply unusable.
  - `reasoning_content` and `reasoning` are concatenated.
  - at stream end, OpenRouter `reasoning_details` text and summary fragments with the same index, type and format are joined in arrival order. The assembled detail takes the first fragment's position and retains a consistent ID and, for text, signature when supplied. Unindexed details, encrypted entries and groups with ambiguous metadata are preserved as received. History, Completion records and same-model replay use the assembled details. The mediator's recorded HTTP response still contains the original SSE.
  - `finish_reason` is taken from its chunk.
  - usage is taken from the chunk with `choices: []` (OpenAI) or the last content chunk (DeepSeek, OpenRouter).
- **Anthropic assembly** starts with `message_start`, assembles text, citations, input and thinking blocks, then reads the stop reason and cumulative usage from `message_delta`. At block stop, nonblank `input_json_delta` fragments joined together supply the input. If the total is blank or absent, the agent keeps the opening block's input, defaulting to `{}`. An input delta on a text or thinking block without an input field makes the reply unusable. A citations delta on a null list starts a new list.
- **`raw`** is rebuilt from the deltas. Unknown message-level string fields are concatenated, and other unknown fields keep the last value. A null delta field never overwrites an accumulated value.
- An exchange has one logical duration. Components receive the assembled reply as a single Completion.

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
