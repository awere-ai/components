# AWERE LLM message schemas

`awere-ai.messages` is a schemas-only AWERE 0.9 release. It defines neutral
conversation messages, the Prompt/Completion interface, tools, and addressed
envelopes. Each schema is versioned independently.

| Schema ID | Root type | Version |
|---|---|---|
| `awere-ai.messages.message` | `Message` | 1.0 |
| `awere-ai.messages.prompt` | `Prompt` | 1.0 |
| `awere-ai.messages.completion` | `Completion` | 1.0 |
| `awere-ai.messages.tool` | `ToolDefinition` | 1.0 |
| `awere-ai.messages.tool-call` | `ToolCall` | 1.0 |
| `awere-ai.messages.tool-result` | `ToolResult` | 1.0 |
| `awere-ai.messages.envelope` | `Envelope` | 1.0 |

## Build

Use AWERE 0.9.1 with Python 3.12.3 or later. Run from `messages/`.

```sh
awere-sdk pack
```

## Use in another project

Run schema sync from the consuming SDK project. Replace `<release dir>` with
the directory of the packed release, such as `../messages/build`.

```sh
awere-sdk schema sync awere-ai.messages.prompt@1.0 --from "<release dir>"
```

In a consuming package named `demo`, build a Prompt with the classes generated
together in the Prompt binding.

```python
from demo.external.awere_ai_messages_prompt_v1_0 import Message, PartText, Prompt

prompt = Prompt(
    id="p1",
    messages=[Message(role="user", content=[PartText(text="Weather in Paris?")])],
)
```

## Compatibility

- **Upgrade receivers first.** For the same schema ID and major version, a
  receiver needs the sender's minor version or a newer compatible minor.
  AWERE 0.9 refuses unknown fields.
- **Embedded copies move together.** Each document embeds the types it uses.
  A new minor of `Part` requires new minors of `Message`, `Prompt`,
  `Completion`, `ToolResult`, and `Envelope`.

## Objects

Images, audio, and files use `awere_sdk.Object`. AWERE sends references with
the digest, size, and media type, and stores the object bytes once per run.
The reference counts toward the 16 MiB frame limit with the other message fields.
The object bytes travel outside the frame.

AWERE 0.9 matches object media types exactly. For a file whose media type is
outside the allowed set, use `application/octet-stream` for the object and
put the original media type in the file part's `media_type` field.

## What the schema accepts, and what it leaves to consumers

In AWERE 0.9, every constraint of a 1.0 schema is final: a minor version may
add optional fields, enum values and union variants, nothing else. The schemas
therefore accept whatever any provider or tool may use. The agent or room that
receives a value refuses what it can't carry.

- Media types: ten image types (avif, bmp, gif, heic, heif, jpeg, png,
  svg+xml, tiff, webp) and twelve audio spellings (the IANA names aac, flac,
  mp4, mpeg and ogg, plus aiff, mp3, wav, wave, webm, x-aiff and x-wav).
- Tool names: 1 to 128 of `A–Z a–z 0–9 _ . -` (the MCP rule). Wire formats
  with a narrower rule check it themselves.
- Links: any absolute URI. Which schemes a consumer follows is its own policy.
- Names (members, channels, senders): a letter or digit, then letters,
  digits, `.`, `_` or `-`, with no length limit. Every AWERE instance name and
  dynamic instance id matches.
- Envelope `time` is logical seconds as AWERE writes a duration: `n` or
  `n/d`.
- There are no limits on counts or text lengths. AWERE's frame limit (16 MiB
  per value, objects excluded) bounds every value.

These rules can't be expressed in the schema. Every consumer must check them:

- A `tool_call` part has exactly one of `arguments` and `invalid_arguments`.
- `reasoning`, `refusal` and `tool_call` parts appear only in assistant
  messages, and `tool_result` parts only in tool messages.
- A `tool_result` holds no `tool_call`, `tool_result` or `reasoning` part.
  Tool results don't nest.

## MCP mapping

- `ToolDefinition` maps to MCP `Tool`. Its `input_schema`,
  `output_schema`, `title`, and `annotations` map one to one to
  `inputSchema`, `outputSchema`, `title`, and `annotations`.
- `ToolResult` maps to MCP `CallToolResult`. Text, image, and audio content
  map to parts of the same kinds. A `resource_link` maps to a `link` part and
  an embedded resource maps to a `file` part. `structuredContent` maps to
  `structured`, and `isError` maps to `is_error`.

## For maintainers

The Python class and alias names become the type names in the schema documents.
A later minor version must keep every existing name; AWERE compares documents
by type name. In AWERE 0.9, two versions of one schema can't be declared in the
same module: put the new version in a submodule with the same class names and
import it into `schemas.py` under another name.

Licensed under [Apache-2.0](../LICENSE).
