# Tool and image

A one-shot [task component](components/task/) asks the agent, “Make a bar
chart of these numbers and describe it: 3, 7, 5.” The fake provider asks for
`chart`, an [attached tool component](components/chart/). The tool draws a
72 × 48 RGB PNG with `struct` and `zlib`. The task receives the Completion,
records its answer as evidence, and ends the run. The full Completion is
also in the journal.

## Run both wire formats

Run from the repository root with the [example prerequisites](../README.md).

```bash
chart_work=$(mktemp -d /tmp/awere-tool-image.XXXXXXXX)
python -B -m examples.llm.tool-image.run "$chart_work/chat-completions" --api chat_completions
python -B -m examples.llm.tool-image.run "$chart_work/anthropic-messages" --api anthropic_messages
```

Each command packs and installs the default builds and generates the two
example projects' Python bindings from the `messages` release. At debug the
runner passes `--allow-environment-mismatch`. It points
the [OpenAI](../../../llm-agent/presets/openai.json) or
[Anthropic](../../../llm-agent/presets/anthropic.json) preset at a fake HTTP
provider bound to loopback. The first request leads to one `chart` call.
The second request carries its result and the provider answers that the
middle bar is tallest.

The runner checks the actual second request against the wire conversions for
[Chat Completions](../../../docs/llm.md#chat-completions-wire-conversion) and
[Anthropic Messages](../../../docs/llm.md#anthropic-wire-conversion).

| API | Tool pairing and image |
| --- | --- |
| Chat Completions | The assistant tool call and text result match by `tool_call_id`. The next user message contains an `image_url` part with a PNG data URL. |
| Anthropic Messages | The assistant `tool_use` and the next user message's `tool_result` match by `tool_use_id`. The PNG is a base64 `image` block inside that result. |

Each workflow runs a text-only control with the same tool text and no PNG.
It restores the original image run twice from its 0.5 s checkpoint, before
the task timer fires. Every attempt runs the tool and sends the PNG again.
The runner verifies `image.awere-run`, `text.awere-run`,
`image-attempt-2.awere-run` and `image-attempt-3.awere-run` as it writes
them. The final image export contains all three attempts.

## Read the evidence

Read the task's answer from the verified export.

```bash
awere read evidence --path "$chart_work/chat-completions/image.awere-run" \
  --instance task --jsonl
```

## Export sizes

The runner prints the ZIP file size and uncompressed bytes in the journal
streams and object members. The ZIP also carries metadata and compresses
members, so the columns need not sum to the export size. Other objects
include network bodies and snapshots. Each provider sees the base64
image on the wire, and its final reply also differs from the text-only
control. The object delta therefore includes more than the PNG itself.

Sample measurements in bytes. ZIP sizes can vary with run metadata.

| Isolation | API | Result | Export | Journal | Objects |
| --- | --- | --- | ---: | ---: | ---: |
| debug | Chat Completions | Image | 30,834 | 25,857 | 15,012 |
| debug | Chat Completions | Text | 29,867 | 25,354 | 14,405 |
| debug | Chat Completions | Image minus text | 967 | 503 | 607 |
| debug | Anthropic Messages | Image | 30,902 | 25,965 | 14,990 |
| debug | Anthropic Messages | Text | 29,924 | 25,462 | 14,422 |
| debug | Anthropic Messages | Image minus text | 978 | 503 | 568 |
| L2 | Chat Completions | Image | 31,136 | 26,922 | 15,003 |
| L2 | Chat Completions | Text | 30,189 | 26,419 | 14,396 |
| L2 | Chat Completions | Image minus text | 947 | 503 | 607 |
| L2 | Anthropic Messages | Image | 31,211 | 27,030 | 14,981 |
| L2 | Anthropic Messages | Text | 30,284 | 26,527 | 14,413 |
| L2 | Anthropic Messages | Image minus text | 927 | 503 | 568 |

The final export for each API holds one 182-byte PNG member by digest,
despite sending the same bytes in three attempts. The base64 image also
appears in one recorded request body, which is deduplicated across attempts.
To run the same checks in a sandbox, install the pinned image and pass
`--l2` with your backend. [L2 walkthrough](../README.md#run-at-l2)

## Use a real provider

Use the supplied live spec for the chosen API. Each applies the agent's
default retry policy and [caps each response at 2,048 output tokens](../README.md#live-output-caps).
Both specs stream provider replies. Chat Completions requests usage in the
stream by default.
The spec replaces the agent's entire loopback `network_bindings` map
with the binding shown below.

| API and spec | `network_bindings` | Default model | Run-wide token budget | Credential environment variable |
| --- | --- | --- | ---: | --- |
| [Chat Completions](live/chat-completions.json) | `{"provider": "openrouter.ai"}` | `qwen/qwen3.7-flash` | 300,000 | `OPENROUTER_API_KEY` |
| [Anthropic Messages](live/anthropic-messages.json) | `{"provider_key": "api.anthropic.com"}` | `claude-haiku-5-5` | 120,000 | `ANTHROPIC_API_KEY` |

Run from the repository root. Set `l2` to the scratch directory created by
the [L2 walkthrough](../README.md#run-at-l2), which installs the components
and image. Use the backend that passed containment on your host. For
Messages, set `api=anthropic-messages` and `key_var=ANTHROPIC_API_KEY` in
the block below. Validate the spec before the live run. AWERE reads the
credential grant from the environment variable named by `key_var` at launch.

```bash
l2=/tmp/awere-examples-l2.REPLACE_ME
export AWERE_IMAGE_STORE="$l2/images"
backend=apptainer
api=chat-completions
key_var=OPENROUTER_API_KEY
experiment="$l2/$api/experiment"
spec="examples/llm/tool-image/live/$api.json"
awere run "$spec" --experiment "$experiment" --backend "$backend" --plan
awere run "$spec" --experiment "$experiment" --backend "$backend" \
  --credential "llm-provider=$key_var"
```
