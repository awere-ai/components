# awere-ai components

Components for [AWERE](https://awere.dev/) 0.9.1.

| Directory | Release | What it is | Design |
|---|---|---|---|
| [messages/](messages/) | `awere-ai.messages` | Shared schemas for LLM messages, the Prompt/Completion interface, tools, and addressed envelopes | [LLM design](docs/llm.md#1-schemas-in-awere-aimessages-10) |
| [llm-agent/](llm-agent/) | `awere-ai.llm-agent` | An agent that accepts a Prompt and returns a Completion. It calls Chat Completions or Anthropic Messages through the AWERE mediator, which holds the provider key | [LLM design](docs/llm.md#3-the-llm-agent-awere-aillm-agentagent) |
| [chat-room/](chat-room/) | `awere-ai.chat-room` | A room with channels, direct messages, and visibility rules for participants that accept Prompts and return Completions. It also includes an Echo participant that runs without a provider | [LLM design](docs/llm.md#5-the-chat-room-awere-aichat-roomroom) |

## Install a published release

Use AWERE 0.9.1 and download the release archives.

| Release | File | Release digest |
|---|---|---|
| `awere-ai.messages` | [`awere-ai.messages-0.1.0.tar.gz`](https://github.com/awere-ai/components/releases/download/messages-0.1.0/awere-ai.messages-0.1.0.tar.gz) | `sha256:8982cf57955d9e62ffb7ac4b4d852ba0d4a559dc63d13a5cd363d6ee0dd8c20b` |
| `awere-ai.llm-agent` | [`awere-ai.llm-agent-0.1.0.tar.gz`](https://github.com/awere-ai/components/releases/download/llm-agent-0.1.0/awere-ai.llm-agent-0.1.0.tar.gz) | `sha256:1fdf7bd7e546a280961ef19b794b40d946dde3cb5832e0dd0771fdbbf9a098d4` |
| `awere-ai.chat-room` | [`awere-ai.chat-room-0.1.0.tar.gz`](https://github.com/awere-ai/components/releases/download/chat-room-0.1.0/awere-ai.chat-room-0.1.0.tar.gz) | `sha256:b5293cdabb9c9576bfb46cfb715dcbd5320a7117f92dfa8de4bcff24070eaf05` |

Use an initialized experiment. To create one called `receiver`, run
`awere init receiver`. Unpack each download into its own directory and check
the release inside it. Repeat these commands for each file, with a different
`unpack` directory each time.

```sh
file=awere-ai.messages-0.1.0.tar.gz
unpack=unpacked/messages  # unpacked/llm-agent, unpacked/chat-room for the others
mkdir -p "$unpack"
tar -xzf "$file" -C "$unpack"
awere release check "$unpack/build"
```

Compare the digest that `awere release check` prints with the release digest
in the table. If it matches and you trust the publisher, install the checked
directory.

```sh
awere install "$unpack/build" -e receiver
```

The releases can be installed in any order. The first L2 launch fetches the
pinned Python image if it is missing from the image store. To install it
ahead of time, run

```sh
awere install docker.io/library/python:3.12-slim@sha256:c0f2c86bffc717a7b42cb53ff6022ff5f51f25f355ef496fca4b06b316e78fcd
```

With an L2 backend set up, run the installed components as packed. At
`debug`, pass `--allow-environment-mismatch` to run with the host's Python.
These steps follow AWERE's guide:
[Share a release](https://awere.dev/latest/guide/projects/pack-and-release/#share-a-release)

## Build a component

Use Python 3.12.3 or later and AWERE 0.9.1. Pack the schemas a component depends on, sync them into its SDK project, then pack the component. For the LLM releases, pack the message schemas first from the repository root.

```sh
(cd messages && awere-sdk pack)
```

- Pack the shared schemas and use them in another project with the [messages README](messages/README.md#build).
- Sync the schemas, build the agent, and configure a provider route with the [agent README](llm-agent/README.md#build-and-test).
- Sync the schemas, build the room and Echo, and configure the members with the [room README](chat-room/README.md#build).

## Examples

Run a discussion or an attached tool that returns an image with the [LLM examples](examples/llm/).

## Status

Each LLM package is version 0.1.0. All shared LLM message and component config schemas are version 1.0.

Live runs covered Anthropic Messages with `claude-haiku-5-5` and OpenRouter Chat Completions with `qwen/qwen3.7-flash` and `mistralai/mistral-5-nano` on 2026-12-22. [Live test coverage](docs/llm.md#tested-against-live-services)

## LLM components

### Things a user will meet

- **Upgrade receivers first.** AWERE 0.9.1 refuses unknown fields. For the same schema ID and major version, a receiver needs the sender's minor version or a newer one.
- **Embedded types move together.** A new minor of `Part` requires new minors of `Message`, `Prompt`, `Completion`, `ToolResult`, and `Envelope`.
- **Retries wait on the wall clock.** A replay in AWERE 0.9.1 waits again. The default waits are 2, 10, 30, and 90 seconds. A delta-seconds `Retry-After` on the failed reply replaces the wait, with a minimum of 1 second and a cap of `retry_after_cap` (120 seconds by default).
- **Retained images are resent.** The mediator records each request body. `max_images_resent` triggers replacement of older images with notes. At `0`, a usable provider reply marks the images sent in that request for replacement before the next request.
- **Routes must list the agent's application headers.** AWERE 0.9.1 drops unlisted application headers without an error. The presets list every header the agent sends for their wire format and credential placement.

## Licence

Apache-2.0, see [LICENSE](LICENSE). Test fixtures copied from third-party documentation carry their own licence notice next to them.

See [Contributing](CONTRIBUTING.md) to get started and [Security](SECURITY.md) to report a vulnerability.
