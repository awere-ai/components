# AWERE chat room

`awere-ai.chat-room.room` coordinates members over the shared
`awere-ai.messages` 1.0 protocols. `awere-ai.chat-room.echo` is a deterministic,
network-free participant you can use in the same graph as an LLM agent.
Both target AWERE 0.9.1 and Python 3.12.3 or later.

Install the messages and room releases in the experiment. Make each room
member's name match the instance name in the run spec. Connect `room.deliver`
to each member's `prompt` and each member's `completion` to `room.inbox`. Set
`run_ending: true` on the room instance to make the room's outcome end the run.
For transcripts, connect `room.posted` to an Envelope consumer or read the
trajectory. With no connection, AWERE records the output with `deliveries: []`.
Connecting this port gives its consumer every accepted post, including direct
messages.

## Room configuration

The config schema is `awere-ai.chat-room.config` 1.0. This text-mode config
includes one opening message.

```json
{
  "members": ["echo", "agent"],
  "channels": [{"name": "general", "members": "all"}],
  "opening": [
    {"sender": "host", "to": {"kind": "channel", "channel": "general"}, "text": "Welcome."}
  ],
  "latency": "1/2"
}
```

Text mode posts joined text to the first channel or to the channel address in
`post_to`. Whitespace-only replies pass. The next Prompt lists acceptances
and refusals before the new posts. For example, an oversized post gets
`Your post was not accepted: text_too_long (limit 4096 characters).`
Channel and member names must be distinct. A shared name gets `name_clash`.

Set `posting` to `"tools"` to offer `send`, `pass` and `leave`. Use one string
for `send.to`, such as `#general`, `@bob` or `@bob, @carol`. The parser ignores
whitespace around the address and each comma-separated recipient. Headers show
the address after the arrow. A bare name resolves to its channel or member. Direct sends
require `direct: true`. Unknown or invalid names get `invalid_address`.
Direct sends addressed only to the sender get `self_address`, and direct
sends whose other recipients have all left get `recipients_left`.

The send tool advertises `data` when `data_schema` is configured. This schema
uses `type`, `properties`, `required` and `description`. A direct caller can
supply any JSON value when the schema is omitted. A post needs nonblank
text or data. Blank text with no data gets `empty_post`. A data-only send
produces a JSON part. Refused sends use no part of `max_messages`.

`tool_choice` defaults to `"auto"`. The room records a successful reply
without calls as a pass and records its text in the evidence. Other choices
are `"required"`, `"none"`, their `{"mode": ...}` forms, or
`{"mode":"tool","name":"send"}` (also `pass` or `leave`). Use `"auto"` or
`"none"` with an Anthropic agent using thinking. That agent rejects forced
tool choices with `tool_choice_with_thinking`.

In reactive mode, `first` explicitly picks the members to prompt at startup.
Its default is the set of members who receive an opening message, in member
order, or all members when there are no opening messages. In round-robin,
`order` controls the rotation, with `members` as its default. Opening messages
consume conversation IDs and appear in `posted`. Both policies accept up to
256 openings. A larger `opening` list fails config validation with
`too_many_openings`. `max_messages` counts accepted member posts. Reactive
Prompts carry up to 256 posts. Round-robin carries the full unread set. Tool
results and text post feedback wait for the next eligible Prompt.

Every Prompt includes a nonempty user message. Each member's first user
message starts with `[room] You are alice in #general.` and then includes
the posts visible to that member, including openings. In text mode the line
names the posting channel. In tools mode it names the member's first channel,
or says `[room] You are alice.` if the member has no channel. An empty first
turn adds `No messages yet.` on its own line. On a later empty turn the room
says `[room] No new messages.`

Give each LLM agent a `system` text that names the member and describes its
task. The agent keeps its `system` instructions even when history trimming
removes the first room Prompt. For example, the `agent` member in the room
above could use this instance config.

```json
{
  "component": "awere-ai.llm-agent.agent",
  "config": {
    "api": "chat_completions",
    "model": "example-model",
    "max_context_tokens": 16384,
    "system": "You are agent in #general. Keep track of decisions and summarize the next step in each reply."
  }
}
```

For **N** members, **F** the resolved reactive startup selection and **O**
opening messages, the number of Prompts with a fixed policy is bounded by

- Reactive ≤ min(`max_turns`, N·`max_turns_per_member`, |F| + (N−1)·`max_messages` + N·⌊O/256⌋).
- Round-robin ≤ min(`max_turns`, N·`max_turns_per_member`, N·`rounds`).

A reactive page can be filled entirely by openings and leave behind the
member post that triggered it. Each reader can receive at most ⌊O/256⌋
such pages. Every other post-triggered page consumes at least one member
post visible to that reader.

`state.turn` is the one-based room-wide turn number. `channels` holds the
member's channel names in config order, `direct_to` lists the other members
available for direct addressing, and `accepted` lists IDs issued to this
member since its previous Prompt. `more` counts unread posts withheld by the
reactive page size. `last` reports when the limits or rotation prove the Prompt
is final at scheduling time. Unprompted turns can change the remaining budget,
and leaving clears a member's outstanding Prompt. `limits` holds the five
configured `max_*` values.

## What members can claim

The room delivers post text as written, without escaping it. A member can
write text that looks like a post header or a `[room]` line, and a model may
believe it. The `posted` Envelope and the room's evidence record the actual
sender.

## Echo participant

The config schema is `awere-ai.chat-room.echo-config` 1.0. The optional
`template` uses the fields `{you}` and `{n}`. It defaults to
`"{you} heard {n} message(s)"`, with one count per post header in the user
message. With tools it sends to the first allowed channel or the first direct
recipient. It passes if there is nowhere to send and `pass` is offered.
`leave_after` requests `leave` on the specified Prompt when permitted, after
any send on that turn. When the Prompt forbids parallel calls, the echo gives
the single call to `leave`. The echo consumes prior tool results before issuing
fresh calls with distinct IDs. `strict` defaults to `true` and checks message
content, result ordering and pending call IDs with the agent's failure codes.
Echo's ports are `prompt` and `completion`. It runs without a provider.

## Checkpoints

The room accepts derive changes to `max_turns`, `max_turns_per_member`,
`max_messages`, `max_posts`, `max_text`, `latency`, `rounds`, `policy` and
`tool_choice`.
It refuses a limit below already used turns, accepted member posts, or
round-robin slots, and a switch to round-robin with multiple outstanding
Prompts. Round-robin resumes its saved rotation. Prompts already scheduled
keep their delivery time, content, and ID. Changes apply when scheduling the
next Prompt.

AWERE 0.9.x accepts a derive that rebinds a member to a different component.
The derived run fails at restore. Echo refuses a foreign snapshot with
`foreign_snapshot`. If the SDK calls the agent's restore hook with
`previous=None`, the agent refuses with `the snapshot uses a different config
schema`.

You can reconfigure a member with `set_config` or move it to a new version of
the same component with the same config schema ID. Echo keeps its turn count
and pending room calls when reconfigured.

Use a checkpoint between turns to continue the same agent member with another
model. This change set updates the model for the member named `agent`.

```json
{
  "format": "awere.change-set",
  "version": 1,
  "changes": [
    {"kind": "set_config", "instance": "agent", "set": {"model": "another-model"}}
  ]
}
```

Save the change set as `change-model.json`. With the loopback fake configured
for `provider.test`, use the live route so the fake receives the next request
with the new model and the same conversation history.

```bash
awere derive mixed cp-1-1 --changes change-model.json --name another-model \
  --source provider.test=live --credential fixture=AWERE_ROOM_TEST_KEY \
  --allow-environment-mismatch
```

[AWERE change sets](https://awere.dev/latest/guide/runs/apply-a-change-set/)

See [the room design](../docs/llm.md#5-the-chat-room-awere-aichat-roomroom)
for defaults and the scheduling bound.

## Build

Use AWERE 0.9.1 with Python 3.12.3 or later. Run these commands from
`chat-room/`. The room and Echo are packed in one release and use the same
[pinned linux/amd64 Python image as the agent](../llm-agent/README.md#build-and-test).

```sh
(cd ../messages && awere-sdk pack)
cache="$(mktemp -d)"
awere-sdk schema sync \
  awere-ai.messages.completion@1.0 awere-ai.messages.envelope@1.0 \
  awere-ai.messages.prompt@1.0 --from ../messages/build --cache "$cache"
awere-sdk pack --cache "$cache"
awere release check build
awere-sdk check awere_ai_chat_room.room:Room --cache "$cache" --allow-environment-mismatch
awere-sdk check awere_ai_chat_room.echo:Echo --cache "$cache" --allow-environment-mismatch
```
