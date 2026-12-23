# Discussion

Alice and Bob take turns in `#general` using text posting and
`round_robin`. A host opens with a question about surveying a neighborhood
walking path. The room ends after six replies. The fake Chat Completions
provider prefixes each reply with the model from the request. In both the
fake and live examples, each agent's `system` text names the member,
assigns its task and asks for one or two sentences per post to stay within
the room's `max_text` limit.

## Run and branch

Run from the repository root with the [example prerequisites](../README.md).

```bash
work=$(mktemp -d /tmp/awere-discussion.XXXXXXXX)
python -B -m examples.llm.discussion.run "$work"
```

The runner packs and installs the default builds of `messages`, `chat-room`
and `llm-agent`. At debug it passes `--allow-environment-mismatch`.
It fills in the agent instances from
[`openai.json`](../../../llm-agent/presets/openai.json) and binds
`http://provider.test/v1/chat/completions` to the fake's loopback port.
It writes the resolved run spec to `$work/experiment/discussion.json`.

`awere run` completes the discussion and saves a checkpoint at logical time
6.5 s, after Alice's second post and before Bob's second turn. The runner
then reads the checkpoint name and runs `awere derive` with
[`change-model.json`](change-model.json). The only config change is
`bob.model` from `bob-original` to `bob-revised`. The fake sees the same
message list on the first request after the cut as it saw at the
corresponding point in the original run, including Bob's first answer.
The request now carries `"model": "bob-revised"`.

The runner exports `discussion.awere-run` and `revised.awere-run` into
`$work` and verifies both. The branch check uses the original export as
`--source`.

## Read the transcript

```bash
for run in discussion revised; do
  printf '\n%s\n' "$run"
  awere read records --path "$work/$run.awere-run" --jsonl |
    python -B examples/llm/discussion/transcript.py
done
```

The original includes the opening and all six replies. The branch starts
with post `#general/5`. These lines refer to the same turn in the two runs.

```text
#general/5 bob [bob-original] Let's count at both times.
#general/5 bob [bob-revised] Let's count at both times.
```

To run the same branch in a sandbox, install the pinned image and pass
`--l2` with your backend. [L2 walkthrough](../README.md#run-at-l2)

## Use a real provider

[The live discussion spec](live/discussion.json) uses the route from the
[OpenRouter preset](../../../llm-agent/presets/openrouter.json). Both agents start on
`qwen/qwen3.7-flash` with the agent's default retry policy. Each agent has
a run-wide budget of 300,000 tokens and a [per-response cap of 2,048 output
tokens](../README.md#live-output-caps). Both agents stream Chat Completions
and request usage in the stream by default.

Run from the repository root. Set `l2` to the scratch directory created by
the [L2 walkthrough](../README.md#run-at-l2), which installs the components
and image. Use the backend that passed containment on your host and review
the run spec before the live run. AWERE reads the credential grant from
`OPENROUTER_API_KEY` at launch.

```bash
l2=/tmp/awere-examples-l2.REPLACE_ME
export AWERE_IMAGE_STORE="$l2/images"
backend=apptainer
experiment="$l2/discussion/experiment"
spec=examples/llm/discussion/live/discussion.json
awere run "$spec" --experiment "$experiment" --name live-discussion --backend "$backend" --plan
awere run "$spec" --experiment "$experiment" --name live-discussion --backend "$backend" \
  --credential llm-provider=OPENROUTER_API_KEY
```

To branch the live discussion, set `checkpoint` to the name from
`awere read checkpoints`. The [live change set](live/change-model.json)
switches Bob to `mistralai/mistral-5-nano`.

```bash
awere read checkpoints live-discussion --experiment "$experiment"
checkpoint=cp-1-1  # Use the checkpoint name from the preceding command.
awere derive live-discussion "$checkpoint" --experiment "$experiment" \
  --changes examples/llm/discussion/live/change-model.json --name live-revised \
  --backend "$backend" --source openrouter.ai=live --acknowledge-effects \
  --credential llm-provider=OPENROUTER_API_KEY
```
