# AWERE LLM examples

| Example | What it shows |
| --- | --- |
| [Discussion](discussion/README.md) | Alice and Bob alternate in a text room. A checkpoint branch changes Bob's model and keeps his conversation. |
| [Tool and image](tool-image/README.md) | A one-shot task calls an attached chart tool through the agent. Compare the image on the Chat Completions and Messages wires and in the exports. |

Run these commands from the repository root with Python 3.12.3 or later and
`awere`, `awere-sdk` and `awere-verify` 0.9.1 on `PATH`. The examples pack the
SDK projects into scratch directories, use ephemeral HTTP servers bound to
`127.0.0.1`, and verify every run export. The providers use no credentials.
The default runs use debug isolation and have no sandbox.

## Slow tests

The tests run the loopback walkthroughs at debug and validate the live specs.
Run them on Linux x86-64 with Landlock ABI 4 or newer, pytest in the AWERE
environment, and the same CPython and static BusyBox as the image recipe
below. Spec validation uses a local image and runs without Apptainer or
provider requests.

```bash
test_scratch=$(mktemp -d /tmp/awere-example-tests.XXXXXXXX)
PYTHONDONTWRITEBYTECODE=1 python -B -m pytest examples/llm -m slow \
  -p no:cacheprovider --basetemp "$test_scratch/pytest"
```

## Live output caps

The live specs set `max_output_tokens` to 2,048 per response. Haiku 5.5
thinks by default when the request omits `thinking`, and those tokens count
toward the cap. A cap of 1,024 can end with `length` before the model
produces an answer. Other reasoning models can also exhaust the output cap
while thinking. Each example lists its run-wide token budget separately.

## Run at L2

The full L2 walkthrough, including the containment check and sandboxed
runs, is outside the automated tests.

Use the same AWERE environment on a Linux x86-64 host with Apptainer or
Bubblewrap, a local static BusyBox, and relocatable CPython. A uv-managed
python-build-standalone or a CPython with no shared `libpython` dependency
works. The mediator needs Landlock ABI 4 or newer. Set up scratch space and
run the containment check for your backend.

```bash
l2=$(mktemp -d /tmp/awere-examples-l2.XXXXXXXX)
export XDG_CACHE_HOME="$l2/cache" AWERE_IMAGE_STORE="$l2/images"
export APPTAINER_CACHEDIR="$l2/apptainer-cache" APPTAINER_TMPDIR="$l2"
export TMPDIR="$l2"
```

For Apptainer, the default backend, run

```bash
backend=apptainer
awere containment check --backend apptainer
```

For Bubblewrap, run

```bash
backend=bubblewrap
awere containment check --backend bubblewrap
```

Build and import an OCI image from the active Python installation. The
builder uses the standard library and `ldd` to collect the interpreter,
standard library and linked libraries needed by the examples.

```bash
image=$(python -B examples/llm/build_image.py "$l2" --busybox "$(command -v busybox)")
awere install "$l2/image-layout"
awere list images

python -B -m examples.llm.discussion.run "$l2/discussion" --image "$image" --backend "$backend"
python -B -m examples.llm.tool-image.run "$l2/chat-completions" \
  --api chat_completions --image "$image" --backend "$backend"
python -B -m examples.llm.tool-image.run "$l2/anthropic-messages" \
  --api anthropic_messages --image "$image" --backend "$backend"
```

An already installed local Python image works too. Set `AWERE_IMAGE_STORE`
to its store and pass its manifest digest as `--image`. The runners pack
the components with that digest and use the selected backend for every L2
attempt. `--backend` defaults to `apptainer`.
[Containment checks](https://awere.dev/latest/guide/sandbox/containment/) ·
[Offline images](https://awere.dev/latest/guide/sandbox/images/) ·
[Sandbox tutorial](https://awere.dev/latest/tutorial/run-in-a-sandbox/)
