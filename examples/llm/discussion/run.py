"""Run the text room, then branch at a checkpoint and change Bob's model."""

import argparse
import json
from pathlib import Path

from examples.llm.support import HOST, Experiment, add_run_arguments, loopback, write_json

from .fake_provider import provider
from .transcript import posts

HERE = Path(__file__).resolve().parent
SYSTEM = {
    "alice": "You are alice in #general. Propose a plan to survey the neighborhood walking path. "
             "Write one or two sentences per post.",
    "bob": "You are bob in #general. Review Alice's plan to survey the neighborhood walking path "
           "and suggest improvements. Write one or two sentences per post.",
}


def run(work, image=None, backend="apptainer", *, l2=False):
    experiment = Experiment(work, "chat-room", "llm-agent", l2=l2, image=image, backend=backend)
    spec = json.loads((HERE / "discussion.json").read_text())
    spec["options"]["isolation"] = experiment.isolation
    with provider() as (port, requests):
        spec["network"], agents = loopback("openai", port, "alice-original", "bob-original")
        for name, agent in zip(SYSTEM, agents, strict=True):
            agent["config"]["system"] = SYSTEM[name]
            spec["instances"][name] = agent
        definition = write_json(experiment.directory / "discussion.json", spec)
        experiment.execute("run", definition)
        checkpoint = experiment.checkpoint("discussion")
        source = experiment.export("discussion")
        experiment.execute("derive", "discussion", checkpoint, "--changes", HERE / "change-model.json",
                           "--name", "revised", "--source", f"{HOST}=live")
        experiment.export("revised", source=source)

    assert [request["model"] for request in requests] == [
        "alice-original", "bob-original", "alice-original", "bob-original",
        "alice-original", "bob-original", "bob-revised", "alice-original", "bob-revised",
    ]
    for request in requests:
        name = request["model"].split("-", 1)[0]
        assert request["messages"][0] == {"role": "system", "content": SYSTEM[name]}
    original_bob, derived_bob = requests[3], requests[6]
    assert original_bob["messages"] == derived_bob["messages"]
    assert any(msg["role"] == "assistant" and "[bob-original]" in msg["content"]
               for msg in derived_bob["messages"])
    original = list(posts(experiment.rows("records", "discussion")))
    revised = list(posts(experiment.rows("records", "revised")))
    assert [post["id"] for post in original] == [f"#general/{i}" for i in range(1, 8)]
    assert [post["id"] for post in revised] == [f"#general/{i}" for i in range(5, 8)]
    assert [post["sender"] for post in original] == ["host", "alice", "bob", "alice", "bob", "alice", "bob"]
    assert [post["sender"] for post in revised] == ["bob", "alice", "bob"]
    assert revised[0]["content"][0]["text"].startswith("[bob-revised]")
    print("Bob's next request kept the same messages and used bob-revised.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_arguments(parser)
    args = parser.parse_args()
    run(args.work, args.image, backend=args.backend, l2=args.l2)
