"""One scripted Chat Completions provider for both room members."""

from examples.llm.support import chat_reply, serve

REPLIES = (
    "Let's compare morning and evening walks.",
    "Mornings are quieter.",
    "We should count how many people use the path.",
    "Let's count at both times.",
    "We can start with one week.",
    "I'll write up the plan.",
)


def reply(request):
    turn = sum(message["role"] == "assistant" for message in request["messages"])
    model = request["model"]
    member = model.split("-")[0]
    line = REPLIES[2 * turn + (member == "bob")]
    return chat_reply(model, {"content": f"[{model}] {line}"})


def provider():
    return serve("/v1/chat/completions", reply)
