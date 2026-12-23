"""Send one prompt and record its terminal answer."""

import awere_sdk as sdk

from .external.awere_ai_messages_completion_v1_0 import Completion, PartText
from .external.awere_ai_messages_prompt_v1_0 import Message, PartText as PromptText, Prompt
from .schemas import Config


class Task(sdk.Component[Config, None]):
    deterministic = True
    lookahead = "0"

    start = sdk.Timer()
    prompt = sdk.Out(Prompt)
    completion = sdk.In(Completion)

    def initialize(self, ctx, config):
        ctx.set_timer(self.start, after="1")
        return None

    @start.handler
    def ask(self, ctx, event):
        ctx.emit(self.prompt, Prompt(id="chart-task", messages=[
            Message(role="user", content=[
                PromptText(text="Make a bar chart of these numbers and describe it: 3, 7, 5."),
            ]),
        ]))

    @completion.handler
    def record(self, ctx, incoming):
        completion = incoming.value
        ctx.evidence({
            "prompt_id": completion.prompt_id,
            "model": completion.model,
            "finish": completion.finish,
            "text": [part.text for part in completion.message.content if isinstance(part, PartText)],
        })
        ctx.end("completed")
