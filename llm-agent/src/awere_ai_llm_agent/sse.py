"""Read complete server-sent events from a recorded exchange."""

import re
from collections.abc import Iterator


class StreamError(ValueError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def events(body: bytes) -> Iterator[tuple[str, str]]:
    event = "message"
    data = []
    for line in re.split(r"\r\n|\n|\r", body.decode("utf-8-sig")):
        if not line:
            if data:
                yield event, "\n".join(data)
            event, data = "message", []
            continue
        field, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if field == "event":
            event = value
        elif field == "data":
            data.append(value)
