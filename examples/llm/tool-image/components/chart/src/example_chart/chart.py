"""Draw the example's three bars in a small RGB PNG."""

import struct
import zlib

import awere_sdk as sdk

from .external.awere_ai_messages_tool_call_v1_0 import ToolCall
from .external.awere_ai_messages_tool_result_v1_0 import PartImage, PartText, ToolResult
from .schemas import Config


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def bar_chart(values):
    width, height = 72, 48
    rows = [bytearray(b"\x00" + b"\xff\xff\xff" * width) for _ in range(height)]
    for index, value in enumerate(values):
        left = 9 + index * 21
        for y in range(40 - value * 4, 40):
            rows[y][1 + left * 3:1 + (left + 12) * 3] = bytes((39, 101, 156)) * 12
    rows[40][13:205] = bytes((49, 56, 64)) * 64
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(b"".join(rows))) + chunk(b"IEND", b""))


class Chart(sdk.Component[Config, None]):
    deterministic = True
    lookahead = "0"

    call = sdk.In(ToolCall)
    result = sdk.Out(ToolResult)

    def initialize(self, ctx, config):
        return None

    @call.handler
    def draw(self, ctx, incoming):
        call = incoming.value
        values = call.arguments.get("values")
        if (not isinstance(values, list) or len(values) != 3
                or any(type(value) is not int or not 1 <= value <= 9 for value in values)):
            result = ToolResult(call_id=call.call_id, is_error=True,
                                content=[PartText(text="Give three integers from 1 to 9.")])
        else:
            parts = [PartText(text="Bar heights: " + ", ".join(map(str, values)) + ".")]
            if self.config.include_image:
                parts.append(PartImage(data=sdk.Object(bar_chart(values), "image/png"), detail="auto"))
            result = ToolResult(call_id=call.call_id, content=parts)
        ctx.emit(self.result, result, to=incoming.sender, after="1/2")
