"""Address and Prompt conventions shared by the room and echo."""

import re
from fractions import Fraction

import awere_sdk as sdk

from .external import awere_ai_messages_envelope_v1_0 as envelope
from .external import awere_ai_messages_prompt_v1_0 as prompt

NAME = r"[A-Za-z0-9][A-Za-z0-9._-]*"
HEADER = re.compile(
    rf"\[(?:#{NAME}|@{NAME}(?:\+{NAME})*)/[1-9][0-9]* · {NAME} → "
    rf"(?:#{NAME}|@{NAME}(?:,@{NAME})*) · t=[0-9./]+\]"
)
TOOLS = ("send", "pass", "leave")
TOOL_CHOICES = {
    "auto": prompt.ToolChoiceAuto,
    "none": prompt.ToolChoiceNone,
    "required": prompt.ToolChoiceRequired,
}


def tool_choice(value):
    if isinstance(value, str) and value in TOOL_CHOICES:
        return TOOL_CHOICES[value]()
    if isinstance(value, dict):
        if value.keys() == {"mode"}:
            return tool_choice(value["mode"]) if isinstance(value["mode"], str) else None
        if (value.keys() == {"mode", "name"} and value["mode"] == "tool"
                and value["name"] in TOOLS):
            return prompt.ToolChoiceTool(name=value["name"])
    return None


def channel_address(channel):
    return f"#{channel}"


def direct_address(members):
    return ",".join(f"@{name}" for name in members)


def parse_address(value, channels, members):
    if not isinstance(value, str):
        return None
    value = value.strip()
    try:
        if value.startswith("#") or value in channels:
            channel = value.removeprefix("#")
            if re.fullmatch(NAME, channel) and channel in channels:
                return envelope.AddressChannel(channel=channel)
        else:
            names = [name.strip() for name in value.split(",")] if value.startswith("@") else [f"@{value}"]
            if all(name.startswith("@") and re.fullmatch(NAME, name[1:]) and name[1:] in members
                   for name in names):
                return envelope.AddressDirect(members=sorted({name[1:] for name in names}))
    except sdk.SchemaError:
        return None
    return None


def display_address(to):
    if isinstance(to, envelope.AddressChannel):
        return channel_address(to.channel)
    return direct_address(to.members)


def definitions(channels, direct_to, config):
    addresses = ", ".join([channel_address(name) for name in channels]
                          + [direct_address([name]) for name in direct_to])
    description = f"You can send to {addresses}." if addresses else "There are no allowed addresses for this member."
    if direct_to:
        description += " Join direct recipients with commas, for example @bob,@carol."
    properties = {
        "to": {"type": "string", "description": description},
        "text": {"type": "string", "description": f"Post text, up to {config.max_text} characters."},
    }
    if config.data_schema is not sdk.ABSENT:
        properties["data"] = config.data_schema
    empty = {"type": "object", "properties": {}}
    return [
        prompt.ToolDefinition(
            name="send", description="Post to a channel or direct conversation.",
            input_schema={"type": "object", "properties": properties,
                          "required": ["to", "text"]},
        ),
        prompt.ToolDefinition(name="pass", description="Take a turn without posting.", input_schema=empty),
        prompt.ToolDefinition(name="leave", description="Leave the room after this turn.",
                              input_schema=dict(empty)),
    ]


def display_time(value):
    time = Fraction(value)
    denominator = time.denominator
    if denominator == 1:
        return str(time.numerator)
    twos = fives = 0
    while denominator % 2 == 0:
        twos += 1
        denominator //= 2
    while denominator % 5 == 0:
        fives += 1
        denominator //= 5
    if denominator != 1:
        return str(time)
    places = max(twos, fives)
    scaled = time.numerator * (10 ** places // time.denominator)
    digits = str(scaled).zfill(places + 1)
    return f"{digits[:-places]}.{digits[-places:]}"
