"""Conformance scenarios for the room and the echo participant."""

import awere_sdk as sdk

from awere_ai_chat_room.echo import Echo
from awere_ai_chat_room.external.awere_ai_messages_completion_v1_0 import Completion, Message
from awere_ai_chat_room.external.awere_ai_messages_envelope_v1_0 import AddressChannel
from awere_ai_chat_room.external import awere_ai_messages_prompt_v1_0 as prompt
from awere_ai_chat_room.room import Room
from awere_ai_chat_room.schemas import Channel, Config, EchoConfig, Opening

room = sdk.Scenario(
    Room, config=Config(
        members=["echo"], channels=[Channel(name="general", members="all")],
        opening=[Opening(sender="host", to=AddressChannel(channel="general"), text="Hello.")],
        latency="1/2",
    ),
    end=2, deterministic=True, receivers=["echo"],
    injections=[sdk.inject(Room.inbox, Completion(
        message=Message(role="assistant", content=[]), finish="stop",
    ), at=1)],
)

echo = sdk.Scenario(
    Echo, config=EchoConfig(), end=2, deterministic=True,
    injections=[sdk.inject(Echo.prompt, prompt.Prompt(
        id="p1", messages=[prompt.Message(role="user", content=[prompt.PartText(text="Hello.")])],
    ), at=1)],
)
