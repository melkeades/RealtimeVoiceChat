"""Protocol constants and message type definitions for realtime voice chat server.

Defines:
- MsgType: Enum of JSON message types used over the WebSocket.
- BINARY_HEADER_SIZE: Size in bytes of the fixed binary header prepended to each audio frame.
- Audio frame binary header layout (network / big-endian):
    0-3: uint32 timestamp_ms (milliseconds since client epoch reference)
    4-7: uint32 flags bitfield (bit 0 currently: isTTSPlaying)
  Followed by raw PCM 16-bit little-endian mono audio bytes (implementation-specific length).
"""

from enum import StrEnum
from dataclasses import dataclass
import struct


class ProtocolError(Exception):
    """Base protocol error."""


class FrameTooSmallError(ProtocolError):
    pass


class FrameTooLargeError(ProtocolError):
    pass


@dataclass(frozen=True)
class AudioFrameHeader:
    timestamp_ms: int
    flags: int
    is_tts_playing: bool


class MsgType(StrEnum):
    # Outbound (server -> client)
    PARTIAL_USER = "partial_user_request"
    FINAL_USER = "final_user_request"
    PARTIAL_ASSISTANT = "partial_assistant_answer"
    FINAL_ASSISTANT = "final_assistant_answer"
    TTS_CHUNK = "tts_chunk"
    STOP_TTS = "stop_tts"
    TTS_INTERRUPTION = "tts_interruption"

    # Inbound (client -> server)
    TTS_CLIENT_START = "tts_start"
    TTS_CLIENT_STOP = "tts_stop"
    CLEAR_HISTORY = "clear_history"
    SET_SPEED = "set_speed"


BINARY_HEADER_SIZE = 8  # 4 bytes timestamp_ms + 4 bytes flags

MAX_AUDIO_FRAME_BYTES = 256 * 1024  # 256KB safety ceiling


def parse_audio_frame(raw: bytes) -> tuple[AudioFrameHeader, bytes]:
    """Parse a raw binary audio frame into header + pcm payload.

    Raises:
      FrameTooSmallError: if fewer than BINARY_HEADER_SIZE bytes.
      FrameTooLargeError: if exceeds MAX_AUDIO_FRAME_BYTES.
    """
    if len(raw) < BINARY_HEADER_SIZE:
        raise FrameTooSmallError("packet too short for header")
    if len(raw) > MAX_AUDIO_FRAME_BYTES:
        raise FrameTooLargeError("packet exceeds max size")
    timestamp_ms, flags = struct.unpack("!II", raw[:BINARY_HEADER_SIZE])
    return (
        AudioFrameHeader(timestamp_ms, flags, bool(flags & 1)),
        raw[BINARY_HEADER_SIZE:],
    )


__all__ = [
    "MsgType",
    "BINARY_HEADER_SIZE",
    "MAX_AUDIO_FRAME_BYTES",
    "ProtocolError",
    "FrameTooSmallError",
    "FrameTooLargeError",
    "AudioFrameHeader",
    "parse_audio_frame",
]
