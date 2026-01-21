"""Lightweight configuration (no external dependency).

Reads environment variables once and exposes a simple Settings object.
"""

from __future__ import annotations
import os
from dataclasses import dataclass
from functools import lru_cache


def _get_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _get_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    tts_engine: str
    orpheus_model: str
    llm_provider: str
    llm_model: str
    no_think: bool
    max_audio_queue: int
    max_history_messages: int
    outgoing_queue_max: int
    tts_final_timeout: float


@lru_cache
def get_settings() -> Settings:
    return Settings(
        tts_engine=os.getenv("TTS_ENGINE", "orpheus"),
        # tts_engine=os.getenv("TTS_ENGINE", "kyutai"),
        # tts_engine="kokoro",
        orpheus_model=os.getenv(
            "ORPHEUS_MODEL",
            "orpheus-3b-0.1-ft-Q8_0-GGUF/orpheus-3b-0.1-ft-q8_0.gguf",
        ),
        llm_provider=os.getenv("LLM_PROVIDER", "ollama"),
        llm_model=os.getenv("LLM_MODEL", "qwen2.5:7b"),
        no_think=_get_bool("NO_THINK", False),
        max_audio_queue=_get_int("MAX_AUDIO_QUEUE_SIZE", 50),
        max_history_messages=_get_int("MAX_HISTORY_MESSAGES", 50),
        outgoing_queue_max=_get_int("OUTGOING_QUEUE_MAX", 500),
        tts_final_timeout=_get_float("TTS_FINAL_TIMEOUT", 1.0),
    )


__all__ = ["Settings", "get_settings"]
