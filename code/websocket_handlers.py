"""WebSocket handler functions extracted from serverV2 for clarity."""

from __future__ import annotations
import asyncio
import json
import time
import struct
import logging
from datetime import datetime
from typing import Any
from fastapi import WebSocket, WebSocketDisconnect, FastAPI
from protocol import (
    MsgType,
    parse_audio_frame,
    ProtocolError,
    FrameTooSmallError,
    FrameTooLargeError,
)
from colors import Colors
from callbacks import TranscriptionCallbacks

logger = logging.getLogger(__name__)


def parse_json_message(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        logger.warning("🖥️⚠️ Ignoring client message with invalid JSON")
        return {}


def format_timestamp_ns(timestamp_ns: int) -> str:
    seconds = timestamp_ns // 1_000_000_000
    remainder_ns = timestamp_ns % 1_000_000_000
    dt = datetime.fromtimestamp(seconds)
    time_str = dt.strftime("%H:%M:%S")
    milliseconds = remainder_ns // 1_000_000
    return f"\n{time_str}.{milliseconds:03d}".lstrip("\n")


async def process_incoming_data(
    ws: WebSocket,
    app: FastAPI,
    incoming_chunks: asyncio.Queue,
    callbacks: TranscriptionCallbacks,
) -> None:
    try:
        while True:
            msg = await ws.receive()
            if "bytes" in msg and msg["bytes"]:
                raw = msg["bytes"]
                try:
                    header, pcm = parse_audio_frame(raw)
                except FrameTooSmallError:
                    logger.warning("🖥️⚠️ Dropping too small audio frame")
                    continue
                except FrameTooLargeError:
                    logger.warning("🖥️⚠️ Dropping oversized audio frame (>256KB)")
                    continue
                except ProtocolError as e:
                    logger.warning(f"🖥️⚠️ Protocol error parsing frame: {e}")
                    continue
                client_sent_ns = header.timestamp_ms * 1_000_000
                metadata = {
                    "client_sent_ms": header.timestamp_ms,
                    "client_sent": client_sent_ns,
                    "client_sent_formatted": format_timestamp_ns(client_sent_ns),
                    "isTTSPlaying": header.is_tts_playing,
                }
                server_ns = time.time_ns()
                metadata["server_received"] = server_ns
                metadata["server_received_formatted"] = format_timestamp_ns(server_ns)
                metadata["pcm"] = pcm
                current_qsize = incoming_chunks.qsize()
                max_q = (
                    app.state.AudioInputProcessor.max_queue
                    if hasattr(app.state.AudioInputProcessor, "max_queue")
                    else 50
                )
                if current_qsize < max_q:
                    await incoming_chunks.put(metadata)
                else:
                    logger.warning(
                        f"🖥️⚠️ Audio queue full ({current_qsize}/{max_q}); dropping chunk. Possible lag."
                    )
            elif "text" in msg and msg["text"]:
                data = parse_json_message(msg["text"])
                msg_type = data.get("type")
                logger.info(Colors.apply(f"🖥️📥 ←←Client: {data}").orange)
                if msg_type == MsgType.TTS_CLIENT_START:
                    callbacks.tts_client_playing = True
                elif msg_type == MsgType.TTS_CLIENT_STOP:
                    callbacks.tts_client_playing = False
                elif msg_type == MsgType.CLEAR_HISTORY:
                    app.state.SpeechPipelineManager.reset()
                elif msg_type == MsgType.SET_SPEED:
                    speed_value = data.get("speed", 0)
                    speed_factor = speed_value / 100.0
                    turn_detection = (
                        app.state.AudioInputProcessor.transcriber.turn_detection
                    )
                    if turn_detection:
                        turn_detection.update_settings(speed_factor)
                        logger.info(
                            f"🖥️⚙️ Updated turn detection settings to factor: {speed_factor:.2f}"
                        )
    except asyncio.CancelledError:
        pass
    except WebSocketDisconnect as e:
        logger.warning(f"🖥️⚠️ disconnect in process_incoming_data: {repr(e)}")
    except RuntimeError as e:
        logger.error(f"🖥️💥 runtime error in process_incoming_data: {repr(e)}")
    except Exception as e:
        logger.exception(f"🖥️💥 exception in process_incoming_data: {repr(e)}")


async def send_text_messages(ws: WebSocket, message_queue: asyncio.Queue) -> None:
    try:
        while True:
            data = await message_queue.get()
            if data.get("type") != MsgType.TTS_CHUNK:
                logger.info(Colors.apply(f"🖥️📤 →→Client: {data}").orange)
            await ws.send_json(data)
    except asyncio.CancelledError:
        pass
    except WebSocketDisconnect as e:
        logger.warning(f"🖥️⚠️ disconnect in send_text_messages: {repr(e)}")
    except RuntimeError as e:
        logger.error(f"🖥️💥 runtime error in send_text_messages: {repr(e)}")
    except Exception as e:
        logger.exception(f"🖥️💥 exception in send_text_messages: {repr(e)}")


async def _reset_interrupt_flag_async(app: FastAPI, callbacks: TranscriptionCallbacks):
    await asyncio.sleep(1)
    if app.state.AudioInputProcessor.interrupted:
        app.state.AudioInputProcessor.interrupted = False
        callbacks.interruption_time = 0
        logger.info(
            Colors.apply("🖥️🎙️ interruption flag reset after TTS chunk (async)").cyan
        )


async def send_tts_chunks(
    app: FastAPI, message_queue: asyncio.Queue, callbacks: TranscriptionCallbacks
) -> None:
    from queue import Empty

    try:
        logger.info("🖥️🔊 Starting TTS chunk sender")
        last_quick_answer_chunk = 0.0
        last_chunk_sent = 0.0
        prev_status = None
        TTS_FINAL_TIMEOUT = getattr(app.state, "TTS_FINAL_TIMEOUT", 1.0)
        while True:
            sleep_needed = False
            gen = app.state.SpeechPipelineManager.running_generation
            if (
                app.state.AudioInputProcessor.interrupted
                and callbacks.interruption_time
                and time.time() - callbacks.interruption_time > 2.0
            ):
                app.state.AudioInputProcessor.interrupted = False
                callbacks.interruption_time = 0
                logger.info(
                    Colors.apply("🖥️🎙️ interruption flag reset after 2 seconds").cyan
                )
            is_tts_finished = False
            if gen and app.state.SpeechPipelineManager.is_valid_gen():
                is_tts_finished = getattr(gen, "audio_quick_finished", False)

            def log_status():
                nonlocal prev_status
                curr_status = (
                    int(callbacks.tts_to_client),
                    int(callbacks.tts_client_playing),
                    int(callbacks.tts_chunk_sent),
                    1,
                    int(callbacks.is_hot),
                    int(callbacks.synthesis_started),
                    int(gen is not None),
                    int(app.state.SpeechPipelineManager.is_valid_gen()),
                    int(is_tts_finished),
                    int(app.state.AudioInputProcessor.interrupted),
                )
                if curr_status != prev_status:
                    logger.info(
                        f"🖥️🚦 State ToClient {curr_status[0]}, ttsClientON {curr_status[1]}, ChunkSent {curr_status[2]}, hot {curr_status[4]}, synth {curr_status[5]} gen {curr_status[6]} valid {curr_status[7]} tts_q_fin {curr_status[8]} mic_inter {curr_status[9]}"
                    )
                    prev_status = curr_status

            if not callbacks.tts_to_client or not gen or gen.abortion_started:
                sleep_needed = True
            elif not getattr(gen, "audio_quick_finished", True):
                try:
                    gen.tts_quick_allowed_event.set()
                except Exception:
                    pass
            if not (gen and getattr(gen, "quick_answer_first_chunk_ready", False)):
                sleep_needed = True
            if sleep_needed:
                await asyncio.sleep(0.001)
                log_status()
                continue
            try:
                gen = app.state.SpeechPipelineManager.running_generation or gen
                if not gen:
                    await asyncio.sleep(0.001)
                    log_status()
                    continue
                chunk = gen.audio_chunks.get(timeout=0.001)
                if chunk:
                    last_quick_answer_chunk = time.time()
            except Empty:
                gen = app.state.SpeechPipelineManager.running_generation
                if not gen:
                    await asyncio.sleep(0.001)
                    log_status()
                    continue
                final_expected = getattr(gen, "quick_answer_provided", False)
                audio_final_finished = getattr(gen, "audio_final_finished", False)
                if not final_expected or audio_final_finished:
                    callbacks.send_final_assistant_answer()
                    if app.state.SpeechPipelineManager.running_generation is gen:
                        app.state.SpeechPipelineManager.running_generation = None
                    callbacks.tts_chunk_sent = False
                    callbacks.reset_state()
                await asyncio.sleep(0.001)
                log_status()
                continue
            base64_chunk = app.state.Upsampler.get_base64_chunk(chunk)
            try:
                message_queue.put_nowait(
                    {"type": MsgType.TTS_CHUNK, "content": base64_chunk}
                )
            except asyncio.QueueFull:  # type: ignore[attr-defined]
                logger.warning("🖥️⚠️ Outgoing queue full; dropping TTS chunk")
            last_chunk_sent = time.time()
            if not callbacks.tts_chunk_sent:
                asyncio.create_task(_reset_interrupt_flag_async(app, callbacks))
            callbacks.tts_chunk_sent = True
    except asyncio.CancelledError:
        pass
    except WebSocketDisconnect as e:
        logger.warning(f"🖥️⚠️ disconnect in send_tts_chunks: {repr(e)}")
    except RuntimeError as e:
        logger.error(f"🖥️💥 runtime error in send_tts_chunks: {repr(e)}")
    except Exception as e:
        logger.exception(f"🖥️💥 exception in send_tts_chunks: {repr(e)}")


__all__ = [
    "process_incoming_data",
    "send_text_messages",
    "send_tts_chunks",
    "_reset_interrupt_flag_async",
    "parse_json_message",
    "format_timestamp_ns",
]
