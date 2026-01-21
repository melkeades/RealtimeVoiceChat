"""Callbacks and per-connection state management for realtime voice chat server.

TranscriptionCallbacks encapsulates the WebSocket connection specific state and
provides callback methods used by the audio input pipeline and speech pipeline manager.
"""

from __future__ import annotations
import asyncio
import logging
import threading
import time
from typing import Optional
from fastapi import FastAPI
from protocol import MsgType
from config import get_settings
from colors import Colors

logger = logging.getLogger(__name__)


class TranscriptionCallbacks:
    """Manages state and callbacks for a single WebSocket connection's transcription lifecycle."""

    def __init__(self, app: FastAPI, message_queue: asyncio.Queue):
        self.app = app
        self.message_queue = message_queue
        self.final_transcription = ""
        self.abort_text = ""
        self.last_abort_text = ""
        # Connection-specific state flags
        self.tts_to_client: bool = False
        self.user_interrupted: bool = False
        self.tts_chunk_sent: bool = False
        self.tts_client_playing: bool = False
        self.interruption_time: float = 0.0
        # Additional state
        self.silence_active: bool = True
        self.is_hot: bool = False
        self.user_finished_turn: bool = False
        self.synthesis_started: bool = False
        self.assistant_answer: str = ""
        self.final_assistant_answer: str = ""
        self.is_processing_potential: bool = False
        self.is_processing_final: bool = False
        self.last_inferred_transcription: str = ""
        self.final_assistant_answer_sent: bool = False
        self.partial_transcription: str = ""
        self.reset_state()
        # Abort detection worker
        self.abort_request_event = threading.Event()
        self._stop_event = threading.Event()
        self.abort_worker_thread = threading.Thread(
            target=self._abort_worker, name="AbortWorker", daemon=True
        )
        self.abort_worker_thread.start()
        self._reset_interrupt_task: Optional[asyncio.Task] = None
        self._queue_max_warned = False

    # --------------------- internal helpers ---------------------
    def _safe_enqueue(self, msg: dict):
        if not isinstance(self.message_queue, asyncio.Queue):
            return self.message_queue.put_nowait(msg)
        try:
            self.message_queue.put_nowait(msg)
        except asyncio.QueueFull:  # type: ignore[attr-defined]
            critical = {MsgType.FINAL_ASSISTANT, MsgType.FINAL_USER}
            if msg.get("type") in critical:
                logger.warning(
                    "🖥️⚠️ Outgoing queue full; waiting to enqueue critical message"
                )

                async def _await_space(q: asyncio.Queue, m: dict):
                    await q.put(m)

                asyncio.create_task(_await_space(self.message_queue, msg))
            else:
                if not self._queue_max_warned:
                    logger.warning(
                        "🖥️⚠️ Outgoing queue full; dropping non-critical messages until space frees"
                    )
                    self._queue_max_warned = True

    def shutdown(self):
        self._stop_event.set()
        self.abort_request_event.set()
        if self.abort_worker_thread.is_alive():
            try:
                self.abort_worker_thread.join(timeout=0.5)
            except RuntimeError:
                pass

    def reset_state(self):
        self.tts_to_client = False
        self.user_interrupted = False
        self.tts_chunk_sent = False
        self.interruption_time = 0.0
        self.silence_active = True
        self.is_hot = False
        self.user_finished_turn = False
        self.synthesis_started = False
        self.assistant_answer = ""
        self.final_assistant_answer = ""
        self.is_processing_potential = False
        self.is_processing_final = False
        self.last_inferred_transcription = ""
        self.final_assistant_answer_sent = False
        self.partial_transcription = ""
        self.app.state.AudioInputProcessor.abort_generation()

    # --------------------- worker ---------------------
    def _abort_worker(self):
        while not self._stop_event.is_set():
            was_set = self.abort_request_event.wait(timeout=0.1)
            if was_set:
                self.abort_request_event.clear()
                if self.last_abort_text != self.abort_text:
                    self.last_abort_text = self.abort_text
                    logger.debug(
                        f"🖥️🧠 Abort check triggered by partial: '{self.abort_text}'"
                    )
                    self.app.state.SpeechPipelineManager.check_abort(
                        self.abort_text, False, "on_partial"
                    )

    # --------------------- callbacks ---------------------
    def on_partial(self, txt: str):
        self.final_assistant_answer_sent = False
        self.final_transcription = ""
        self.partial_transcription = txt
        self._safe_enqueue({"type": MsgType.PARTIAL_USER, "content": txt})
        self.abort_text = txt
        self.abort_request_event.set()

    def safe_abort_running_syntheses(self, reason: str):  # placeholder
        pass

    def on_tts_allowed_to_synthesize(self):
        if (
            self.app.state.SpeechPipelineManager.running_generation
            and not self.app.state.SpeechPipelineManager.running_generation.abortion_started
        ):
            logger.info(f"{Colors.apply('🖥️🔊 TTS ALLOWED').blue}")
            self.app.state.SpeechPipelineManager.running_generation.tts_quick_allowed_event.set()

    def on_potential_sentence(self, txt: str):
        logger.debug(f"🖥️🧠 Potential sentence: '{txt}'")
        self.app.state.SpeechPipelineManager.prepare_generation(txt)

    def on_potential_final(self, txt: str):
        logger.info(f"{Colors.apply('🖥️🧠 HOT: ').magenta}{txt}")

    def on_potential_abort(self):
        pass

    def on_before_final(
        self, audio: bytes, txt: str
    ):  # noqa: ARG002 (audio unused now)
        logger.info(
            Colors.apply(
                "🖥️🏁 =================== USER TURN END ==================="
            ).light_gray
        )
        self.user_finished_turn = True
        self.user_interrupted = False
        if self.app.state.SpeechPipelineManager.is_valid_gen():
            logger.info(f"{Colors.apply('🖥️🔊 TTS ALLOWED (before final)').blue}")
            self.app.state.SpeechPipelineManager.running_generation.tts_quick_allowed_event.set()
        if not self.app.state.AudioInputProcessor.interrupted:
            logger.info(
                f"{Colors.apply('🖥️🎙️ ⏸️ Microphone interrupted (end of turn)').cyan}"
            )
            self.app.state.AudioInputProcessor.interrupted = True
            self.interruption_time = time.time()
        logger.info(f"{Colors.apply('🖥️🔊 TTS STREAM RELEASED').blue}")
        self.tts_to_client = True
        user_request_content = (
            self.final_transcription
            if self.final_transcription
            else self.partial_transcription
        )
        self._safe_enqueue(
            {"type": MsgType.FINAL_USER, "content": user_request_content}
        )
        if self.app.state.SpeechPipelineManager.is_valid_gen():
            if (
                self.app.state.SpeechPipelineManager.running_generation.quick_answer
                and not self.user_interrupted
            ):
                self.assistant_answer = (
                    self.app.state.SpeechPipelineManager.running_generation.quick_answer
                )
                self._safe_enqueue(
                    {
                        "type": MsgType.PARTIAL_ASSISTANT,
                        "content": self.assistant_answer,
                    }
                )
        logger.info(f"🖥️🧠 Adding user request to history: '{user_request_content}'")
        self.app.state.SpeechPipelineManager.history.append(
            {"role": "user", "content": user_request_content}
        )
        # Trim history using configured maximum
        settings = get_settings()
        max_hist = settings.max_history_messages
        if len(self.app.state.SpeechPipelineManager.history) > max_hist:
            excess = len(self.app.state.SpeechPipelineManager.history) - max_hist
            del self.app.state.SpeechPipelineManager.history[0:excess]

    def on_final(self, txt: str):
        logger.info(
            f"\n{Colors.apply('🖥️✅ FINAL USER REQUEST (STT Callback): ').green}{txt}"
        )
        if not self.final_transcription:
            self.final_transcription = txt

    def abort_generations(self, reason: str):
        logger.info(f"{Colors.apply('🖥️🛑 Aborting generation:').blue} {reason}")
        self.app.state.SpeechPipelineManager.abort_generation(
            reason=f"server.py abort_generations: {reason}"
        )

    def on_silence_active(self, silence_active: bool):
        self.silence_active = silence_active

    def on_partial_assistant_text(self, txt: str):
        logger.info(f"{Colors.apply('🖥️💬 PARTIAL ASSISTANT ANSWER: ').green}{txt}")
        if not self.user_interrupted:
            self.assistant_answer = txt
            if self.tts_to_client:
                self._safe_enqueue({"type": MsgType.PARTIAL_ASSISTANT, "content": txt})

    def on_recording_start(self):
        logger.info(
            f"{Colors.ORANGE}🖥️🎙️ Recording started.{Colors.RESET} TTS Client Playing: {self.tts_client_playing}"
        )
        if self.tts_client_playing:
            self.tts_to_client = False
            self.user_interrupted = True
            logger.info(
                f"{Colors.apply('🖥️❗ INTERRUPTING TTS due to recording start').blue}"
            )
            logger.info(
                Colors.apply(
                    "🖥️✅ Sending final assistant answer (forced on interruption)"
                ).pink
            )
            self.send_final_assistant_answer(forced=True)
            self.tts_chunk_sent = False
            logger.info("🖥️🛑 Sending stop_tts to client.")
            self._safe_enqueue({"type": MsgType.STOP_TTS, "content": ""})
            logger.info(
                f"{Colors.apply('🖥️🛑 RECORDING START ABORTING GENERATION').red}"
            )
            self.abort_generations("on_recording_start, user interrupts, TTS Playing")
            logger.info("🖥️❗ Sending tts_interruption to client.")
            self._safe_enqueue({"type": MsgType.TTS_INTERRUPTION, "content": ""})

    def send_final_assistant_answer(self, forced=False):
        final_answer = ""
        if self.app.state.SpeechPipelineManager.is_valid_gen():
            final_answer = (
                self.app.state.SpeechPipelineManager.running_generation.quick_answer
                + self.app.state.SpeechPipelineManager.running_generation.final_answer
            )
        if not final_answer:
            if forced and self.assistant_answer:
                final_answer = self.assistant_answer
                logger.warning(
                    f"🖥️⚠️ Using partial answer as final (forced): '{final_answer}'"
                )
            else:
                logger.warning("🖥️⚠️ Final assistant answer was empty, not sending.")
                return
        logger.debug(
            f"🖥️✅ Attempting to send final answer: '{final_answer}' (Sent previously: {self.final_assistant_answer_sent})"
        )
        if not self.final_assistant_answer_sent and final_answer:
            import re

            cleaned_answer = re.sub(r"[\r\n]+", " ", final_answer)
            cleaned_answer = re.sub(r"\s+", " ", cleaned_answer).strip()
            cleaned_answer = cleaned_answer.replace("\\n", " ")
            cleaned_answer = re.sub(r"\s+", " ", cleaned_answer).strip()
            if cleaned_answer:
                logger.info(
                    f"\n{Colors.apply('🖥️✅ FINAL ASSISTANT ANSWER (Sending): ').green}{cleaned_answer}"
                )
                self._safe_enqueue(
                    {"type": MsgType.FINAL_ASSISTANT, "content": cleaned_answer}
                )
                self.app.state.SpeechPipelineManager.history.append(
                    {"role": "assistant", "content": cleaned_answer}
                )
                # Trim after assistant answer as well
                settings = get_settings()
                max_hist = settings.max_history_messages
                if len(self.app.state.SpeechPipelineManager.history) > max_hist:
                    excess = (
                        len(self.app.state.SpeechPipelineManager.history) - max_hist
                    )
                    del self.app.state.SpeechPipelineManager.history[0:excess]
                self.final_assistant_answer_sent = True
                self.final_assistant_answer = cleaned_answer
            else:
                logger.warning(
                    f"🖥️⚠️ {Colors.YELLOW}Final assistant answer was empty after cleaning.{Colors.RESET}"
                )
                self.final_assistant_answer_sent = False
                self.final_assistant_answer = ""
        elif forced and not final_answer:
            logger.warning(
                f"🖥️⚠️ {Colors.YELLOW}Forced send of final assistant answer, but it was empty.{Colors.RESET}"
            )
            self.final_assistant_answer = ""


__all__ = ["TranscriptionCallbacks"]
