import asyncio
import logging
import os
import struct
import threading
import time
from collections import namedtuple
from queue import Queue
from typing import Callable, Generator, Optional
import json

try:
    import websockets  # type: ignore
except Exception:  # pragma: no cover - optional until kyutai selected
    websockets = None  # type: ignore

import numpy as np
from huggingface_hub import hf_hub_download

# Assuming RealtimeTTS is installed and available
from RealtimeTTS import (
    CoquiEngine,
    KokoroEngine,
    OrpheusEngine,
    OrpheusVoice,
    TextToAudioStream,
)

logger = logging.getLogger(__name__)

# Default configuration constants
START_ENGINE = "kokoro"  # Will be overridden by server.py to "kyutai" when using bridge
Silence = namedtuple("Silence", ("comma", "sentence", "default"))
ENGINE_SILENCES = {
    "coqui": Silence(comma=0.3, sentence=0.6, default=0.3),
    "kokoro": Silence(comma=0.3, sentence=0.6, default=0.3),
    "orpheus": Silence(comma=0.3, sentence=0.6, default=0.3),
    # Kyutai bridge uses similar pacing; tweak if needed later
    "kyutai": Silence(comma=0.25, sentence=0.55, default=0.25),
}
# Stream chunk sizes influence latency vs. throughput trade-offs
QUICK_ANSWER_STREAM_CHUNK_SIZE = 8
FINAL_ANSWER_STREAM_CHUNK_SIZE = 30


# Coqui model download helper functions
def create_directory(path: str) -> None:
    """
    Creates a directory at the specified path if it doesn't already exist.

    Args:
        path: The directory path to create.
    """
    if not os.path.exists(path):
        os.makedirs(path)


def ensure_lasinya_models(
    models_root: str = "models", model_name: str = "Lasinya"
) -> None:
    """
    Ensures the Coqui XTTS Lasinya model files are present locally.

    Checks for required model files (config.json, vocab.json, etc.) within
    the specified directory structure. If any file is missing, it downloads
    it from the 'KoljaB/XTTS_Lasinya' Hugging Face Hub repository.

    Args:
        models_root: The root directory where models are stored.
        model_name: The specific name of the model subdirectory.
    """
    base = os.path.join(models_root, model_name)
    create_directory(base)
    files = ["config.json", "vocab.json", "speakers_xtts.pth", "model.pth"]
    for fn in files:
        local_file = os.path.join(base, fn)
        if not os.path.exists(local_file):
            # Not using logger here as it might not be configured yet during module import/init
            print(f"👄⏬ Downloading {fn} to {base}")
            hf_hub_download(repo_id="KoljaB/XTTS_Lasinya", filename=fn, local_dir=base)


class AudioProcessor:
    """
    Manages Text-to-Speech (TTS) synthesis using various engines via RealtimeTTS.

    This class initializes a chosen TTS engine (Coqui, Kokoro, or Orpheus),
    configures it for streaming output, measures initial latency (TTFT),
    and provides methods to synthesize audio from text strings or generators,
    placing the resulting audio chunks into a queue. It handles dynamic
    stream parameter adjustments and manages the synthesis lifecycle, including
    optional callbacks upon receiving the first audio chunk.
    """

    def __init__(
        self,
        engine: str = START_ENGINE,
        orpheus_model: str = "orpheus-3b-0.1-ft-Q8_0-GGUF/orpheus-3b-0.1-ft-q8_0.gguf",
    ) -> None:
        """
        Initializes the AudioProcessor with a specific TTS engine.

        Sets up the chosen engine (Coqui, Kokoro, Orpheus), downloads Coqui models
        if necessary, configures the RealtimeTTS stream, and performs an initial
        synthesis to measure Time To First Audio chunk (TTFA).

        Args:
            engine: The name of the TTS engine to use ("coqui", "kokoro", "orpheus").
            orpheus_model: The path or identifier for the Orpheus model file (used only if engine is "orpheus").
        """
        self.engine_name = engine
        self.stop_event = threading.Event()
        self.finished_event = threading.Event()
        self.audio_chunks = asyncio.Queue()
        self.orpheus_model = orpheus_model

        # Kyutai detection
        self._kyutai_bridge_url = os.getenv(
            "KYUTAI_TTS_BRIDGE_URL", "ws://127.0.0.1:8070/v1/audio/speech/stream"
        )
        self._is_kyutai = self.engine_name == "kyutai"
        if self._is_kyutai and websockets is None:
            raise RuntimeError(
                "websockets package not installed. Add 'websockets' to requirements.txt for kyutai engine."
            )

        # Silence profile
        self.silence = ENGINE_SILENCES.get(
            engine, Silence(comma=0.3, sentence=0.6, default=0.3)
        )
        self.current_stream_chunk_size = QUICK_ANSWER_STREAM_CHUNK_SIZE

        if self._is_kyutai:
            self.tts_inference_time = 0
            logger.info(
                "👄🔌 Kyutai bridge engine selected (external streaming TTS). URL=%s",
                self._kyutai_bridge_url,
            )
        else:
            # Instantiate underlying engine
            if engine == "coqui":
                ensure_lasinya_models(models_root="models", model_name="Lasinya")
                self.engine = CoquiEngine(
                    specific_model="Lasinya",
                    local_models_path="./models",
                    voice="reference_audio.wav",
                    speed=1.1,
                    use_deepspeed=True,
                    thread_count=6,
                    stream_chunk_size=self.current_stream_chunk_size,
                    overlap_wav_len=1024,
                    load_balancing=True,
                    load_balancing_buffer_length=0.5,
                    load_balancing_cut_off=0.1,
                    add_sentence_filter=True,
                )
            elif engine == "kokoro":
                self.engine = KokoroEngine(
                    voice="af_heart",
                    default_speed=1.26,
                    trim_silence=True,
                    silence_threshold=0.01,
                    extra_start_ms=25,
                    extra_end_ms=15,
                    fade_in_ms=15,
                    fade_out_ms=10,
                )
            elif engine == "orpheus":
                self.engine = OrpheusEngine(
                    model=self.orpheus_model,
                    temperature=0.8,
                    top_p=0.95,
                    repetition_penalty=1.1,
                    max_tokens=1200,
                )
                voice = OrpheusVoice("tara")
                self.engine.set_voice(voice)
            else:
                raise ValueError(f"Unsupported engine: {engine}")

            # Initialize stream wrapper
            self.stream = TextToAudioStream(
                self.engine,
                muted=True,
                playout_chunk_size=4096,
                on_audio_stream_stop=self.on_audio_stream_stop,
            )

            if self.engine_name == "coqui" and hasattr(
                self.engine, "set_stream_chunk_size"
            ):
                self.engine.set_stream_chunk_size(QUICK_ANSWER_STREAM_CHUNK_SIZE)

            # Prewarm & measure TTFA
            self.stream.feed("prewarm")
            self.stream.play(
                log_synthesized_text=False,
                muted=True,
                fast_sentence_fragment=False,
                comma_silence_duration=self.silence.comma,
                sentence_silence_duration=self.silence.sentence,
                default_silence_duration=self.silence.default,
                force_first_fragment_after_words=999999,
            )
            while self.stream.is_playing():
                time.sleep(0.01)
            self.finished_event.wait()
            self.finished_event.clear()

            start_time = time.time()
            ttfa_holder = {"v": None}

            def on_audio_chunk_ttfa(chunk: bytes):
                if ttfa_holder["v"] is None:
                    ttfa_holder["v"] = time.time() - start_time
                    logger.debug(
                        "👄⏱️ TTFA measurement first chunk arrived, TTFA=%.2fs",
                        ttfa_holder["v"],
                    )

            self.stream.feed(
                "This is a test sentence to measure the time to first audio chunk."
            )
            self.stream.play_async(
                on_audio_chunk=on_audio_chunk_ttfa,
                log_synthesized_text=False,
                muted=True,
                fast_sentence_fragment=False,
                comma_silence_duration=self.silence.comma,
                sentence_silence_duration=self.silence.sentence,
                default_silence_duration=self.silence.default,
                force_first_fragment_after_words=999999,
            )
            while ttfa_holder["v"] is None and (
                self.stream.is_playing() or not self.finished_event.is_set()
            ):
                time.sleep(0.01)
            self.stream.stop()
            if not self.finished_event.is_set():
                self.finished_event.wait(timeout=2.0)
            self.finished_event.clear()
            if ttfa_holder["v"] is not None:
                self.tts_inference_time = ttfa_holder["v"] * 1000
            else:
                logger.warning("👄⚠️ TTFA measurement failed (no chunk).")
                self.tts_inference_time = 0
        if self._is_kyutai:
            self.tts_inference_time = 0

        # Callbacks to be set externally if needed
        self.on_first_audio_chunk_synthesize: Optional[Callable[[], None]] = None

    def on_audio_stream_stop(self) -> None:
        """
        Callback executed when the RealtimeTTS audio stream stops processing.

        Logs the event and sets the `finished_event` to signal completion or stop.
        """
        logger.info("👄🛑 Audio stream stopped.")
        self.finished_event.set()

    def synthesize(
        self,
        text: str,
        audio_chunks: Queue,
        stop_event: threading.Event,
        generation_string: str = "",
    ) -> bool:
        """
        Synthesizes audio from a complete text string and puts chunks into a queue.

        Feeds the entire text string to the TTS engine. As audio chunks are generated,
        they are potentially buffered initially for smoother streaming and then put
        into the provided queue. Synthesis can be interrupted via the stop_event.
        Skips initial silent chunks if using the Orpheus engine. Triggers the
        `on_first_audio_chunk_synthesize` callback when the first valid audio chunk is queued.

        Args:
            text: The text string to synthesize.
            audio_chunks: The queue to put the resulting audio chunks (bytes) into.
                          This should typically be the instance's `self.audio_chunks`.
            stop_event: A threading.Event to signal interruption of the synthesis.
                        This should typically be the instance's `self.stop_event`.
            generation_string: An optional identifier string for logging purposes.

        Returns:
            True if synthesis completed fully, False if interrupted by stop_event.
        """
        if self._is_kyutai:
            return self._synthesize_kyutai(
                text, audio_chunks, stop_event, generation_string or "Kyutai Quick"
            )

        if (
            self.engine_name == "coqui"
            and hasattr(self.engine, "set_stream_chunk_size")
            and self.current_stream_chunk_size != QUICK_ANSWER_STREAM_CHUNK_SIZE
        ):
            logger.info(
                f"👄⚙️ {generation_string} Setting Coqui stream chunk size to {QUICK_ANSWER_STREAM_CHUNK_SIZE} for quick synthesis."
            )
            self.engine.set_stream_chunk_size(QUICK_ANSWER_STREAM_CHUNK_SIZE)
            self.current_stream_chunk_size = QUICK_ANSWER_STREAM_CHUNK_SIZE

        self.stream.feed(text)
        self.finished_event.clear()  # Reset finished event before starting

        # Buffering state variables
        buffer: list[bytes] = []
        good_streak: int = 0
        buffering: bool = True
        buf_dur: float = 0.0
        SR, BPS = 24000, 2  # Assumed Sample Rate and Bytes Per Sample (16-bit)
        start = time.time()
        self._quick_prev_chunk_time: float = 0.0  # Track time of previous chunk

        def on_audio_chunk(chunk: bytes):
            nonlocal buffer, good_streak, buffering, buf_dur, start
            # Check for interruption signal
            if stop_event.is_set():
                logger.info(
                    f"👄🛑 {generation_string} Quick audio stream interrupted by stop_event. Text: {text[:50]}..."
                )
                # We should not put more chunks, let the main loop handle stream stop
                return

            now = time.time()
            samples = len(chunk) // BPS
            play_duration = samples / SR  # Duration of the current chunk

            # --- Orpheus specific: Skip initial silence ---
            if on_audio_chunk.first_call and self.engine_name == "orpheus":
                if not hasattr(on_audio_chunk, "silent_chunks_count"):
                    # Initialize silence detection state
                    on_audio_chunk.silent_chunks_count = 0
                    on_audio_chunk.silent_chunks_time = 0.0
                    on_audio_chunk.silence_threshold = (
                        200  # Amplitude threshold for silence
                    )

                try:
                    # Analyze chunk for silence
                    fmt = f"{samples}h"  # Format for 16-bit signed integers
                    pcm_data = struct.unpack(fmt, chunk)
                    avg_amplitude = np.abs(np.array(pcm_data)).mean()

                    if avg_amplitude < on_audio_chunk.silence_threshold:
                        on_audio_chunk.silent_chunks_count += 1
                        on_audio_chunk.silent_chunks_time += play_duration
                        logger.debug(
                            f"👄⏭️ {generation_string} Quick Skipping silent chunk {on_audio_chunk.silent_chunks_count} (avg_amp: {avg_amplitude:.2f})"
                        )
                        return  # Skip this chunk
                    elif on_audio_chunk.silent_chunks_count > 0:
                        # First non-silent chunk after silence
                        logger.info(
                            f"👄⏭️ {generation_string} Quick Skipped {on_audio_chunk.silent_chunks_count} silent chunks, saved {on_audio_chunk.silent_chunks_time*1000:.2f}ms"
                        )
                        # Proceed to process this non-silent chunk
                except Exception as e:
                    logger.warning(
                        f"👄⚠️ {generation_string} Quick Error analyzing audio chunk for silence: {e}"
                    )
                    # Proceed assuming not silent on error

            # --- Timing and Logging ---
            if on_audio_chunk.first_call:
                on_audio_chunk.first_call = False
                self._quick_prev_chunk_time = now
                ttfa_actual = now - start
                logger.info(
                    f"👄🚀 {generation_string} Quick audio start. TTFA: {ttfa_actual:.2f}s. Text: {text[:50]}..."
                )
            else:
                gap = now - self._quick_prev_chunk_time
                self._quick_prev_chunk_time = now
                if gap <= play_duration * 1.1:  # Allow small tolerance
                    # logger.debug(f"👄✅ {generation_string} Quick chunk ok (gap={gap:.3f}s ≤ {play_duration:.3f}s). Text: {text[:50]}...")
                    good_streak += 1
                else:
                    logger.warning(
                        f"👄❌ {generation_string} Quick chunk slow (gap={gap:.3f}s > {play_duration:.3f}s). Text: {text[:50]}..."
                    )
                    good_streak = 0  # Reset streak on slow chunk

            put_occurred_this_call = (
                False  # Track if put happened in this specific call
            )

            # --- Buffering Logic ---
            buffer.append(chunk)  # Always append the received chunk first
            buf_dur += play_duration  # Update buffer duration

            if buffering:
                # Check conditions to flush buffer and stop buffering
                if (
                    good_streak >= 2 or buf_dur >= 0.5
                ):  # Flush if stable or buffer > 0.5s
                    logger.info(
                        f"👄➡️ {generation_string} Quick Flushing buffer (streak={good_streak}, dur={buf_dur:.2f}s)."
                    )
                    for c in buffer:
                        try:
                            audio_chunks.put_nowait(c)
                            put_occurred_this_call = True
                        except asyncio.QueueFull:
                            logger.warning(
                                f"👄⚠️ {generation_string} Quick audio queue full, dropping chunk."
                            )
                    buffer.clear()
                    buf_dur = 0.0  # Reset buffer duration
                    buffering = False  # Stop buffering mode
            else:  # Not buffering, put chunk directly
                try:
                    audio_chunks.put_nowait(chunk)
                    put_occurred_this_call = True
                except asyncio.QueueFull:
                    logger.warning(
                        f"👄⚠️ {generation_string} Quick audio queue full, dropping chunk."
                    )

            # --- First Chunk Callback ---
            if put_occurred_this_call and not on_audio_chunk.callback_fired:
                if self.on_first_audio_chunk_synthesize:
                    try:
                        logger.info(
                            f"👄🚀 {generation_string} Quick Firing on_first_audio_chunk_synthesize."
                        )
                        self.on_first_audio_chunk_synthesize()
                    except Exception as e:
                        logger.error(
                            f"👄💥 {generation_string} Quick Error in on_first_audio_chunk_synthesize callback: {e}",
                            exc_info=True,
                        )
                # Ensure callback fires only once per synthesize call
                on_audio_chunk.callback_fired = True

        # Initialize callback state for this run
        on_audio_chunk.first_call = True
        on_audio_chunk.callback_fired = False

        play_kwargs = dict(
            log_synthesized_text=True,  # Log the text being synthesized
            on_audio_chunk=on_audio_chunk,
            muted=True,  # We handle audio via the queue
            fast_sentence_fragment=False,  # Standard processing
            comma_silence_duration=self.silence.comma,
            sentence_silence_duration=self.silence.sentence,
            default_silence_duration=self.silence.default,
            force_first_fragment_after_words=999999,  # Don't force early fragments
        )

        logger.info(
            f"👄▶️ {generation_string} Quick Starting synthesis. Text: {text[:50]}..."
        )
        self.stream.play_async(**play_kwargs)

        # Wait loop for completion or interruption
        while self.stream.is_playing() or not self.finished_event.is_set():
            if stop_event.is_set():
                self.stream.stop()
                logger.info(
                    f"👄🛑 {generation_string} Quick answer synthesis aborted by stop_event. Text: {text[:50]}..."
                )
                # Drain remaining buffer if any? Decided against it to stop faster.
                buffer.clear()
                # Wait briefly for stop confirmation? The finished_event handles this.
                self.finished_event.wait(
                    timeout=1.0
                )  # Wait for stream stop confirmation
                return False  # Indicate interruption
            time.sleep(0.01)

        # # If loop exited normally, check if buffer still has content (stream finished before flush)
        if buffering and buffer and not stop_event.is_set():
            logger.info(
                f"👄➡️ {generation_string} Quick Flushing remaining buffer after stream finished."
            )
            for c in buffer:
                try:
                    audio_chunks.put_nowait(c)
                except asyncio.QueueFull:
                    logger.warning(
                        f"👄⚠️ {generation_string} Quick audio queue full on final flush, dropping chunk."
                    )
            buffer.clear()

        logger.info(
            f"👄✅ {generation_string} Quick answer synthesis complete. Text: {text[:50]}..."
        )
        return True  # Indicate successful completion

    def synthesize_generator(
        self,
        generator: Generator[str, None, None],
        audio_chunks: Queue,  # Should match self.audio_chunks type
        stop_event: threading.Event,
        generation_string: str = "",
    ) -> bool:
        """
         Synthesizes audio from a generator yielding text chunks and puts audio into a queue.

         Feeds text chunks yielded by the generator to the TTS engine. As audio chunks
         are generated, they are potentially buffered initially and then put into the
         provided queue. Synthesis can be interrupted via the stop_event.
         Skips initial silent chunks if using the Orpheus engine. Sets specific playback
         parameters when using the Orpheus engine. Triggers the
        `on_first_audio_chunk_synthesize` callback when the first valid audio chunk is queued.


         Args:
             generator: A generator yielding text chunks (strings) to synthesize.
             audio_chunks: The queue to put the resulting audio chunks (bytes) into.
                           This should typically be the instance's `self.audio_chunks`.
             stop_event: A threading.Event to signal interruption of the synthesis.
                         This should typically be the instance's `self.stop_event`.
             generation_string: An optional identifier string for logging purposes.

         Returns:
             True if synthesis completed fully, False if interrupted by stop_event.
        """
        if self._is_kyutai:
            return self._synthesize_generator_kyutai(
                generator, audio_chunks, stop_event, generation_string or "Kyutai Final"
            )

        if (
            self.engine_name == "coqui"
            and hasattr(self.engine, "set_stream_chunk_size")
            and self.current_stream_chunk_size != FINAL_ANSWER_STREAM_CHUNK_SIZE
        ):
            logger.info(
                f"👄⚙️ {generation_string} Setting Coqui stream chunk size to {FINAL_ANSWER_STREAM_CHUNK_SIZE} for generator synthesis."
            )
            self.engine.set_stream_chunk_size(FINAL_ANSWER_STREAM_CHUNK_SIZE)
            self.current_stream_chunk_size = FINAL_ANSWER_STREAM_CHUNK_SIZE

        # Feed the generator to the stream
        self.stream.feed(generator)
        self.finished_event.clear()  # Reset finished event

        # Buffering state variables
        buffer: list[bytes] = []
        good_streak: int = 0
        buffering: bool = True
        buf_dur: float = 0.0
        SR, BPS = 24000, 2  # Assumed Sample Rate and Bytes Per Sample
        start = time.time()
        self._final_prev_chunk_time: float = (
            0.0  # Separate timer for generator synthesis
        )

        def on_audio_chunk(chunk: bytes):
            nonlocal buffer, good_streak, buffering, buf_dur, start
            if stop_event.is_set():
                logger.info(
                    f"👄🛑 {generation_string} Final audio stream interrupted by stop_event."
                )
                return

            now = time.time()
            samples = len(chunk) // BPS
            play_duration = samples / SR

            # --- Orpheus specific: Skip initial silence ---
            if on_audio_chunk.first_call and self.engine_name == "orpheus":
                if not hasattr(on_audio_chunk, "silent_chunks_count"):
                    on_audio_chunk.silent_chunks_count = 0
                    on_audio_chunk.silent_chunks_time = 0.0
                    # Lower threshold potentially for final answers? Or keep consistent? Using 100 as in original code.
                    on_audio_chunk.silence_threshold = 100

                try:
                    fmt = f"{samples}h"
                    pcm_data = struct.unpack(fmt, chunk)
                    avg_amplitude = np.abs(np.array(pcm_data)).mean()

                    if avg_amplitude < on_audio_chunk.silence_threshold:
                        on_audio_chunk.silent_chunks_count += 1
                        on_audio_chunk.silent_chunks_time += play_duration
                        logger.debug(
                            f"👄⏭️ {generation_string} Final Skipping silent chunk {on_audio_chunk.silent_chunks_count} (avg_amp: {avg_amplitude:.2f})"
                        )
                        return  # Skip
                    elif on_audio_chunk.silent_chunks_count > 0:
                        logger.info(
                            f"👄⏭️ {generation_string} Final Skipped {on_audio_chunk.silent_chunks_count} silent chunks, saved {on_audio_chunk.silent_chunks_time*1000:.2f}ms"
                        )
                except Exception as e:
                    logger.warning(
                        f"👄⚠️ {generation_string} Final Error analyzing audio chunk for silence: {e}"
                    )

            # --- Timing and Logging ---
            if on_audio_chunk.first_call:
                on_audio_chunk.first_call = False
                self._final_prev_chunk_time = now
                ttfa_actual = now - start
                logger.info(
                    f"👄🚀 {generation_string} Final audio start. TTFA: {ttfa_actual:.2f}s."
                )
            else:
                gap = now - self._final_prev_chunk_time
                self._final_prev_chunk_time = now
                if gap <= play_duration * 1.1:
                    # logger.debug(f"👄✅ {generation_string} Final chunk ok (gap={gap:.3f}s ≤ {play_duration:.3f}s).")
                    good_streak += 1
                else:
                    logger.warning(
                        f"👄❌ {generation_string} Final chunk slow (gap={gap:.3f}s > {play_duration:.3f}s)."
                    )
                    good_streak = 0

            put_occurred_this_call = False

            # --- Buffering Logic ---
            buffer.append(chunk)
            buf_dur += play_duration
            if buffering:
                if good_streak >= 2 or buf_dur >= 0.5:  # Same flush logic as synthesize
                    logger.info(
                        f"👄➡️ {generation_string} Final Flushing buffer (streak={good_streak}, dur={buf_dur:.2f}s)."
                    )
                    for c in buffer:
                        try:
                            audio_chunks.put_nowait(c)
                            put_occurred_this_call = True
                        except asyncio.QueueFull:
                            logger.warning(
                                f"👄⚠️ {generation_string} Final audio queue full, dropping chunk."
                            )
                    buffer.clear()
                    buf_dur = 0.0
                    buffering = False
            else:  # Not buffering
                try:
                    audio_chunks.put_nowait(chunk)
                    put_occurred_this_call = True
                except asyncio.QueueFull:
                    logger.warning(
                        f"👄⚠️ {generation_string} Final audio queue full, dropping chunk."
                    )

            # --- First Chunk Callback --- (Using the same callback as synthesize)
            if put_occurred_this_call and not on_audio_chunk.callback_fired:
                if self.on_first_audio_chunk_synthesize:
                    try:
                        logger.info(
                            f"👄🚀 {generation_string} Final Firing on_first_audio_chunk_synthesize."
                        )
                        self.on_first_audio_chunk_synthesize()
                    except Exception as e:
                        logger.error(
                            f"👄💥 {generation_string} Final Error in on_first_audio_chunk_synthesize callback: {e}",
                            exc_info=True,
                        )
                on_audio_chunk.callback_fired = True

        # Initialize callback state
        on_audio_chunk.first_call = True
        on_audio_chunk.callback_fired = False

        play_kwargs = dict(
            log_synthesized_text=True,  # Log text from generator
            on_audio_chunk=on_audio_chunk,
            muted=True,
            fast_sentence_fragment=False,
            comma_silence_duration=self.silence.comma,
            sentence_silence_duration=self.silence.sentence,
            default_silence_duration=self.silence.default,
            force_first_fragment_after_words=999999,
        )

        # Add Orpheus specific parameters for generator streaming
        if self.engine_name == "orpheus":
            # These encourage waiting for more text before synthesizing, potentially better for generators
            play_kwargs["minimum_sentence_length"] = 200
            play_kwargs["minimum_first_fragment_length"] = 200

        logger.info(f"👄▶️ {generation_string} Final Starting synthesis from generator.")
        self.stream.play_async(**play_kwargs)

        # Wait loop for completion or interruption
        while self.stream.is_playing() or not self.finished_event.is_set():
            if stop_event.is_set():
                self.stream.stop()
                logger.info(
                    f"👄🛑 {generation_string} Final answer synthesis aborted by stop_event."
                )
                buffer.clear()
                self.finished_event.wait(
                    timeout=1.0
                )  # Wait for stream stop confirmation
                return False  # Indicate interruption
            time.sleep(0.01)

        # Flush remaining buffer if stream finished before flush condition met
        if buffering and buffer and not stop_event.is_set():
            logger.info(
                f"👄➡️ {generation_string} Final Flushing remaining buffer after stream finished."
            )
            for c in buffer:
                try:
                    audio_chunks.put_nowait(c)
                except asyncio.QueueFull:
                    logger.warning(
                        f"👄⚠️ {generation_string} Final audio queue full on final flush, dropping chunk."
                    )
            buffer.clear()

        logger.info(f"👄✅ {generation_string} Final answer synthesis complete.")
        return True  # Indicate successful completion

    # ------------------------------------------------------------------
    # Kyutai bridge implementations
    # ------------------------------------------------------------------
    def _run_in_private_loop(self, coro):
        """Run an async coroutine in a fresh event loop (thread-safe)."""
        try:
            return asyncio.run(coro)
        except RuntimeError as e:
            # Fallback if an event loop is already running (shouldn't in threads)
            logger.warning("👄⚠️ Kyutai fallback loop creation due to %s", e)
            loop = asyncio.new_event_loop()
            try:
                return loop.run_until_complete(coro)
            finally:
                loop.close()

    def _synthesize_kyutai(
        self,
        text: str,
        audio_chunks: Queue,
        stop_event: threading.Event,
        generation_string: str,
    ) -> bool:
        async def runner():
            if websockets is None:  # pragma: no cover
                raise RuntimeError("websockets dependency missing for kyutai engine")
            uri = self._kyutai_bridge_url
            logger.info(
                "👄🔌 %s Connecting to Kyutai bridge %s (single-shot)",
                generation_string,
                uri,
            )
            try:
                async with websockets.connect(uri, open_timeout=5) as ws:  # type: ignore
                    await ws.send(json.dumps({"input": text}))
                    first_chunk_sent = False
                    start_time = time.time()
                    while True:
                        if stop_event.is_set():
                            logger.info(
                                "👄🛑 %s Stop requested; closing Kyutai WS",
                                generation_string,
                            )
                            with contextlib.suppress(Exception):
                                await ws.close()
                            return False
                        try:
                            msg = await asyncio.wait_for(ws.recv(), timeout=15)
                        except asyncio.TimeoutError:
                            logger.warning(
                                "👄⚠️ %s Timeout waiting for kyutai audio",
                                generation_string,
                            )
                            return False
                        if isinstance(msg, (bytes, bytearray)):
                            if not first_chunk_sent:
                                ttfa = time.time() - start_time
                                logger.info(
                                    "👄🚀 %s First audio chunk (TTFA=%.3fs)",
                                    generation_string,
                                    ttfa,
                                )
                                if self.on_first_audio_chunk_synthesize:
                                    try:
                                        self.on_first_audio_chunk_synthesize()
                                    except Exception:
                                        logger.exception(
                                            "👄💥 Kyutai on_first_audio_chunk callback error"
                                        )
                                first_chunk_sent = True
                            try:
                                audio_chunks.put_nowait(bytes(msg))
                            except asyncio.QueueFull:
                                logger.warning(
                                    "👄⚠️ %s audio queue full, dropping chunk",
                                    generation_string,
                                )
                        else:
                            # JSON text control messages
                            try:
                                data = json.loads(msg)
                            except Exception:
                                continue
                            t = data.get("type")
                            if t == "eos":
                                logger.info(
                                    "👄✅ %s Kyutai stream complete", generation_string
                                )
                                return True
                            if t == "error":
                                logger.error(
                                    "👄💥 Kyutai error: %s", data.get("detail")
                                )
                                return False
            except Exception as e:
                logger.exception(
                    "👄💥 %s Kyutai streaming failed: %s", generation_string, e
                )
                return False

        import contextlib  # local import to avoid global dependency if unused

        return bool(self._run_in_private_loop(runner()))

    def _synthesize_generator_kyutai(
        self,
        generator: Generator[str, None, None],
        audio_chunks: Queue,
        stop_event: threading.Event,
        generation_string: str,
    ) -> bool:
        async def runner():
            if websockets is None:  # pragma: no cover
                raise RuntimeError("websockets dependency missing for kyutai engine")
            uri = self._kyutai_bridge_url
            logger.info(
                "👄🔌 %s Connecting to Kyutai bridge %s (generator hold_open)",
                generation_string,
                uri,
            )
            try:
                async with websockets.connect(uri, open_timeout=5, max_size=None) as ws:  # type: ignore
                    # Prime first chunk if available
                    try:
                        first = next(generator)
                    except StopIteration:
                        logger.info(
                            "👄ℹ️ %s Empty generator; nothing to synthesize",
                            generation_string,
                        )
                        return True
                    await ws.send(json.dumps({"input": first, "hold_open": True}))
                    send_done = False

                    async def pump_gen():
                        nonlocal send_done
                        for chunk in generator:
                            if stop_event.is_set():
                                break
                            if not chunk:
                                continue
                            await ws.send(json.dumps({"type": "delta", "text": chunk}))
                        if not stop_event.is_set():
                            await ws.send(json.dumps({"type": "eos"}))
                        send_done = True

                    recv_first = False
                    start_time = time.time()
                    pump_task = asyncio.create_task(pump_gen())
                    try:
                        while True:
                            if stop_event.is_set():
                                logger.info(
                                    "👄🛑 %s Stop requested; sending cancel",
                                    generation_string,
                                )
                                with contextlib.suppress(Exception):
                                    await ws.send(json.dumps({"type": "cancel"}))
                                return False
                            try:
                                msg = await asyncio.wait_for(ws.recv(), timeout=30)
                            except asyncio.TimeoutError:
                                if send_done:
                                    logger.warning(
                                        "👄⚠️ %s Timeout after send_done; aborting",
                                        generation_string,
                                    )
                                    return False
                                continue
                            if isinstance(msg, (bytes, bytearray)):
                                if not recv_first:
                                    ttfa = time.time() - start_time
                                    logger.info(
                                        "👄🚀 %s First audio chunk (TTFA=%.3fs)",
                                        generation_string,
                                        ttfa,
                                    )
                                    if self.on_first_audio_chunk_synthesize:
                                        try:
                                            self.on_first_audio_chunk_synthesize()
                                        except Exception:
                                            logger.exception(
                                                "👄💥 Kyutai on_first_audio_chunk callback error"
                                            )
                                    recv_first = True
                                try:
                                    audio_chunks.put_nowait(bytes(msg))
                                except asyncio.QueueFull:
                                    logger.warning(
                                        "👄⚠️ %s audio queue full, dropping chunk",
                                        generation_string,
                                    )
                            else:
                                try:
                                    data = json.loads(msg)
                                except Exception:
                                    continue
                                t = data.get("type")
                                if t == "eos":
                                    logger.info(
                                        "👄✅ %s Kyutai generator stream complete",
                                        generation_string,
                                    )
                                    return True
                                if t == "error":
                                    logger.error(
                                        "👄💥 Kyutai error: %s", data.get("detail")
                                    )
                                    return False
                    finally:
                        with contextlib.suppress(Exception):
                            pump_task.cancel()
            except Exception as e:
                logger.exception(
                    "👄💥 %s Kyutai generator streaming failed: %s",
                    generation_string,
                    e,
                )
                return False

        import contextlib

        return bool(self._run_in_private_loop(runner()))
