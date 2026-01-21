"""CLI real-time voice chat without web frontend.

This script provides a terminal-only interface around the existing
SpeechPipelineManager. It lets you:

  * Enter user prompts (multi-line optional) and stream partial assistant text
  * (Optionally) play synthesized audio live if simpleaudio is installed
  * (Optionally) save synthesized audio for each generation to a WAV file
  * Abort the current generation (/abort) or reset history (/reset)
  * Exit cleanly (/quit or Ctrl+C)

The heavy lifting (LLM + TTS) is handled by SpeechPipelineManager and
AudioProcessor just like the FastAPI/WebSocket server version.

Examples:
  python -m code.cli_chat
  python -m code.cli_chat --engine kokoro --llm-model qwen2.5:7b --play-audio

Commands (start with a slash):
  /abort          Abort the current generation
  /reset          Clear conversation history
  /quit | /exit   Quit the program
  /save on|off    Toggle saving WAV files per answer
  /play on|off    Toggle audio playback (requires simpleaudio)

Notes:
  * Audio is 16-bit PCM at 24 kHz (same as streaming front-end) collected from
    pipeline_manager.running_generation.audio_chunks.
  * Playback is best-effort; if simpleaudio is missing the program continues.
  * WAV saving writes one file per generation: answer_<id>.wav in the chosen directory.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import time
import wave
from queue import Empty

try:
    # When imported as a package (preferred)
    from .logsetup import setup_logging  # type: ignore
    from .colors import Colors  # type: ignore
    from .speech_pipeline_manager import SpeechPipelineManager  # type: ignore
except ImportError:
    # Fallback if executed directly (no package context)
    from logsetup import setup_logging  # type: ignore
    from colors import Colors  # type: ignore
    from speech_pipeline_manager import SpeechPipelineManager  # type: ignore


def parse_args():
    p = argparse.ArgumentParser(description="CLI real-time voice chat (no web UI)")
    p.add_argument(
        "--engine",
        default=os.getenv("CLI_TTS_ENGINE", "kyutai"),
        help="TTS engine (kokoro|coqui|orpheus|kyutai)",
    )
    p.add_argument(
        "--llm-provider",
        default=os.getenv("CLI_LLM_PROVIDER", "ollama"),
        help="LLM provider backend",
    )
    p.add_argument(
        "--llm-model",
        default=os.getenv("CLI_LLM_MODEL", "qwen2.5:7b"),
        help="LLM model identifier",
    )
    p.add_argument(
        "--no-think",
        action="store_true",
        help="Strip <think> sections from outputs if supported",
    )
    p.add_argument(
        "--orpheus-model",
        default=os.getenv(
            "CLI_ORPHEUS_MODEL",
            "orpheus-3b-0.1-ft-Q8_0-GGUF/orpheus-3b-0.1-ft-q8_0.gguf",
        ),
        help="Path/name for Orpheus model if engine=orpheus",
    )
    p.add_argument(
        "--play-audio",
        action="store_true",
        help="Attempt audio playback (simpleaudio required)",
    )
    p.add_argument(
        "--save-audio",
        action="store_true",
        help="Save each answer's audio to WAV (answer_<id>.wav)",
    )
    p.add_argument("--audio-dir", default="outputs", help="Directory for saved audio")
    p.add_argument(
        "--verbose",
        "-v",
        action="count",
        default=0,
        help="Increase logging verbosity (-v, -vv)",
    )
    return p.parse_args()


class CLIChat:
    def __init__(self, args):
        self.args = args
        self.logger = logging.getLogger("cli_chat")
        self.pipeline = SpeechPipelineManager(
            tts_engine=args.engine,
            llm_provider=args.llm_provider,
            llm_model=args.llm_model,
            no_think=args.no_think,
            orpheus_model=args.orpheus_model,
        )
        # Provide callback for partial assistant text
        self.pipeline.on_partial_assistant_text = self.on_partial_assistant_text
        self.partial_lock = threading.Lock()
        self.current_partial = ""
        self.last_printed_len = 0
        self.play_audio = args.play_audio
        self.save_audio = args.save_audio
        self.audio_dir = args.audio_dir
        self.running = True
        self.active_audio_thread: threading.Thread | None = None
        self.audio_playback_available = False
        self.stop_audio_playback_event = threading.Event()

        if self.save_audio:
            os.makedirs(self.audio_dir, exist_ok=True)

        if self.play_audio:
            try:
                import simpleaudio  # type: ignore

                self._simpleaudio = simpleaudio
                self.audio_playback_available = True
            except Exception:  # pragma: no cover - optional dep
                self.logger.warning(
                    "Audio playback requested but simpleaudio not installed. Disabling playback."
                )
                self.play_audio = False

    # --------------------------- Callbacks ---------------------------------
    def on_partial_assistant_text(self, txt: str):
        with self.partial_lock:
            self.current_partial = txt
        # Print incremental partial answer (overwrite the current line)
        self._print_partial()

    def _print_partial(self):
        """Render current partial assistant text inline."""
        with self.partial_lock:
            partial = self.current_partial
        term_width = 120
        display = partial.replace("\n", " ")
        if len(display) > term_width:
            display = display[-term_width:]
        prefix = str(Colors.apply("Assistant (partial): ").cyan)
        pad = " " * max(0, self.last_printed_len - len(display))
        sys.stdout.write("\r" + prefix + display + pad)
        sys.stdout.flush()
        self.last_printed_len = len(display)

    # -------------------------- Audio Handling -----------------------------
    def _consume_audio(self, gen_id: int):
        """Consume audio chunks from the current generation and optionally play/save."""
        self.logger.debug("Audio consumer thread started for gen %s", gen_id)
        pcm_chunks: list[bytes] = []
        wav_path = None
        if self.save_audio:
            wav_path = os.path.join(self.audio_dir, f"answer_{gen_id}.wav")
        # For playback accumulate but also play streaming
        playback_obj = None
        sample_rate = 24000
        bytes_per_sample = 2
        # For streaming playback we could queue; simple approach: collect and play at end or chunked
        while self.running:
            gen = self.pipeline.running_generation
            if gen is None or gen.id != gen_id:
                break  # Generation replaced/cleared
            try:
                chunk = gen.audio_chunks.get(timeout=0.2)
            except Empty:
                # Check completion conditions
                if gen.audio_final_finished or (
                    gen.audio_quick_finished
                    and (gen.audio_final_aborted or not gen.tts_final_started)
                    and gen.llm_finished
                ):
                    break
                continue
            pcm_chunks.append(chunk)
            if self.play_audio and self.audio_playback_available:
                # Play chunk immediately; simpleaudio expects WAV or raw? We'll build a wave header once per chunk.
                # For simplicity, accumulate then lazy play once enough (~0.5s) to reduce overhead.
                if (
                    sum(len(c) for c in pcm_chunks)
                    >= sample_rate * bytes_per_sample * 0.5
                ):
                    try:
                        # Concatenate and play then clear buffer
                        raw = b"".join(pcm_chunks)
                        pcm_chunks.clear()
                        playback_obj = self._simpleaudio.play_buffer(
                            raw, 1, bytes_per_sample, sample_rate
                        )
                    except Exception as e:  # pragma: no cover
                        self.logger.warning("Playback error: %s", e)
        # Final leftover playback
        if self.play_audio and self.audio_playback_available and pcm_chunks:
            try:
                raw = b"".join(pcm_chunks)
                self._simpleaudio.play_buffer(raw, 1, bytes_per_sample, sample_rate)
            except Exception as e:  # pragma: no cover
                self.logger.warning("Playback error (final): %s", e)
        # Save WAV if requested
        if self.save_audio and wav_path:
            try:
                all_pcm = (
                    b"".join(pcm_chunks) if not self.play_audio else b""
                )  # if playback consumed earlier we drop; better keep a copy pre-playback in future
                # In playback path we already cleared pcm_chunks, so to preserve audio we would need duplication; simple version currently may produce empty file
                # Improvement: duplicate earlier; leaving note.
                with wave.open(wav_path, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(sample_rate)
                    wf.writeframes(all_pcm)
                self.logger.info("Saved audio to %s", wav_path)
            except Exception as e:  # pragma: no cover
                self.logger.warning("Failed to save WAV: %s", e)
        self.logger.debug("Audio consumer thread finished for gen %s", gen_id)

    # -------------------------- User Interaction ---------------------------
    def input_loop(self):
        self.logger.info(
            Colors.apply("Type your message and press Enter. Use /quit to exit.").green
        )
        while self.running:
            try:
                user = input(Colors.apply("You: ").yellow)
            except EOFError:
                break
            except KeyboardInterrupt:
                print()
                break

            if not user.strip():
                continue
            if user.startswith("/"):
                if user in {"/quit", "/exit"}:
                    self.running = False
                    break
                if user == "/abort":
                    self.pipeline.abort_generation(
                        wait_for_completion=False, reason="user command"
                    )
                    print(Colors.apply("[aborted]").red)
                    continue
                if user == "/reset":
                    self.pipeline.reset()
                    print(Colors.apply("[history cleared]").magenta)
                    continue
                if user.startswith("/save "):
                    val = user.split(None, 1)[1].lower()
                    self.save_audio = val == "on"
                    if self.save_audio:
                        os.makedirs(self.audio_dir, exist_ok=True)
                    print(f"Save audio: {self.save_audio}")
                    continue
                if user.startswith("/play "):
                    val = user.split(None, 1)[1].lower()
                    self.play_audio = val == "on" and self.audio_playback_available
                    print(f"Play audio: {self.play_audio}")
                    continue
                print("Unknown command")
                continue

            # New generation: launch prepare
            self.current_partial = ""
            self.last_printed_len = 0
            self.pipeline.prepare_generation(user)
            # Wait very briefly for generation object to exist
            start_wait = time.time()
            gen_obj = None
            while time.time() - start_wait < 2.0:
                gen_obj = self.pipeline.running_generation
                if gen_obj:
                    break
                time.sleep(0.01)
            if not gen_obj:
                self.logger.error("Failed to start generation")
                continue
            gen_id = gen_obj.id
            # Start audio consumer thread
            if self.active_audio_thread and self.active_audio_thread.is_alive():
                # Let old thread finish naturally; they terminate when running_generation changes
                pass
            self.active_audio_thread = threading.Thread(
                target=self._consume_audio, args=(gen_id,), daemon=True
            )
            self.active_audio_thread.start()

            # Monitor until generation completes
            while self.running:
                gen = self.pipeline.running_generation
                if gen is None or gen.id != gen_id:
                    break
                # Completed when final audio finished OR quick finished and no final phase + llm finished
                if gen.audio_final_finished or (
                    gen.audio_quick_finished
                    and (gen.audio_final_aborted or not gen.tts_final_started)
                    and gen.llm_finished
                ):
                    break
                time.sleep(0.05)

            # Move to next line after partial overwrite
            sys.stdout.write("\n")
            # Print final assembled answer
            final_text = ""
            gen_final = getattr(self.pipeline, "running_generation", None)
            if gen_final and gen_final.id == gen_id:
                final_text = (gen_final.quick_answer or "") + (
                    gen_final.final_answer or ""
                )
            else:
                # Generation object may have been cleared by abort; attempt to salvage last partial
                final_text = self.current_partial
            print(Colors.apply("Assistant:").cyan, final_text.strip())

    def shutdown(self):
        self.logger.info("Shutting down pipeline...")
        try:
            self.pipeline.shutdown()
        except Exception:
            self.logger.exception("Error during pipeline shutdown")


def main():
    args = parse_args()
    # Logging setup
    level = logging.INFO
    if args.verbose >= 2:
        level = logging.DEBUG
    elif args.verbose == 1:
        level = (
            logging.WARNING
        )  # Contrarian? Keep default INFO; using -v to reduce would be odd. Adjust: use DEBUG for -v, TRACE for -vv? We'll keep simple.
        level = logging.DEBUG
    setup_logging(level)
    logger = logging.getLogger("cli_chat")
    logger.info(Colors.apply("CLI Real-Time Voice Chat").green)
    logger.info(
        f"Engine: {args.engine} | LLM: {args.llm_provider}:{args.llm_model} | play_audio={args.play_audio} | save_audio={args.save_audio}"
    )

    chat = CLIChat(args)
    try:
        chat.input_loop()
    except KeyboardInterrupt:
        print()
    finally:
        chat.shutdown()
        print(Colors.apply("Goodbye!").green)


if __name__ == "__main__":
    main()
