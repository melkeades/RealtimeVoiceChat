# server.py
from queue import Queue, Empty
import logging
from logsetup import setup_logging
from protocol import (
    MsgType,
    BINARY_HEADER_SIZE,
)  # BINARY_HEADER_SIZE kept for external references
from config import get_settings

setup_logging(logging.INFO)
logger = logging.getLogger(__name__)
if __name__ == "__main__":
    logger.info("🖥️👋 Welcome to local real-time voice chat")

from upsample_overlap import UpsampleOverlap
from datetime import datetime
from colors import Colors
import uvicorn
import asyncio
import struct
import json
import time
import threading  # Keep threading for SpeechPipelineManager internals and AbortWorker
import sys
import os  # Added for environment variable access

from typing import Any, Dict, Optional, Callable  # Added for type hints in docstrings
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.responses import HTMLResponse, Response, FileResponse

USE_SSL = False
settings = get_settings()


## MsgType imported from protocol.py
# TTS_START_ENGINE = "orpheus"
# TTS_START_ENGINE = "kokoro"
# TTS_START_ENGINE = "coqui"
TTS_START_ENGINE = settings.tts_engine
TTS_ORPHEUS_MODEL = settings.orpheus_model
LLM_START_PROVIDER = settings.llm_provider
LLM_START_MODEL = settings.llm_model
NO_THINK = settings.no_think
DIRECT_STREAM = TTS_START_ENGINE == "orpheus"

if __name__ == "__main__":
    logger.info(
        f"🖥️⚙️ {Colors.apply('[PARAM]').blue} Starting engine: {Colors.apply(TTS_START_ENGINE).blue}"
    )
    logger.info(
        f"🖥️⚙️ {Colors.apply('[PARAM]').blue} Direct streaming: {Colors.apply('ON' if DIRECT_STREAM else 'OFF').blue}"
    )

# Define the maximum allowed size for the incoming audio queue
MAX_AUDIO_QUEUE_SIZE = settings.max_audio_queue
if __name__ == "__main__":
    logger.info(
        f"🖥️⚙️ {Colors.apply('[PARAM]').blue} Audio queue size limit set to: {Colors.apply(str(MAX_AUDIO_QUEUE_SIZE)).blue}"
    )


if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# from handlerequests import LanguageProcessor
# from audio_out import AudioOutProcessor
from audio_in import AudioInputProcessor
from callbacks import TranscriptionCallbacks
from websocket_handlers import (
    process_incoming_data,
    send_text_messages,
    send_tts_chunks,
)
from speech_pipeline_manager import SpeechPipelineManager
from colors import Colors  # (duplicate import cleaned)

LANGUAGE = "en"
# TTS_FINAL_TIMEOUT = 0.5 # unsure if 1.0 is needed for stability
TTS_FINAL_TIMEOUT = settings.tts_final_timeout  # configurable


# --------------------------------------------------------------------
# Custom no-cache StaticFiles
# --------------------------------------------------------------------
class NoCacheStaticFiles(StaticFiles):
    """Serve static files without client caching (development convenience)."""

    async def get_response(self, path: str, scope: Dict[str, Any]) -> Response:  # type: ignore[override]
        response: Response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = (
            "no-store, no-cache, must-revalidate, max-age=0"
        )
        if "etag" in response.headers:
            response.headers.__delitem__("etag")
        if "last-modified" in response.headers:
            response.headers.__delitem__("last-modified")
        return response


# --------------------------------------------------------------------
# Lifespan management
# --------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🖥️▶️ Server starting up")
    app.state.SpeechPipelineManager = SpeechPipelineManager(
        tts_engine=TTS_START_ENGINE,
        llm_provider=LLM_START_PROVIDER,
        llm_model=LLM_START_MODEL,
        no_think=NO_THINK,
        orpheus_model=TTS_ORPHEUS_MODEL,
    )
    app.state.Upsampler = UpsampleOverlap()
    app.state.AudioInputProcessor = AudioInputProcessor(
        LANGUAGE,
        is_orpheus=TTS_START_ENGINE == "orpheus",
        pipeline_latency=app.state.SpeechPipelineManager.full_output_pipeline_latency
        / 1000,
    )
    app.state.Aborting = False
    app.state.active_connections = 0
    try:
        yield
    finally:
        logger.info("🖥️⏹️ Server shutting down")
        app.state.AudioInputProcessor.shutdown()


# --------------------------------------------------------------------
# FastAPI app instance & routes
# --------------------------------------------------------------------
app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", NoCacheStaticFiles(directory="static"), name="static")


@app.get("/favicon.ico")
async def favicon():
    return FileResponse("static/favicon.ico")


@app.get("/")
async def get_index() -> HTMLResponse:
    with open("static/index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


# --------------------------------------------------------------------
# Main WebSocket endpoint
# --------------------------------------------------------------------
@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    """
    Handles the main WebSocket connection for real-time voice chat.

    Accepts a connection, sets up connection-specific state via `TranscriptionCallbacks`,
    initializes audio/message queues, and creates asyncio tasks for handling
    incoming data, audio processing, outgoing text messages, and outgoing TTS chunks.
    Manages the lifecycle of these tasks and cleans up on disconnect.

    Args:
        ws: The WebSocket connection instance provided by FastAPI.
    """
    # Single-connection guard (simple safety against multi-client state corruption)
    if getattr(app.state, "active_connections", 0) >= 1:
        await ws.close(
            code=1013, reason="Server busy: only one active client supported"
        )
        logger.warning("🖥️⚠️ Rejected additional client (single-connection mode).")
        return
    await ws.accept()
    app.state.active_connections += 1
    logger.info("🖥️✅ Client connected via WebSocket (active=1).")

    # Bounded queue to prevent unbounded memory usage (configurable)
    message_queue = asyncio.Queue(maxsize=settings.outgoing_queue_max)
    audio_chunks = asyncio.Queue()

    # Set up callback manager - THIS NOW HOLDS THE CONNECTION-SPECIFIC STATE
    callbacks = TranscriptionCallbacks(app, message_queue)

    # Assign callbacks to the AudioInputProcessor (global component)
    # These methods within callbacks will now operate on its *instance* state
    app.state.AudioInputProcessor.realtime_callback = callbacks.on_partial
    app.state.AudioInputProcessor.transcriber.potential_sentence_end = (
        callbacks.on_potential_sentence
    )
    app.state.AudioInputProcessor.transcriber.on_tts_allowed_to_synthesize = (
        callbacks.on_tts_allowed_to_synthesize
    )
    app.state.AudioInputProcessor.transcriber.potential_full_transcription_callback = (
        callbacks.on_potential_final
    )
    app.state.AudioInputProcessor.transcriber.potential_full_transcription_abort_callback = (
        callbacks.on_potential_abort
    )
    app.state.AudioInputProcessor.transcriber.full_transcription_callback = (
        callbacks.on_final
    )
    app.state.AudioInputProcessor.transcriber.before_final_sentence = (
        callbacks.on_before_final
    )
    app.state.AudioInputProcessor.recording_start_callback = (
        callbacks.on_recording_start
    )
    app.state.AudioInputProcessor.silence_active_callback = callbacks.on_silence_active

    # Assign callback to the SpeechPipelineManager (global component)
    # Only overwrite the global partial assistant callback if not already set to this instance
    # (basic guard for multi-client scenario; more robust solution would isolate per-connection pipeline)
    app.state.SpeechPipelineManager.on_partial_assistant_text = (
        callbacks.on_partial_assistant_text
    )

    # Create tasks for handling different responsibilities
    # Pass the 'callbacks' instance to tasks that need connection-specific state
    tasks = [
        asyncio.create_task(
            process_incoming_data(ws, app, audio_chunks, callbacks)
        ),  # Pass callbacks
        asyncio.create_task(
            app.state.AudioInputProcessor.process_chunk_queue(audio_chunks)
        ),
        asyncio.create_task(send_text_messages(ws, message_queue)),
        asyncio.create_task(
            send_tts_chunks(app, message_queue, callbacks)
        ),  # Pass callbacks
    ]

    try:
        # Wait for any task to complete (e.g., client disconnect)
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            if not task.done():
                task.cancel()
        # Await cancelled tasks to let them clean up if needed
        await asyncio.gather(*pending, return_exceptions=True)
    except Exception as e:
        logger.error(f"🖥️💥 {Colors.apply('ERROR').red} in WebSocket session: {repr(e)}")
    finally:
        logger.info("🖥️🧹 Cleaning up WebSocket tasks...")
        for task in tasks:
            if not task.done():
                task.cancel()
        # Ensure all tasks are awaited after cancellation
        # Use return_exceptions=True to prevent gather from stopping on first error during cleanup
        await asyncio.gather(*tasks, return_exceptions=True)
    callbacks.shutdown()
    if app.state.active_connections > 0:
        app.state.active_connections -= 1
    logger.info(
        f"🖥️❌ WebSocket session ended. Active connections: {app.state.active_connections}"
    )


# --------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------
if __name__ == "__main__":

    # Run the server without SSL
    if not USE_SSL:
        logger.info("🖥️▶️ Starting server without SSL.")
        # Correct module path for uvicorn (this file is serverV2.py)
        uvicorn.run("serverV2:app", host="0.0.0.0", port=8000, log_config=None)
    else:
        logger.info("🖥️🔒 Attempting to start server with SSL.")
        # Check if cert files exist
        cert_file = "127.0.0.1+1.pem"
        key_file = "127.0.0.1+1-key.pem"
        if not os.path.exists(cert_file) or not os.path.exists(key_file):
            logger.error(
                f"🖥️💥 SSL cert file ({cert_file}) or key file ({key_file}) not found."
            )
            logger.error("🖥️💥 Please generate them using mkcert:")
            logger.error(
                "🖥️💥   choco install mkcert"
            )  # Assuming Windows based on earlier check, adjust if needed
            logger.error("🖥️💥   mkcert -install")
            logger.error(
                "🖥️💥   mkcert 127.0.0.1 YOUR_LOCAL_IP"
            )  # Remind user to replace with actual IP if needed
            logger.error("🖥️💥 Exiting.")
            sys.exit(1)

        # Run the server with SSL
        logger.info(
            f"🖥️▶️ Starting server with SSL (cert: {cert_file}, key: {key_file})."
        )
        uvicorn.run(
            "serverV2:app",
            host="0.0.0.0",
            port=8000,
            log_config=None,
            ssl_certfile=cert_file,
            ssl_keyfile=key_file,
        )
