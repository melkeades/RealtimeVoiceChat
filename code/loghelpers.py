import logging
from typing import Optional

# Centralized emoji/prefix mapping for consistent logging styles
EMOJI_DOMAIN = {
    "server": "🖥️",
    "quick_tts": "🗣️👄🚀",
    "final_tts": "🗣️👄🔄",
    "pipeline": "🗣️🧵",
    "abort": "🛑",
    "error": "💥",
}

EMOJI_STATUS = {
    "start": "▶️",
    "done": "✅",
    "abort": "❌",
    "skip": "⏭️",
    "waiting": "⏳",
}


def build_log_message(
    domain: str,
    message: str,
    *,
    gen_id: Optional[int] = None,
    status: Optional[str] = None,
    extra: Optional[str] = None,
) -> str:
    parts = []
    dom = EMOJI_DOMAIN.get(domain, domain)
    parts.append(dom)
    if status:
        parts.append(EMOJI_STATUS.get(status, status))
    if gen_id is not None:
        parts.append(f"[Gen {gen_id}]")
    parts.append(message)
    if extra:
        parts.append(extra)
    return " ".join(parts)


def log(
    logger: logging.Logger,
    level: str,
    domain: str,
    message: str,
    *,
    gen_id: Optional[int] = None,
    status: Optional[str] = None,
    extra: Optional[str] = None,
):
    msg = build_log_message(domain, message, gen_id=gen_id, status=status, extra=extra)
    log_fn = getattr(logger, level, logger.info)
    log_fn(msg)


def log_info(logger: logging.Logger, domain: str, message: str, **kw):
    log(logger, "info", domain, message, **kw)


def log_debug(logger: logging.Logger, domain: str, message: str, **kw):
    log(logger, "debug", domain, message, **kw)


def log_warning(logger: logging.Logger, domain: str, message: str, **kw):
    log(logger, "warning", domain, message, **kw)


def log_error(logger: logging.Logger, domain: str, message: str, **kw):
    log(logger, "error", domain, message, **kw)
