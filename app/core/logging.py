import contextvars
import json
import logging
import re
from datetime import datetime, timezone

request_id_ctx: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9\-_\.=]+", re.IGNORECASE)
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+\b")
_KEY_RE = re.compile(r"(gsk_|hf_|sk-)[A-Za-z0-9\-_]{8,}", re.IGNORECASE)


def redact_sensitive(text: str) -> str:
    """Redact bearer tokens, JWTs, and API keys from log strings."""
    if not text:
        return ""
    masked = _BEARER_RE.sub(r"\1[REDACTED]", text)
    masked = _JWT_RE.sub("[JWT_REDACTED]", masked)
    masked = _KEY_RE.sub(r"\1[REDACTED]", masked)
    return masked


class RedactingJsonFormatter(logging.Formatter):
    """Structured JSON formatter with automatic credential redaction."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": request_id_ctx.get("-"),
            "message": redact_sensitive(record.getMessage()),
        }
        if record.exc_info:
            payload["exception"] = redact_sensitive(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root logger once with redacting structured JSON output."""
    root = logging.getLogger()
    if getattr(root, "_askdrip_configured", False):
        return
    handler = logging.StreamHandler()
    handler.setFormatter(RedactingJsonFormatter())
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)
    root._askdrip_configured = True
