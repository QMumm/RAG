"""Request correlation and structured metadata logs, without request content."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from time import perf_counter

logger = logging.getLogger(__name__)
_request_id: ContextVar[str | None] = ContextVar("rag_request_id", default=None)
_FIELDS = frozenset({
    "stage", "duration_ms", "error_type", "error_category", "method", "route",
    "status_code", "code",
})
_PROVIDER_CATEGORIES = frozenset({
    "timeout", "connection", "authentication", "rate_limit", "upstream",
    "invalid_response", "provider_error",
})


class JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "event": getattr(record, "event", "application_event"),
            "request_id": getattr(record, "request_id", None),
        }
        payload.update({key: getattr(record, key) for key in _FIELDS if hasattr(record, key)})
        # Exception messages, tracebacks and arbitrary LogRecord extras are deliberately omitted.
        return json.dumps(payload, ensure_ascii=False, allow_nan=False)


def configure_logging() -> None:
    """Install the application's JSON handler once, without changing root logging."""
    if not any(getattr(handler, "_rag_json", False) for handler in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        handler._rag_json = True
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def get_request_id() -> str | None:
    return _request_id.get()


@contextmanager
def request_id_context(request_id: str) -> Iterator[None]:
    token = _request_id.set(request_id)
    try:
        yield
    finally:
        _request_id.reset(token)


def log_event(event: str, *, level: int = logging.INFO, **fields: object) -> None:
    logger.log(level, event, extra={
        "event": event,
        "request_id": get_request_id(),
        **{key: value for key, value in fields.items() if key in _FIELDS},
    })


@contextmanager
def record_stage(stage: str) -> Iterator[None]:
    started = perf_counter()
    try:
        yield
    except Exception as exc:
        category = getattr(exc, "category", None)
        category_fields = (
            {"error_category": category}
            if isinstance(category, str) and category in _PROVIDER_CATEGORIES
            else {}
        )
        log_event(
            "stage_failed", level=logging.ERROR, stage=stage,
            duration_ms=round((perf_counter() - started) * 1000, 3),
            error_type=type(exc).__name__,
            **category_fields,
        )
        raise
    else:
        log_event(
            "stage_completed", stage=stage,
            duration_ms=round((perf_counter() - started) * 1000, 3),
        )
