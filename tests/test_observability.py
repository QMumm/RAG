"""Check correlation scopes and the exact JSON emitted by the application logger."""

import io
import json
import logging
import sys

import pytest

from rag_learning.ingestion import DocumentParseError, parse_document
from rag_learning.observability import (
    JsonLogFormatter,
    configure_logging,
    get_request_id,
    log_event,
    logger,
    record_stage,
    request_id_context,
)


def test_nested_request_scopes_restore_context_even_after_failure():
    assert get_request_id() is None
    with request_id_context("outer"):
        with pytest.raises(ValueError):
            with request_id_context("inner"):
                assert get_request_id() == "inner"
                raise ValueError("private input")
        assert get_request_id() == "outer"
    assert get_request_id() is None


def test_formatter_omits_messages_tracebacks_and_unapproved_fields():
    try:
        raise ValueError("private exception text")
    except ValueError:
        record = logger.makeRecord(
            logger.name, logging.ERROR, __file__, 1, "private log message", (), sys.exc_info(),
            extra={
                "event": "stage_failed", "request_id": "request-test", "stage": "embedding",
                "error_type": "ValueError", "duration_ms": 2.5,
                "question": "private question", "api_key": "private credential",
            },
        )
    encoded = JsonLogFormatter().format(record)
    result = json.loads(encoded)
    assert result["request_id"] == "request-test"
    assert result["stage"] == "embedding"
    assert result["error_type"] == "ValueError"
    assert result["duration_ms"] == 2.5
    assert "private" not in encoded
    assert set(result) == {
        "timestamp", "level", "event", "request_id", "stage", "error_type", "duration_ms",
    }


def test_event_extra_fields_are_filtered_before_logging(caplog):
    caplog.set_level(logging.INFO, logger=logger.name)
    with request_id_context("request-filtered"):
        log_event("request_completed", method="GET", question="private question")
    record = caplog.records[-1]
    assert record.request_id == "request-filtered"
    assert record.method == "GET"
    assert not hasattr(record, "question")


def test_stage_rethrows_original_exception_and_logs_without_context(caplog):
    caplog.set_level(logging.INFO, logger=logger.name)
    original = OSError("private disk path")
    with pytest.raises(OSError) as error:
        with record_stage("vector_write"):
            raise original
    assert error.value is original
    record = caplog.records[-1]
    assert record.request_id is None
    assert record.event == "stage_failed"
    assert record.error_type == "OSError"
    assert record.exc_info is None
    assert "private disk path" not in str(record.__dict__)


def test_configuring_logger_more_than_once_does_not_duplicate_json_handlers():
    configure_logging()
    configure_logging()
    assert sum(bool(getattr(handler, "_rag_json", False)) for handler in logger.handlers) == 1


@pytest.mark.parametrize("filename,target", [
    ("private.pdf", "pypdf.PdfReader"), ("private.docx", "docx.Document"),
])
def test_parser_error_does_not_echo_underlying_exception(filename, target, monkeypatch):
    original = ValueError("private document excerpt and local path")
    content = b"private document bytes"
    if filename.endswith(".docx"):
        from docx import Document

        output = io.BytesIO()
        Document().save(output)
        # Pass the archive preflight so this exercises the parser's own failure.
        content = output.getvalue()

    def fail(*args):
        raise original

    monkeypatch.setattr(target, fail)
    with pytest.raises(DocumentParseError) as error:
        parse_document(filename, content)
    assert "private" not in str(error.value)
    assert error.value.__cause__ is original


def test_openapi_describes_the_error_envelope_including_validation_errors():
    from rag_learning.api import create_app

    schema = create_app().openapi()
    responses = schema["paths"]["/api/v1/query"]["post"]["responses"]
    for status in ("422", "default"):
        assert responses[status]["content"]["application/json"]["schema"] == {
            "$ref": "#/components/schemas/ErrorResponse",
        }
    model = schema["components"]["schemas"]["ErrorResponse"]
    assert set(model["required"]) == {"detail", "code", "request_id"}
