"""Exercise cancellation at the ASGI send boundary without buffered HTTP clients."""

import asyncio
import logging
from threading import Event

import anyio
import pytest
from starlette.requests import ClientDisconnect
from test_service import make_service

from rag_learning.api import QueryRequest, _QueryStreamingResponse, create_app


@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
@pytest.mark.parametrize("cancel_response", [False, True])
def test_disconnect_closes_stream_before_response_returns(
    tmp_path, caplog, spec_version, cancel_response,
):
    service, _, _ = make_service(tmp_path)
    service.ingest("lesson.md", b"retrieval evidence")
    closed = []

    def upstream():
        try:
            yield "first"
            pytest.fail("A disconnected response must not consume more answer tokens")
        finally:
            closed.append(True)

    # Retain a reference so garbage collection cannot substitute for explicit closure.
    upstream_stream = upstream()

    class Generator:
        def generate_stream(self, question, context):
            return upstream_stream

    service.generator = Generator()
    service_streams = []
    query_stream = service.query_stream

    def retain_query_stream(*args, **kwargs):
        stream = query_stream(*args, **kwargs)
        service_streams.append(stream)
        return stream

    service.query_stream = retain_query_stream
    app = create_app(service)
    app.state.service = service
    endpoint = next(route.endpoint for route in app.routes if route.path == "/api/v1/query/stream")
    response = endpoint(QueryRequest(question="retrieval?"))
    caplog.set_level(logging.INFO, logger="rag_learning.observability")

    async def exercise_response():
        disconnected = anyio.Event()

        async def receive():
            await disconnected.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if b'"type": "delta"' in message.get("body", b""):
                if cancel_response:
                    request_scope.cancel()
                    await anyio.sleep_forever()
                if spec_version == "2.4":
                    raise OSError("client closed the connection")
                disconnected.set()
                await anyio.sleep_forever()

        with anyio.CancelScope() as request_scope:
            try:
                with anyio.fail_after(5):
                    await response(
                        {"type": "http", "asgi": {"spec_version": spec_version}}, receive, send,
                    )
            except ClientDisconnect:
                assert spec_version == "2.4"
        assert closed == [True]
        logs = [
            record for record in caplog.records
            if getattr(record, "event", None) == "stream_completed"
        ]
        assert len(logs) == 1
        assert logs[0].code == "CLIENT_DISCONNECTED"
        assert logs[0].request_id

    try:
        anyio.run(exercise_response)
    finally:
        for stream in service_streams:
            stream.close()
        upstream_stream.close()


def test_service_close_propagates_to_retained_upstream_iterator(tmp_path):
    service, _, _ = make_service(tmp_path)
    service.ingest("lesson.md", b"retrieval evidence")
    closed = []

    def upstream():
        try:
            yield "first"
            yield "second"
        finally:
            closed.append(True)

    upstream_stream = upstream()

    class Generator:
        def generate_stream(self, question, context):
            return upstream_stream

    service.generator = Generator()
    stream = service.query_stream("retrieval?")
    try:
        while next(stream)["type"] != "delta":
            pass
        stream.close()
        assert closed == [True]
    finally:
        stream.close()
        upstream_stream.close()


@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
def test_client_closing_after_done_keeps_successful_completion(tmp_path, caplog, spec_version):
    service, _, _ = make_service(tmp_path)
    app = create_app(service)
    app.state.service = service
    endpoint = next(route.endpoint for route in app.routes if route.path == "/api/v1/query/stream")
    response = endpoint(QueryRequest(question="retrieval?"))
    caplog.set_level(logging.INFO, logger="rag_learning.observability")

    async def exercise_response():
        disconnected = anyio.Event()

        async def receive():
            await disconnected.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if b'"type": "done"' in message.get("body", b""):
                # The browser cancels its reader as soon as the done frame arrives.
                if spec_version == "2.4":
                    raise OSError("client has received the final answer")
                disconnected.set()
                await anyio.sleep_forever()

        try:
            with anyio.fail_after(5):
                await response(
                    {"type": "http", "asgi": {"spec_version": spec_version}}, receive, send,
                )
        except ClientDisconnect:
            assert spec_version == "2.4"
        logs = [
            record for record in caplog.records
            if getattr(record, "event", None) == "stream_completed"
        ]
        assert len(logs) == 1
        assert logs[0].status_code == 200
        assert logs[0].code is None

    anyio.run(exercise_response)


def test_task_cancel_waits_for_active_next_before_closing_iterator(monkeypatch):
    entered = Event()
    release = Event()
    closing = Event()
    closed = []

    def events():
        try:
            entered.set()
            assert release.wait(timeout=5)
            yield 'data: {"type": "delta", "text": "first"}\n\n'
        finally:
            closed.append(True)

    stream = events()
    response = _QueryStreamingResponse(stream)
    close = response._events.close

    def tracked_close():
        closing.set()
        close()

    monkeypatch.setattr(response._events, "close", tracked_close)

    async def exercise_response():
        async def receive():
            await anyio.sleep_forever()

        async def send(message):
            pass

        task = asyncio.create_task(response(
            {"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send,
        ))
        assert await anyio.to_thread.run_sync(entered.wait, 2)
        task.cancel()
        # Wait until cleanup starts while the worker is still inside next().
        assert await anyio.to_thread.run_sync(closing.wait, 2)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)
        assert closing.is_set()
        assert closed == [True]

    try:
        anyio.run(exercise_response)
    finally:
        release.set()
        stream.close()
