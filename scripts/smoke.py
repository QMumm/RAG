"""Exercise a running RAG backend with real providers and a disposable document.

Start an isolated backend first (PowerShell):
    $env:DATA_DIR = Join-Path $env:TEMP "rag-smoke-data"
    ./.venv/Scripts/python.exe -m uvicorn main:app --host 127.0.0.1
Then, in another terminal:
    ./.venv/Scripts/python.exe scripts/smoke.py

The default refuses a nonempty knowledge base because rebuilding affects its index.
Only documents created by this run are eligible for cleanup.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import uuid
from collections.abc import Callable
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen


class SmokeError(RuntimeError):
    """An actionable smoke-check failure."""


class Client:
    def __init__(self, base_url: str, timeout: float):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def request(
        self, method: str, route: str, *, data: bytes | None = None,
        content_type: str = "application/json", expected: int = 200,
    ) -> Any:
        request = Request(
            self.base_url + route, data=data, method=method,
            headers={"Content-Type": content_type, "Accept": "application/json"},
        )
        started = time.perf_counter()
        try:
            with urlopen(request, timeout=self.timeout) as response:
                if response.status != expected:
                    raise SmokeError(f"{method} {route}: expected HTTP {expected}")
                body = response.read()
                return json.loads(body) if body else None
        except HTTPError as exc:
            hints = {
                409: "Index needs rebuilding; use a fresh, isolated DATA_DIR for this check.",
                413: "Upload limit is too small for the smoke document.",
                502: "Check Ollama/provider availability, installed models and credentials.",
                503: "Check backend startup and local storage, then retry.",
            }
            hint = hints.get(exc.code, "Inspect the backend log for this request.")
            raise SmokeError(f"{method} {route}: HTTP {exc.code}. {hint}") from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise SmokeError(
                f"{method} {route}: connection failed or timed out after "
                f"{time.perf_counter() - started:.1f}s. Start the backend and check its address; "
                "increase --timeout for a model's first load."
            ) from exc
        except (ValueError, UnicodeError) as exc:
            raise SmokeError(f"{method} {route}: backend returned invalid JSON") from exc


def _documents(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list) or any(
        not isinstance(item, dict) or not isinstance(item.get("document_id"), str)
        or not isinstance(item.get("filename"), str)
        for item in value
    ):
        raise SmokeError("Document listing has an unexpected response shape")
    return value


def _healthy(value: Any) -> None:
    if not isinstance(value, dict) or value.get("status") != "ok":
        raise SmokeError("Backend index is not ready; use a fresh, isolated DATA_DIR")
    if any(
        not isinstance(value.get(key), int) or value[key] < 0
        for key in ("documents", "chunks", "indexed_vectors")
    ):
        raise SmokeError("Health check has missing or invalid document/index counts")
    if value.get("chunks") != value.get("indexed_vectors"):
        raise SmokeError("Health check reports different chunk and vector counts")


def _check_query(value: Any, document_id: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not isinstance(value.get("answer"), str):
        raise SmokeError("Query did not return an answer")
    if not value["answer"].strip():
        raise SmokeError("Generation provider returned an empty answer")
    sources = value.get("sources")
    if not isinstance(sources, list) or not any(
        isinstance(source, dict) and source.get("document_id") == document_id
        for source in sources
    ):
        raise SmokeError("Query did not cite the temporary smoke document")
    debug = value.get("debug")
    stages = debug.get("stages") if isinstance(debug, dict) else None
    if not isinstance(stages, dict) or any(
        not isinstance(stages.get(stage), list) for stage in ("bm25", "vector", "rrf", "rerank")
    ):
        raise SmokeError("Query did not return the requested retrieval diagnostics")
    return debug


def run_smoke(
    client: Client, *, allow_existing: bool = False, emit: Callable[[str], None] = print,
) -> None:
    def step(label: str, operation: Callable[[], Any]) -> Any:
        started = time.perf_counter()
        result = operation()
        emit(f"PASS {label} ({time.perf_counter() - started:.2f}s)")
        return result

    health = step("health", lambda: client.request("GET", "/health"))
    _healthy(health)
    existing = _documents(client.request("GET", "/api/v1/documents"))
    original_ids = {item["document_id"] for item in existing}
    if existing and not allow_existing:
        raise SmokeError(
            "Knowledge base is nonempty. Start a backend with an isolated DATA_DIR, or use "
            "--allow-existing-documents to explicitly rebuild the existing index."
        )
    marker = uuid.uuid4().hex
    filename = f"rag-smoke-{marker}.txt"
    text = (
        f"RAG 冒烟测试 {marker}。这份临时资料的校验口令是青竹七号。"
        "RAG 包括检索和生成两个阶段。该文档只用于验证上传、检索、回答和索引重建。"
    ).encode()
    boundary = f"rag-smoke-{uuid.uuid4().hex}"
    multipart = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
        f'filename="{filename}"\r\nContent-Type: text/plain; charset=utf-8\r\n\r\n'
    ).encode() + text + f"\r\n--{boundary}--\r\n".encode()
    document_id: str | None = None
    upload_attempted = False
    failure: BaseException | None = None
    try:
        upload_attempted = True
        uploaded = step("upload", lambda: client.request(
            "POST", "/api/v1/documents", data=multipart,
            content_type=f"multipart/form-data; boundary={boundary}", expected=201,
        ))
        if (
            not isinstance(uploaded, dict) or uploaded.get("filename") != filename
            or not isinstance(uploaded.get("document_id"), str)
            or uploaded["document_id"] in original_ids
        ):
            raise SmokeError("Upload response did not identify a new smoke document")
        document_id = uploaded["document_id"]
        payload = json.dumps({
            "question": f"测试资料 {marker} 的校验口令是什么？", "include_debug": True, "top_k": 5,
        }).encode()
        result = step("query with diagnostics", lambda: client.request(
            "POST", "/api/v1/query", data=payload,
        ))
        debug = _check_query(result, document_id)
        emit("Provider timings (ms): " + json.dumps(debug.get("timings_ms", {}), sort_keys=True))
        rebuilt = step("rebuild index", lambda: client.request("POST", "/api/v1/index/rebuild"))
        if (
            not isinstance(rebuilt, dict) or rebuilt.get("status") != "ok"
            or not isinstance(rebuilt.get("chunks_reembedded"), int)
            or rebuilt["chunks_reembedded"] < 1
        ):
            raise SmokeError("Rebuild did not report a nonempty successful index")
        result = step("query after rebuild", lambda: client.request(
            "POST", "/api/v1/query", data=payload,
        ))
        _check_query(result, document_id)
    except BaseException as exc:
        failure = exc
    finally:
        if upload_attempted:
            try:
                # Also discover a committed upload whose HTTP response was lost or timed out.
                current = _documents(client.request("GET", "/api/v1/documents"))
                cleanup_ids = {
                    item["document_id"] for item in current
                    if item["filename"] == filename and item["document_id"] not in original_ids
                }
                if document_id is not None:
                    cleanup_ids.add(document_id)
                for cleanup_id in cleanup_ids:
                    step("delete smoke document", lambda target=cleanup_id: client.request(
                        "DELETE", "/api/v1/documents/" + quote(target, safe=""), expected=204,
                    ))
                remaining = _documents(client.request("GET", "/api/v1/documents"))
                remaining_ids = {item["document_id"] for item in remaining}
                if cleanup_ids & remaining_ids or not original_ids <= remaining_ids:
                    raise SmokeError("Document cleanup/preservation verification failed")
                _healthy(step("health after cleanup", lambda: client.request("GET", "/health")))
                emit("PASS temporary document cleanup; original documents preserved")
            except Exception as cleanup_error:
                message = (
                    f"Cleanup failed for {filename}: {cleanup_error}. "
                    "Inspect the document list after pending backend requests finish."
                )
                if failure is None:
                    failure = SmokeError(message)
                else:
                    emit("ERROR " + message)
    if failure is not None:
        raise failure
    emit("PASS smoke workflow completed using the backend's configured providers")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--timeout", type=float, default=180,
        help="Timeout per request in seconds (default: 180)",
    )
    parser.add_argument(
        "--allow-existing-documents", action="store_true",
        help="Allow rebuilding existing documents; only this run's temporary document is deleted",
    )
    args = parser.parse_args(argv)
    url = urlsplit(args.base_url)
    if (
        url.scheme not in {"http", "https"} or not url.netloc or url.username or url.password
        or url.query or url.fragment
    ):
        parser.error("--base-url must be an HTTP(S) URL without credentials, query or fragment")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a positive finite number")
    try:
        run_smoke(Client(args.base_url, args.timeout), allow_existing=args.allow_existing_documents)
    except (SmokeError, KeyboardInterrupt) as exc:
        print(f"FAIL {exc or 'interrupted; cleanup was attempted'}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
