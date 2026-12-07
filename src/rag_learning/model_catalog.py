"""Bounded, read-only model discovery using the selected provider's protocol."""

from __future__ import annotations

import unicodedata
from time import monotonic

import httpx

from .config import DEFAULT_LOCAL_EMBEDDING_MODEL, _validate_endpoint
from .providers import _RESPONSE_ERRORS, _auth_headers, _provider_failure

_ALLOWED = {
    "generation": {"ollama", "openai", "openai_responses", "anthropic", "gemini"},
    "embedding": {"ollama", "openai", "fastembed"},
}
_MAX_PAGES = 5
_MAX_MODELS = 500
_BUDGET_SECONDS = 20


def _safe_string(value, api_key: str, *, limit: int = 512) -> str:
    if (
        not isinstance(value, str) or not value.strip() or value != value.strip()
        or len(value) > limit or any(unicodedata.category(c).startswith("C") for c in value)
        or (api_key and api_key in value)
    ):
        raise ValueError("Model catalog contains an invalid identifier or cursor")
    return value


def _page(payload, provider: str, api_key: str) -> tuple[list[str], str | None]:
    if not isinstance(payload, dict):
        raise ValueError("Model catalog response must be a JSON object")
    field = "models" if provider in {"ollama", "gemini"} else "data"
    rows = payload.get(field)
    if not isinstance(rows, list):
        raise ValueError("Model catalog response must contain a list")
    ids = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Model catalog entries must be JSON objects")
        model_id = _safe_string(row.get("name" if field == "models" else "id"), api_key)
        if provider == "gemini":
            methods = row.get("supportedGenerationMethods")
            if not isinstance(methods, list) or any(not isinstance(v, str) for v in methods):
                raise ValueError("Gemini model catalog must specify supported methods")
            if "generateContent" not in methods:
                continue
            model_id = _safe_string(model_id.removeprefix("models/"), api_key)
        ids.append(model_id)
    cursor = None
    if provider == "anthropic":
        has_more = payload.get("has_more")
        if not isinstance(has_more, bool):
            raise ValueError("Anthropic model catalog must specify pagination state")
        if has_more:
            cursor = _safe_string(payload.get("last_id"), api_key)
    elif provider == "gemini":
        token = payload.get("nextPageToken")
        if token is not None and token != "":
            cursor = _safe_string(token, api_key, limit=2048)
    return ids, cursor


def list_provider_models(
    provider: str, base_url: str, api_key: str, target: str,
) -> dict:
    """List IDs for one draft connection without changing settings or loading models."""
    if provider not in _ALLOWED.get(target, set()):
        raise ValueError("Model discovery is unsupported for this role and provider")
    if provider == "fastembed":
        return {"models": [{"id": DEFAULT_LOCAL_EMBEDDING_MODEL}], "truncated": False}
    base_url = base_url.strip().rstrip("/")
    _validate_endpoint(base_url, "MODEL_CATALOG")
    if api_key and api_key in base_url:
        raise ValueError("Model catalog address must not contain credentials")
    path = "/api/tags" if provider == "ollama" else "/models"
    headers = _auth_headers(api_key)
    params: dict[str, str | int] = {}
    if provider == "anthropic":
        headers = {"anthropic-version": "2023-06-01"}
        if api_key:
            headers["x-api-key"] = api_key
        params["limit"] = 100
    elif provider == "gemini":
        headers = {"x-goog-api-key": api_key} if api_key else {}
        params["pageSize"] = 100
    deadline = monotonic() + _BUDGET_SECONDS
    ids: set[str] = set()
    cursors: set[str] = set()
    truncated = False
    try:
        for page in range(_MAX_PAGES):
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise httpx.ReadTimeout("Model discovery exceeded its time budget")
            response = httpx.get(
                f"{base_url}{path}", headers=headers, params=params,
                timeout=remaining, follow_redirects=False,
            )
            if monotonic() > deadline:
                raise httpx.ReadTimeout("Model discovery exceeded its time budget")
            response.raise_for_status()
            page_ids, cursor = _page(response.json(), provider, api_key)
            for model_id in page_ids:
                if model_id not in ids:
                    if len(ids) == _MAX_MODELS:
                        truncated = True
                    else:
                        ids.add(model_id)
            if cursor is not None and cursor in cursors:
                raise ValueError("Model catalog repeated a pagination cursor")
            if truncated or cursor is None:
                break
            if len(ids) == _MAX_MODELS or page == _MAX_PAGES - 1:
                truncated = True
                break
            cursors.add(cursor)
            params["after_id" if provider == "anthropic" else "pageToken"] = cursor
    except _RESPONSE_ERRORS as exc:
        raise _provider_failure("Model discovery failed", exc) from exc
    return {"models": [{"id": model_id} for model_id in sorted(ids)], "truncated": truncated}
