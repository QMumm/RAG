"""Native Responses, Messages and generateContent adapters (batch and SSE streaming)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from urllib.parse import quote

import httpx

from .providers import (
    _RESPONSE_ERRORS,
    _auth_headers,
    _generation_text,
    _GenerationTasks,
    _provider_failure,
    _sse_data,
)


def _object(value) -> dict:
    if not isinstance(value, dict):
        raise ValueError("Generation response must contain JSON objects")
    return value


def _items(value) -> list:
    if not isinstance(value, list):
        raise ValueError("Generation response must contain JSON arrays")
    return value


def _final_text(texts: list[str]) -> str:
    return _generation_text("\n".join(texts))


class OpenAIResponsesGenerator(_GenerationTasks):
    def __init__(self, base_url: str, api_key: str, model: str):
        self.base_url, self.api_key, self.model = base_url, api_key, model

    def _complete(self, system: str, user: str) -> str:
        try:
            response = httpx.post(
                f"{self.base_url}/responses", headers=_auth_headers(self.api_key),
                json={
                    "model": self.model, "store": False, "stream": False,
                    "input": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                },
                timeout=180,
            )
            response.raise_for_status()
            payload = _object(response.json())
            if payload.get("status") != "completed" or payload.get("error") is not None:
                raise ValueError("Responses generation did not complete")
            texts = []
            for raw_item in _items(payload.get("output")):
                item = _object(raw_item)
                if item.get("type") != "message":
                    continue
                if (
                    item.get("role") != "assistant"
                    or item.get("status", "completed") != "completed"
                ):
                    raise ValueError("Responses generation message is not final assistant text")
                for raw_block in _items(item.get("content")):
                    block = _object(raw_block)
                    if block.get("type") == "output_text":
                        texts.append(_generation_text(block.get("text")))
            return _final_text(texts)
        except _RESPONSE_ERRORS as exc:
            raise _provider_failure("Responses generation failed", exc) from exc

    def _complete_stream(self, system: str, user: str) -> Iterator[str]:
        try:
            with httpx.stream(
                "POST",
                f"{self.base_url}/responses",
                headers=_auth_headers(self.api_key),
                json={
                    "model": self.model, "store": False, "stream": True,
                    "input": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                },
                timeout=180,
            ) as response:
                if response.status_code >= 400:
                    response.read()
                    response.raise_for_status()
                saw_text = False
                completed = False
                for data in _sse_data(response.iter_lines()):
                    if data == "[DONE]":
                        break
                    payload = _object(json.loads(data))
                    event_type = payload.get("type")
                    if event_type == "response.output_text.delta":
                        delta = payload.get("delta")
                        if isinstance(delta, str) and delta:
                            if delta.strip():
                                saw_text = True
                            yield delta
                    elif event_type == "response.completed":
                        resp = _object(payload.get("response"))
                        if resp.get("status") != "completed" or resp.get("error") is not None:
                            raise ValueError("Responses generation did not complete")
                        completed = True
                        break
                    elif event_type in {"response.failed", "response.incomplete", "error"}:
                        raise ValueError("Responses generation did not complete")
                if not saw_text or not completed:
                    raise ValueError("Responses generation did not complete")
        except _RESPONSE_ERRORS as exc:
            raise _provider_failure("Responses generation failed", exc) from exc


class AnthropicGenerator(_GenerationTasks):
    def __init__(self, base_url: str, api_key: str, model: str):
        self.base_url, self.api_key, self.model = base_url, api_key, model

    def _complete(self, system: str, user: str) -> str:
        try:
            headers = {"anthropic-version": "2023-06-01"}
            if self.api_key:
                headers["x-api-key"] = self.api_key
            response = httpx.post(
                f"{self.base_url}/messages", headers=headers,
                json={
                    "model": self.model, "system": system, "max_tokens": 2048,
                    "messages": [{
                        "role": "user", "content": user,
                    }],
                    "stream": False,
                },
                timeout=180,
            )
            response.raise_for_status()
            payload = _object(response.json())
            if (
                payload.get("type") != "message" or payload.get("role") != "assistant"
                or payload.get("stop_reason") not in {"end_turn", "stop_sequence"}
                or payload.get("error") is not None
            ):
                raise ValueError("Messages generation did not complete")
            texts = []
            for raw_block in _items(payload.get("content")):
                block = _object(raw_block)
                if block.get("type") == "text":
                    texts.append(_generation_text(block.get("text")))
            return _final_text(texts)
        except _RESPONSE_ERRORS as exc:
            raise _provider_failure("Messages generation failed", exc) from exc

    def _complete_stream(self, system: str, user: str) -> Iterator[str]:
        try:
            headers = {"anthropic-version": "2023-06-01"}
            if self.api_key:
                headers["x-api-key"] = self.api_key
            with httpx.stream(
                "POST",
                f"{self.base_url}/messages",
                headers=headers,
                json={
                    "model": self.model, "system": system, "max_tokens": 2048,
                    "messages": [{"role": "user", "content": user}],
                    "stream": True,
                },
                timeout=180,
            ) as response:
                if response.status_code >= 400:
                    response.read()
                    response.raise_for_status()
                saw_text = False
                stop_reason = None
                completed = False
                for data in _sse_data(response.iter_lines()):
                    payload = _object(json.loads(data))
                    event_type = payload.get("type")
                    if event_type == "content_block_delta":
                        delta = _object(payload.get("delta"))
                        if delta.get("type") == "text_delta":
                            text = delta.get("text")
                            if isinstance(text, str) and text:
                                if text.strip():
                                    saw_text = True
                                yield text
                    elif event_type == "message_delta":
                        delta = _object(payload.get("delta"))
                        if "stop_reason" in delta:
                            stop_reason = delta["stop_reason"]
                    elif event_type == "error":
                        raise ValueError("Messages generation did not complete")
                    elif event_type == "message_stop":
                        completed = True
                        break
                if (
                    not saw_text or not completed
                    or stop_reason not in {"end_turn", "stop_sequence"}
                ):
                    raise ValueError("Messages generation did not complete")
        except _RESPONSE_ERRORS as exc:
            raise _provider_failure("Messages generation failed", exc) from exc


class GeminiGenerator(_GenerationTasks):
    def __init__(self, base_url: str, api_key: str, model: str):
        self.base_url, self.api_key, self.model = base_url, api_key, model

    def _complete(self, system: str, user: str) -> str:
        try:
            model_id = self.model.removeprefix("models/")
            if not model_id.strip():
                raise ValueError("Gemini model ID must not be empty")
            response = httpx.post(
                f"{self.base_url}/models/{quote(model_id, safe='')}:generateContent",
                headers={"x-goog-api-key": self.api_key} if self.api_key else {},
                json={
                    "systemInstruction": {"parts": [{"text": system}]},
                    "contents": [{
                        "role": "user", "parts": [{
                            "text": user,
                        }],
                    }],
                },
                timeout=180,
            )
            response.raise_for_status()
            payload = _object(response.json())
            feedback = payload.get("promptFeedback")
            if (
                payload.get("error") is not None
                or (feedback is not None and _object(feedback).get("blockReason"))
            ):
                raise ValueError("generateContent generation was blocked")
            candidates = _items(payload.get("candidates"))
            candidate = _object(candidates[0])
            if candidate.get("finishReason") != "STOP":
                raise ValueError("generateContent generation did not complete")
            content = _object(candidate.get("content"))
            texts = []
            for raw_part in _items(content.get("parts")):
                part = _object(raw_part)
                if "thought" in part and not isinstance(part["thought"], bool):
                    raise ValueError("generateContent thought metadata must be boolean")
                if part.get("thought") is True:
                    continue
                if "text" in part:
                    texts.append(_generation_text(part["text"]))
            return _final_text(texts)
        except _RESPONSE_ERRORS as exc:
            raise _provider_failure("generateContent generation failed", exc) from exc

    def _complete_stream(self, system: str, user: str) -> Iterator[str]:
        try:
            model_id = self.model.removeprefix("models/")
            if not model_id.strip():
                raise ValueError("Gemini model ID must not be empty")
            with httpx.stream(
                "POST",
                f"{self.base_url}/models/{quote(model_id, safe='')}:streamGenerateContent",
                params={"alt": "sse"},
                headers={"x-goog-api-key": self.api_key} if self.api_key else {},
                json={
                    "systemInstruction": {"parts": [{"text": system}]},
                    "contents": [{"role": "user", "parts": [{"text": user}]}],
                },
                timeout=180,
            ) as response:
                if response.status_code >= 400:
                    response.read()
                    response.raise_for_status()
                saw_text = False
                finish_reason = None
                for data in _sse_data(response.iter_lines()):
                    payload = _object(json.loads(data))
                    feedback = payload.get("promptFeedback")
                    if (
                        payload.get("error") is not None
                        or (feedback is not None and _object(feedback).get("blockReason"))
                    ):
                        raise ValueError("generateContent generation was blocked")
                    candidates = payload.get("candidates")
                    if not candidates:
                        continue
                    candidate = _object(_items(candidates)[0])
                    if candidate.get("finishReason") is not None:
                        finish_reason = candidate["finishReason"]
                        if finish_reason != "STOP":
                            raise ValueError("generateContent generation did not complete")
                    content = candidate.get("content")
                    if content is None:
                        if finish_reason == "STOP":
                            break
                        continue
                    for raw_part in _items(_object(content).get("parts", [])):
                        part = _object(raw_part)
                        if "thought" in part and not isinstance(part["thought"], bool):
                            raise ValueError("generateContent thought metadata must be boolean")
                        if part.get("thought") is True:
                            continue
                        if "text" in part and isinstance(part["text"], str) and part["text"]:
                            if part["text"].strip():
                                saw_text = True
                            yield part["text"]
                    if finish_reason == "STOP":
                        break
                if not saw_text or finish_reason != "STOP":
                    raise ValueError("generateContent generation did not complete")
        except _RESPONSE_ERRORS as exc:
            raise _provider_failure("generateContent generation failed", exc) from exc
