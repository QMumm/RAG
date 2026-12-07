"""Native non-streaming Responses, Messages and generateContent adapters."""

from __future__ import annotations

from urllib.parse import quote

import httpx

from .providers import (
    _RESPONSE_ERRORS,
    _auth_headers,
    _generation_text,
    _GenerationTasks,
    _provider_failure,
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
