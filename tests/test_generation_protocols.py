"""Native generation protocols use their own payloads and accept only final text."""

import json
from types import SimpleNamespace

import httpx
import pytest

from rag_learning.providers import ProviderError, create_generator

PROTOCOLS = ["openai_responses", "anthropic", "gemini"]


def generator(protocol, model="test-model", key="test-key"):
    return create_generator(SimpleNamespace(
        generation_provider=protocol, generation_endpoint="https://provider.test/v1",
        generation_key=key, effective_generation_model=model,
    ))


def successful_payload(protocol):
    if protocol == "openai_responses":
        return {"status": "completed", "output": [
            {"type": "reasoning", "summary": [{"text": "private reasoning"}]},
            {"type": "message", "role": "assistant", "status": "completed", "content": [
                {"type": "output_text", "text": "first"},
                {"type": "refusal", "refusal": "not answer text"},
                {"type": "output_text", "text": "second"},
            ]},
            {"type": "function_call", "arguments": "private tool output"},
        ]}
    if protocol == "anthropic":
        return {"type": "message", "role": "assistant", "stop_reason": "end_turn", "content": [
            {"type": "thinking", "thinking": "private reasoning"},
            {"type": "text", "text": "first"},
            {"type": "tool_use", "input": {"text": "private tool output"}},
            {"type": "text", "text": "second"},
        ]}
    return {"candidates": [
        {"finishReason": "STOP", "content": {"role": "model", "parts": [
            {"text": "private reasoning", "thought": True}, {"text": "first"},
            {"functionCall": {"name": "private tool output"}}, {"text": "second"},
        ]}},
        {"finishReason": "STOP", "content": {"parts": [{"text": "other candidate"}]}},
    ]}


def respond(monkeypatch, payload, status=200):
    seen = []

    def post(url, **kwargs):
        seen.append((url, kwargs))
        return httpx.Response(status, request=httpx.Request("POST", url), json=payload)

    monkeypatch.setattr("rag_learning.providers.httpx.post", post)
    return seen


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_protocol_request_and_final_text(monkeypatch, protocol):
    seen = respond(monkeypatch, successful_payload(protocol))
    assert generator(protocol).generate("question", "evidence") == "first\nsecond"
    assert len(seen) == 1
    url, kwargs = seen[0]
    payload, headers = kwargs["json"], kwargs["headers"]
    assert kwargs["timeout"] == 180
    assert "test-key" not in url
    if protocol == "openai_responses":
        assert url == "https://provider.test/v1/responses"
        assert headers == {"Authorization": "Bearer test-key"}
        assert payload["model"] == "test-model"
        assert payload["store"] is False
        assert payload["stream"] is False
        assert [item["role"] for item in payload["input"]] == ["system", "user"]
        assert "evidence" in payload["input"][1]["content"]
        assert "question" in payload["input"][1]["content"]
        assert "temperature" not in payload
    elif protocol == "anthropic":
        assert url == "https://provider.test/v1/messages"
        assert headers == {"x-api-key": "test-key", "anthropic-version": "2023-06-01"}
        assert payload["model"] == "test-model"
        assert payload["max_tokens"] == 2048
        assert payload["stream"] is False
        assert isinstance(payload["system"], str)
        assert [item["role"] for item in payload["messages"]] == ["user"]
        assert "evidence" in payload["messages"][0]["content"]
        assert "question" in payload["messages"][0]["content"]
    else:
        assert url == "https://provider.test/v1/models/test-model:generateContent"
        assert headers == {"x-goog-api-key": "test-key"}
        assert isinstance(payload["systemInstruction"]["parts"][0]["text"], str)
        assert payload["contents"][0]["role"] == "user"
        assert "evidence" in payload["contents"][0]["parts"][0]["text"]
        assert "question" in payload["contents"][0]["parts"][0]["text"]
        assert "model" not in payload


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_no_auth_header_for_unauthenticated_compatible_services(monkeypatch, protocol):
    seen = respond(monkeypatch, successful_payload(protocol))
    assert generator(protocol, key="").generate("question", "evidence")
    headers = seen[0][1]["headers"]
    assert "Authorization" not in headers
    assert "x-api-key" not in headers
    assert "x-goog-api-key" not in headers


@pytest.mark.parametrize("model,encoded", [
    ("models/gemini-2.5-flash", "gemini-2.5-flash"),
    ("custom/model ?#%:name", "custom%2Fmodel%20%3F%23%25%3Aname"),
])
def test_gemini_model_path_is_encoded_once(monkeypatch, model, encoded):
    seen = respond(monkeypatch, successful_payload("gemini"))
    assert generator("gemini", model=model).generate("question", "evidence")
    assert seen[0][0] == f"https://provider.test/v1/models/{encoded}:generateContent"


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("bad_root", [None, [], 1, True, "fake text", '{"content":"fake"}'])
def test_root_must_be_a_json_object(monkeypatch, protocol, bad_root):
    respond(monkeypatch, bad_root)
    with pytest.raises(ProviderError) as captured:
        generator(protocol).generate("question", "evidence")
    assert captured.value.category == "invalid_response"


@pytest.mark.parametrize("protocol,payload", [
    ("openai_responses", {"status": "failed", "output": []}),
    ("openai_responses", {**successful_payload("openai_responses"), "status": "incomplete"}),
    ("openai_responses", {**successful_payload("openai_responses"), "error": {"message": "bad"}}),
    ("openai_responses", {"status": "completed", "output": "fake text"}),
    ("openai_responses", {"status": "completed", "output": [{
        "type": "message", "role": "assistant", "content": "fake text",
    }]}),
    ("openai_responses", {"status": "completed", "output": [{
        "type": "message", "role": "assistant", "status": "incomplete", "content": [
            {"type": "output_text", "text": "partial"},
        ],
    }]}),
    ("openai_responses", {"status": "completed", "output": [{
        "type": "message", "role": "assistant", "content": [
            {"type": "output_text", "text": {"text": "fake"}},
        ],
    }]}),
    ("openai_responses", {"status": "completed", "output": [{
        "type": "message", "role": "assistant", "content": [
            {"type": "refusal", "refusal": "blocked"},
        ],
    }]}),
    ("anthropic", {**successful_payload("anthropic"), "stop_reason": "refusal"}),
    ("anthropic", {**successful_payload("anthropic"), "stop_reason": "max_tokens"}),
    ("anthropic", {"type": "error", "error": {"message": "upstream error"}}),
    ("anthropic", {"type": "message", "role": "assistant", "content": "fake text"}),
    ("anthropic", {"type": "message", "role": "assistant", "stop_reason": "end_turn",
                   "content": [{"type": "text", "text": 42}]}),
    ("anthropic", {"type": "message", "role": "assistant", "stop_reason": "end_turn",
                   "content": [{"type": "thinking", "thinking": "hidden"}]}),
    ("gemini", {**successful_payload("gemini"), "promptFeedback": {"blockReason": "SAFETY"}}),
    ("gemini", {"candidates": [{"finishReason": "SAFETY", "content": {
        "parts": [{"text": "blocked"}],
    }}]}),
    ("gemini", {"candidates": [{"finishReason": "MAX_TOKENS", "content": {
        "parts": [{"text": "partial"}],
    }}]}),
    ("gemini", {"candidates": "fake text"}),
    ("gemini", {"candidates": [{"finishReason": "STOP", "content": {"parts": "fake"}}]}),
    ("gemini", {"candidates": [{"finishReason": "STOP", "content": {
        "parts": [{"text": "hidden", "thought": True}],
    }}]}),
    ("gemini", {"candidates": [{"finishReason": "STOP", "content": {
        "parts": [{"text": ["fake"]}],
    }}]}),
])
def test_blocked_incomplete_and_malformed_responses_fail(monkeypatch, protocol, payload):
    respond(monkeypatch, payload)
    with pytest.raises(ProviderError) as captured:
        generator(protocol).generate("question", "evidence")
    assert captured.value.category == "invalid_response"


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("failure,category,code", [
    (401, "authentication", "authentication"), (429, "rate_limit", "rate_limit"),
    (503, "upstream", "upstream"), (404, "upstream", "model_not_found"),
    ("timeout", "timeout", "timeout"), ("connection", "connection", "connection"),
])
def test_native_protocols_preserve_safe_error_classification(
    monkeypatch, caplog, protocol, failure, category, code,
):
    if isinstance(failure, int):
        respond(monkeypatch, {"error": {
            "code": "model_not_found" if failure == 404 else None,
            "message": "private-key at private-provider.test",
        }}, failure)
    else:
        def fail(*args, **kwargs):
            error = httpx.ReadTimeout if failure == "timeout" else httpx.ConnectError
            raise error("private-key at private-provider.test")

        monkeypatch.setattr("rag_learning.providers.httpx.post", fail)
    with pytest.raises(ProviderError) as captured:
        generator(protocol).generate("question", "evidence")
    error = captured.value
    assert error.category == category
    assert error.error_code == code
    assert error.upstream_status == (failure if isinstance(failure, int) else None)
    assert "private-key" not in caplog.text


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_invalid_json_is_wrapped(monkeypatch, protocol):
    response = httpx.Response(200, request=httpx.Request("POST", "https://provider.test"),
                              text="not JSON")
    monkeypatch.setattr("rag_learning.providers.httpx.post", lambda *args, **kwargs: response)
    with pytest.raises(ProviderError) as captured:
        generator(protocol).generate("question", "evidence")
    assert captured.value.category == "invalid_response"
    assert isinstance(captured.value.__cause__, json.JSONDecodeError)


def test_generator_factory_rejects_unknown_protocol_without_network(monkeypatch):
    monkeypatch.setattr("rag_learning.providers.httpx.post", lambda *args, **kwargs: pytest.fail())
    with pytest.raises(ValueError, match="Unsupported generation provider"):
        generator("unknown")
