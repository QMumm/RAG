"""Every generation protocol supports standalone query rewriting as a separate task."""

from types import SimpleNamespace

import httpx
import pytest

from rag_learning.answer_format import ANSWER_INSTRUCTIONS, answer_user_content
from rag_learning.conversation import (
    REWRITE_INSTRUCTIONS,
    ConversationTurn,
    rewrite_user_content,
)
from rag_learning.providers import ProviderError, create_generator

PROTOCOLS = ["ollama", "openai", "openai_responses", "anthropic", "gemini"]
HISTORY = [ConversationTurn(question="RAG 包含哪些阶段？", answer="1. 索引阶段。2. 查询阶段。")]
QUESTION = "展开第二点。"
REWRITTEN = "展开介绍 RAG 的查询阶段。"


def generator(protocol):
    return create_generator(SimpleNamespace(
        generation_provider=protocol, generation_endpoint="https://provider.test/v1",
        generation_key="test-key", effective_generation_model="test-model",
    ))


def payload(protocol, text):
    if protocol == "ollama":
        return {"done": True, "done_reason": "stop", "message": {"content": text}}
    if protocol == "openai":
        return {"choices": [{"finish_reason": "stop", "message": {"content": text}}]}
    if protocol == "openai_responses":
        return {"status": "completed", "output": [{
            "type": "message", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": text}],
        }]}
    if protocol == "anthropic":
        return {"type": "message", "role": "assistant", "stop_reason": "end_turn",
                "content": [{"type": "text", "text": text}]}
    return {"candidates": [{"finishReason": "STOP", "content": {
        "role": "model", "parts": [{"text": text}],
    }}]}


def install_response(monkeypatch, protocol, raw, *, status=200, response_payload=None):
    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        return httpx.Response(
            status, request=httpx.Request("POST", url),
            json=payload(protocol, raw) if response_payload is None else response_payload,
        )

    monkeypatch.setattr("rag_learning.providers.httpx.post", post)
    return calls


def prompts(protocol, body):
    if protocol == "openai_responses":
        return body["input"][0]["content"], body["input"][1]["content"]
    if protocol == "anthropic":
        return body["system"], body["messages"][0]["content"]
    if protocol == "gemini":
        return (
            body["systemInstruction"]["parts"][0]["text"],
            body["contents"][0]["parts"][0]["text"],
        )
    return body["messages"][0]["content"], body["messages"][1]["content"]


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_rewrite_uses_a_separate_task_and_preserves_protocol_transport(monkeypatch, protocol):
    calls = install_response(monkeypatch, protocol, f'{{"question":"{REWRITTEN}"}}')
    model = generator(protocol)
    assert model.rewrite_query(QUESTION, HISTORY) == REWRITTEN
    assert len(calls) == 1
    url, request = calls[0]
    system, user = prompts(protocol, request["json"])
    assert system == REWRITE_INSTRUCTIONS
    assert system != ANSWER_INSTRUCTIONS
    assert user == rewrite_user_content(QUESTION, HISTORY)
    assert QUESTION in user and HISTORY[0].question in user and HISTORY[0].answer in user
    assert request["timeout"] == 180
    assert "test-key" not in url
    expected_suffix = {
        "ollama": "/api/chat", "openai": "/chat/completions",
        "openai_responses": "/responses", "anthropic": "/messages",
        "gemini": "/models/test-model:generateContent",
    }[protocol]
    assert url == "https://provider.test/v1" + expected_suffix
    if protocol == "anthropic":
        assert request["headers"]["x-api-key"] == "test-key"
        assert request["headers"]["anthropic-version"] == "2023-06-01"
        assert request["json"]["max_tokens"] == 2048
    elif protocol == "gemini":
        assert request["headers"] == {"x-goog-api-key": "test-key"}
    else:
        assert request["headers"] == {"Authorization": "Bearer test-key"}
    if protocol == "openai_responses":
        assert request["json"]["store"] is False
    if protocol in {"ollama", "openai_responses", "anthropic"}:
        assert request["json"]["stream"] is False


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_answer_generation_keeps_its_original_task_after_rewriting(monkeypatch, protocol):
    calls = install_response(monkeypatch, protocol, "原文回答 [1]。")
    assert generator(protocol).generate("问题", "当前证据") == "原文回答 [1]。"
    system, user = prompts(protocol, calls[0][1]["json"])
    assert system == ANSWER_INSTRUCTIONS
    assert user == answer_user_content("问题", "当前证据")


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("raw", [
    "不是 JSON", "null", "[]", "{}", '{"question":null}', '{"question":true}',
    '{"question":"  "}', '{"answer":"检索问题"}',
    '```json\n{"question":"检索问题"}\n```',
])
def test_rewrite_rejects_non_question_json_without_leaking_response(monkeypatch, protocol, raw):
    install_response(monkeypatch, protocol, raw)
    with pytest.raises(ProviderError) as captured:
        generator(protocol).rewrite_query(QUESTION, HISTORY)
    assert captured.value.category == "invalid_response"
    assert raw not in str(captured.value)


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_rewrite_rejects_partial_completion_before_accepting_valid_json(monkeypatch, protocol):
    response_payload = payload(protocol, '{"question":"看似完整的检索问题"}')
    if protocol == "ollama":
        response_payload["done"] = False
    elif protocol == "openai":
        response_payload["choices"][0]["finish_reason"] = "length"
    elif protocol == "openai_responses":
        response_payload["status"] = "incomplete"
    elif protocol == "anthropic":
        response_payload["stop_reason"] = "max_tokens"
    else:
        response_payload["candidates"][0]["finishReason"] = "MAX_TOKENS"
    install_response(monkeypatch, protocol, "", response_payload=response_payload)
    with pytest.raises(ProviderError) as captured:
        generator(protocol).rewrite_query(QUESTION, HISTORY)
    assert captured.value.category == "invalid_response"


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_rewrite_propagates_provider_authentication_failure(monkeypatch, protocol):
    install_response(monkeypatch, protocol, "private response", status=401)
    with pytest.raises(ProviderError) as captured:
        generator(protocol).rewrite_query(QUESTION, HISTORY)
    assert captured.value.category == "authentication"
    assert "private response" not in str(captured.value)
