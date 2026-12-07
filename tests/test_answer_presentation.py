"""Provider UI controls must not leak into knowledge-base answers or erase code."""

from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from test_service import make_service

from rag_learning.answer_format import clean_answer
from rag_learning.api import create_app
from rag_learning.providers import create_generator

PROTOCOLS = ["ollama", "openai", "openai_responses", "anthropic", "gemini"]
ANSWER = "RAG 有索引阶段和查询阶段。"
CONTROL = '<decision question="你希望我接下来做什么？"><option>继续</option></decision>'


def generation_payload(protocol, text):
    if protocol == "ollama":
        return {"done": True, "done_reason": "stop", "message": {"content": text}}
    if protocol == "openai":
        return {"choices": [{"finish_reason": "stop", "message": {"content": text}}]}
    if protocol == "openai_responses":
        return {"status": "completed", "output": [{
            "type": "message", "role": "assistant", "content": [
                {"type": "output_text", "text": text},
            ],
        }]}
    if protocol == "anthropic":
        return {"type": "message", "role": "assistant", "stop_reason": "end_turn", "content": [
            {"type": "text", "text": text},
        ]}
    return {"candidates": [{"finishReason": "STOP", "content": {
        "parts": [{"text": text}],
    }}]}


def install_generator(service, monkeypatch, protocol, answer):
    service.generator = create_generator(SimpleNamespace(
        generation_provider=protocol, generation_endpoint="https://provider.test/v1",
        generation_key="key", effective_generation_model="test",
    ))
    requests = []

    def post(url, **kwargs):
        requests.append(kwargs["json"])
        return httpx.Response(
            200, request=httpx.Request("POST", url), json=generation_payload(protocol, answer),
        )

    monkeypatch.setattr("rag_learning.providers.httpx.post", post)
    return requests


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("control", [
    CONTROL,
    '<decision question="你希望我接下来做什么？">',
    '<decision question="你希望我接下来做什么？" />',
])
def test_query_removes_unrequested_decision_controls(tmp_path, monkeypatch, protocol, control):
    service, _, _ = make_service(tmp_path)
    service.ingest("lesson.txt", ANSWER.encode())
    requests = install_generator(service, monkeypatch, protocol, f"{ANSWER}\n\n{control}")

    with TestClient(create_app(service)) as client:
        response = client.post("/api/v1/query", json={"question": "RAG 有哪些阶段？"})
    assert response.status_code == 200
    assert response.json()["answer"] == ANSWER
    assert response.json()["sources"][0]["filename"] == "lesson.txt"
    request = requests[0]
    if protocol == "openai_responses":
        instructions = request["input"][0]["content"]
    elif protocol == "anthropic":
        instructions = request["system"]
    elif protocol == "gemini":
        instructions = request["systemInstruction"]["parts"][0]["text"]
    else:
        assert request["messages"][0]["role"] == "system"
        instructions = request["messages"][0]["content"]
    assert "decision" in instructions
    assert "Markdown" in instructions
    assert "局部上下文" in instructions
    assert "不能仅因片段边界断句" in instructions
    assert "当前检索范围不能确认" in instructions
    assert "使用 [1]、[2] 这样的独立编号标记，与提供的来源编号对应" in instructions
    assert "有页码时写在编号旁" in instructions
    assert "不得编造来源编号、页码" in instructions
    assert ANSWER not in instructions


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_only_controls_are_a_safe_retryable_provider_error(tmp_path, monkeypatch, protocol):
    service, _, _ = make_service(tmp_path)
    service.ingest("lesson.txt", ANSWER.encode())
    install_generator(service, monkeypatch, protocol, CONTROL)
    with TestClient(create_app(service)) as client:
        response = client.post("/api/v1/query", json={"question": "RAG 有哪些阶段？"})
    assert response.status_code == 502
    assert response.json()["code"] == "PROVIDER_UNAVAILABLE"
    assert response.json()["request_id"] == response.headers["X-Request-ID"]
    assert "decision" not in response.text
    assert "answer" not in response.json()


@pytest.mark.parametrize("text,expected", [
    (f"{CONTROL}\n{ANSWER}", ANSWER),
    (f"第一段。{CONTROL}第二段。", "第一段。第二段。"),
    (f'<decision question="下一步？">\n{ANSWER}', ANSWER),
    (f'<decision question="下一步？"><option>继续</option>\n{ANSWER}', ANSWER),
    (f'<decision question="下一步？" />{ANSWER}', ANSWER),
    (f'<DECISION question="a > b">继续</DECISION>{ANSWER}', ANSWER),
    (f'<decision question="外层">{CONTROL}</decision>{ANSWER}', ANSWER),
    (f'<decision question="下一步？"><option>`继续`</option></decision>\n{ANSWER}', ANSWER),
    (f'```literal```\n{ANSWER}\n<decision question="下一步？">', f'```literal```\n{ANSWER}'),
])
def test_controls_do_not_erase_surrounding_answer(text, expected):
    assert clean_answer(text) == expected


@pytest.mark.parametrize("text", [
    '<article><h1>示例</h1><p>合法 HTML。</p></article>',
    '<decision id="business-rule">合法 XML。</decision>',
    '<decision title=" question=literal">合法 XML。</decision>',
    '<decision-widget question="合法组件？">内容</decision-widget>',
    f"行内示例：`{CONTROL}`。",
    f"行内示例：`` `{CONTROL}` ``。",
    f"```xml\n{CONTROL}\n```",
    f"~~~xml\n{CONTROL}\n~~~~",
    f"> ```xml\n> {CONTROL}\n> ```",
    f"```xml\n{CONTROL}",
    f"    {CONTROL}\n    缩进代码。",
    f"\t{CONTROL}\n\t缩进代码。",
    '&lt;decision question="下一步？"&gt;',
])
def test_markup_and_literal_code_examples_are_preserved(text):
    assert clean_answer(text) == text.strip()


def test_query_keeps_source_and_answer_code_example(tmp_path, monkeypatch):
    service, _, _ = make_service(tmp_path)
    source = f"交互标签的示例：\n```xml\n{CONTROL}\n```"
    service.ingest("controls.md", source.encode())
    answer = f"代码示例：`{CONTROL}`\n\n{CONTROL}"
    install_generator(service, monkeypatch, "openai", answer)
    with TestClient(create_app(service)) as client:
        response = client.post("/api/v1/query", json={"question": "交互标签示例是什么？"})
    assert response.status_code == 200
    assert response.json()["answer"] == f"代码示例：`{CONTROL}`"
    assert CONTROL in response.json()["sources"][0]["text"]
