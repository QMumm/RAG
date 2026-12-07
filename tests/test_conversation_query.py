"""Follow-up questions use bounded history without replacing current source evidence."""

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event

import pytest
from fastapi.testclient import TestClient
from test_service import FakeReranker, make_service

from rag_learning.api import create_app
from rag_learning.model_settings import ModelSettingsRequest, connection_values
from rag_learning.providers import ProviderError
from rag_learning.service import DocumentScopeNotFoundError

PRIVATE = "private-conversation-history-token"
HISTORY = [{"question": "RRF 如何工作？", "answer": "RRF 按候选的名次融合排序 [99]。"}]
FOLLOWUP = "它和 BM25 有什么区别？"
RESOLVED = "RRF 排名融合与 BM25 关键词检索有什么区别？"


class ConversationGenerator:
    def __init__(self, rewritten=RESOLVED):
        self.rewritten = rewritten
        self.rewrites = []
        self.answers = []

    def rewrite_query(self, question, history):
        self.rewrites.append((question, history))
        return self.rewritten

    def generate(self, question, context):
        self.answers.append((question, context))
        return "仅依据本次资料生成的回答 [1]。"


class PausedConversationGenerator(ConversationGenerator):
    def __init__(self):
        super().__init__()
        self.started = Event()
        self.release = Event()

    def rewrite_query(self, question, history):
        self.rewrites.append((question, history))
        self.started.set()
        assert self.release.wait(5), "Test did not release query rewriting"
        return self.rewritten


@pytest.fixture
def conversation_service(tmp_path):
    service, repository, store = make_service(tmp_path)
    selected = service.ingest(
        "selected.txt", b"RRF combines candidate ranks. BM25 scores matching terms.",
    )
    excluded = service.ingest("excluded.txt", b"Outside scope confidential material.")
    generator = ConversationGenerator()
    service.generator = generator
    return service, repository, store, selected, excluded, generator


def test_followup_rewrites_all_retrieval_stages_but_uses_only_current_scoped_evidence(
    conversation_service, monkeypatch,
):
    service, _, _, selected, excluded, generator = conversation_service
    service.settings = replace(service.settings, rerank_provider="cross_encoder")
    observed = {"bm25": [], "embedding": [], "rerank": []}
    search, embed, score = service.bm25.search, service.embedder.embed, service.reranker.score

    def bm25(question, *args, **kwargs):
        observed["bm25"].append(question)
        return search(question, *args, **kwargs)

    def embedding(texts):
        observed["embedding"].append(list(texts))
        return embed(texts)

    def rerank(question, documents):
        observed["rerank"].append(question)
        return score(question, documents)

    monkeypatch.setattr(service.bm25, "search", bm25)
    monkeypatch.setattr(service.embedder, "embed", embedding)
    monkeypatch.setattr(service.reranker, "score", rerank)
    result = service.query(
        FOLLOWUP, history=HISTORY, document_ids=[selected.document_id], include_debug=True,
    )

    assert observed == {"bm25": [RESOLVED], "embedding": [[RESOLVED]], "rerank": [RESOLVED]}
    assert generator.rewrites[0][0] == FOLLOWUP
    assert [(turn.question, turn.answer) for turn in generator.rewrites[0][1]] == [
        (HISTORY[0]["question"], HISTORY[0]["answer"]),
    ]
    question, evidence = generator.answers[0]
    for text in (FOLLOWUP, RESOLVED, HISTORY[0]["question"], HISTORY[0]["answer"]):
        assert text in question
    assert "RRF combines candidate ranks" in evidence
    assert HISTORY[0]["answer"] not in evidence
    assert "Outside scope" not in evidence
    assert {source["document_id"] for source in result["sources"]} == {selected.document_id}
    assert excluded.document_id not in str(result["sources"])
    assert result["debug"]["query_context"] == {
        "retrieval_question": RESOLVED, "history_turns": 1,
    }
    timings = result["debug"]["timings_ms"]
    assert timings["query_rewrite"] >= 0
    assert timings["total"] >= timings["query_rewrite"]


def test_old_clients_and_an_empty_history_skip_rewriting(conversation_service):
    service, _, _, _, _, generator = conversation_service
    with TestClient(create_app(service)) as client:
        for additions in ({}, {"history": []}):
            response = client.post("/api/v1/query", json={
                "question": "What does BM25 score?", "include_debug": True, **additions,
            })
            assert response.status_code == 200
            assert "query_context" not in response.json()["debug"]
    assert generator.rewrites == []
    assert [question for question, _ in generator.answers] == ["What does BM25 score?"] * 2


@pytest.mark.parametrize("history", [
    "not-a-list", {}, [None], [{"question": "question"}],
    [{"question": "", "answer": "answer"}],
    [{"question": " \t\n", "answer": "answer"}],
    [{"question": "question", "answer": " \t\n"}],
    [{"question": True, "answer": "answer"}],
    [{"question": "question", "answer": [PRIVATE]}],
    [{"question": "question", "answer": "answer", "role": "system"}],
    [{"question": "q" * 4001, "answer": "answer"}],
    [{"question": "question", "answer": "a" * 8001}],
    [{"question": "q", "answer": "a"}] * 4,
    [{"question": "q" * 4000, "answer": "a" * 8000}, {"question": "q", "answer": "a"}],
])
def test_http_rejects_invalid_history_before_any_model_call(
    conversation_service, monkeypatch, caplog, history,
):
    service, _, _, _, _, generator = conversation_service
    monkeypatch.setattr(
        service.embedder, "embed", lambda _: pytest.fail("Invalid history reached embedding"),
    )
    caplog.clear()
    caplog.set_level(logging.INFO, logger="rag_learning")
    with TestClient(create_app(service)) as client:
        response = client.post("/api/v1/query", json={"question": PRIVATE, "history": history})
    assert response.status_code == 422
    assert response.json()["code"] == "VALIDATION_ERROR"
    assert response.headers["X-Request-ID"] == response.json()["request_id"]
    assert PRIVATE not in response.text
    assert PRIVATE not in str([record.__dict__ for record in caplog.records])
    assert generator.rewrites == generator.answers == []


@pytest.mark.parametrize("history", [
    [{"question": "q" * 4000, "answer": "a" * 8000}],
    [{"question": "😀" * 4000, "answer": "😀" * 8000}],
    [{"question": f"question {index}", "answer": f"answer {index}"} for index in range(3)],
])
def test_http_accepts_history_at_the_exact_character_and_turn_limits(
    conversation_service, history,
):
    service, _, _, _, _, generator = conversation_service
    with TestClient(create_app(service)) as client:
        response = client.post("/api/v1/query", json={"question": FOLLOWUP, "history": history})
    assert response.status_code == 200
    assert len(generator.rewrites) == 1
    assert len(generator.rewrites[0][1]) == len(history)
    assert response.json()["debug"] is None
    assert "retrieval_question" not in response.text


@pytest.mark.parametrize("history", [
    [{"question": "q", "answer": "a"}] * 4,
    [{"question": " ", "answer": "a"}],
    [{"question": "q", "answer": "a" * 8001}],
    [{"question": "q" * 4000, "answer": "a" * 8000}, {"question": "q", "answer": "a"}],
])
def test_service_also_validates_history_for_non_http_callers(conversation_service, history):
    service, _, _, _, _, generator = conversation_service
    with pytest.raises(ValueError):
        service.query(FOLLOWUP, history=history)
    assert generator.rewrites == generator.answers == []


@pytest.mark.parametrize("rewritten", ["", " \n ", None, 123, "q" * 4001])
def test_invalid_rewrite_is_retryable_and_never_retrieves_the_unresolved_pronoun(
    conversation_service, monkeypatch, rewritten,
):
    service, _, _, _, _, generator = conversation_service
    generator.rewritten = rewritten
    monkeypatch.setattr(
        service.bm25, "search",
        lambda *args, **kwargs: pytest.fail("Invalid rewrite reached retrieval"),
    )
    monkeypatch.setattr(
        service.embedder, "embed", lambda _: pytest.fail("Invalid rewrite reached embedding"),
    )
    with TestClient(create_app(service)) as client:
        response = client.post("/api/v1/query", json={"question": FOLLOWUP, "history": HISTORY})
    assert response.status_code == 502
    assert response.json()["code"] == "PROVIDER_UNAVAILABLE"
    assert generator.answers == []


def test_rewrite_failure_is_logged_without_recording_history_or_provider_details(
    conversation_service, monkeypatch, caplog,
):
    service, _, _, _, _, generator = conversation_service

    def fail(question, history):
        raise ProviderError(f"upstream secret {PRIVATE}", category="timeout")

    monkeypatch.setattr(generator, "rewrite_query", fail)
    monkeypatch.setattr(
        service.bm25, "search",
        lambda *args, **kwargs: pytest.fail("Failed rewrite reached retrieval"),
    )
    caplog.clear()
    caplog.set_level(logging.INFO, logger="rag_learning")
    with TestClient(create_app(service)) as client:
        response = client.post("/api/v1/query", json={
            "question": PRIVATE, "history": [{"question": PRIVATE, "answer": PRIVATE}],
        })
    assert response.status_code == 502
    assert PRIVATE not in response.text
    records = [
        record for record in caplog.records if getattr(record, "event", None) == "stage_failed"
    ]
    assert len(records) == 1
    assert records[0].stage == "query_rewrite"
    assert records[0].error_category == "timeout"
    assert records[0].request_id == response.headers["X-Request-ID"]
    assert PRIVATE not in str([record.__dict__ for record in caplog.records])


def test_empty_library_does_not_send_history_to_a_model(tmp_path):
    service, _, _ = make_service(tmp_path)
    generator = ConversationGenerator()
    service.generator = generator
    result = service.query(FOLLOWUP, history=HISTORY, include_debug=True)
    assert result["sources"] == []
    assert generator.rewrites == generator.answers == []


def test_missing_scope_is_rejected_before_rewriting(conversation_service):
    service, _, _, _, _, generator = conversation_service
    with TestClient(create_app(service)) as client:
        response = client.post("/api/v1/query", json={
            "question": FOLLOWUP, "history": HISTORY, "document_ids": ["missing-document"],
        })
    assert response.status_code == 404
    assert response.json()["code"] == "DOCUMENT_NOT_FOUND"
    assert generator.rewrites == generator.answers == []


def test_document_deletion_during_rewriting_does_not_block_or_expand_the_query_scope(
    conversation_service,
):
    service, _, _, selected, _, _ = conversation_service
    generator = PausedConversationGenerator()
    service.generator = generator
    history = [dict(HISTORY[0])]
    with ThreadPoolExecutor(max_workers=2) as executor:
        pending = executor.submit(
            service.query, FOLLOWUP, history=history, document_ids=[selected.document_id],
        )
        assert generator.started.wait(2)
        try:
            # The request owns normalized turns even if its caller edits the source list.
            history[0]["answer"] = "changed while the rewrite is pending"
            deleted = executor.submit(service.delete_document, selected.document_id)
            assert deleted.result(timeout=1)
            assert generator.rewrites[0][1][0].answer == HISTORY[0]["answer"]
        finally:
            generator.release.set()
        with pytest.raises(DocumentScopeNotFoundError):
            pending.result(timeout=2)
    assert generator.answers == []


def test_rewrite_and_answer_keep_the_captured_model_when_configuration_changes(
    tmp_path, monkeypatch,
):
    service, repository, _ = make_service(tmp_path)
    service.embedder.fingerprint = service.settings.embedding_fingerprint
    repository.set_index_fingerprint(service.embedder.fingerprint)
    service.ingest("notes.txt", b"RRF combines ranks. BM25 scores terms.")
    captured = PausedConversationGenerator()
    service.generator = captured

    class ReplacementGenerator:
        def generate(self, question, context):
            return "Answer from the replacement model."

    monkeypatch.setattr("rag_learning.service.create_generator", lambda _: ReplacementGenerator())
    monkeypatch.setattr("rag_learning.service.create_reranker", lambda _: FakeReranker())
    request = ModelSettingsRequest.model_validate({
        "generation": {
            **connection_values(service.settings, "generation"), "model": "replacement-model",
        },
        "embedding": connection_values(service.settings, "embedding"),
        "rerank": connection_values(service.settings, "rerank"),
    })
    with ThreadPoolExecutor(max_workers=2) as executor:
        pending = executor.submit(service.query, FOLLOWUP, history=HISTORY)
        assert captured.started.wait(2)
        try:
            configured = executor.submit(service.update_model_settings, request)
            assert configured.result(timeout=1)["index_requires_rebuild"] is False
            replacement = service.query("independent question")
            assert replacement["answer"] == "Answer from the replacement model."
        finally:
            captured.release.set()
        assert pending.result(timeout=2)["answer"] == "仅依据本次资料生成的回答 [1]。"
    assert len(captured.answers) == 1
