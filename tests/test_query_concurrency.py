"""Slow answer generation must not block a replacement query or index operations."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

from test_service import FakeReranker, make_service

from rag_learning.model_settings import ModelSettingsRequest, connection_values


class PausedGenerator:
    def __init__(self):
        self.started = Event()
        self.release = Event()

    def generate(self, question, context):
        if question == "original question":
            self.started.set()
            assert self.release.wait(5), "Test did not release the original generator"
        return f"answer: {question}"


def test_replacement_query_completes_while_original_generation_is_still_pending(tmp_path):
    service, _, _ = make_service(tmp_path)
    service.ingest("notes.txt", b"retrieval evidence for both questions")
    generator = PausedGenerator()
    service.generator = generator

    with ThreadPoolExecutor(max_workers=2) as executor:
        original = executor.submit(service.query, "original question", include_debug=True)
        assert generator.started.wait(2)
        try:
            replacement = executor.submit(service.query, "edited question", include_debug=True)
            result = replacement.result(timeout=1)
            assert result["answer"] == "answer: edited question"
            assert result["sources"][0]["filename"] == "notes.txt"
            assert not original.done()
        finally:
            generator.release.set()
        assert original.result(timeout=2)["answer"] == "answer: original question"


def test_pending_answer_keeps_its_evidence_snapshot_when_the_document_is_deleted(tmp_path):
    service, _, _ = make_service(tmp_path)
    document = service.ingest("notes.txt", b"original retrieval evidence")
    generator = PausedGenerator()
    service.generator = generator

    with ThreadPoolExecutor(max_workers=2) as executor:
        original = executor.submit(service.query, "original question", include_debug=True)
        assert generator.started.wait(2)
        try:
            deleted = executor.submit(service.delete_document, document.document_id)
            assert deleted.result(timeout=1)
            assert service.health()["chunks"] == 0
            assert service.query("edited question")["sources"] == []
        finally:
            generator.release.set()
        result = original.result(timeout=2)

    assert result["sources"][0]["document_id"] == document.document_id
    assert "original retrieval evidence" in result["sources"][0]["text"]
    assert result["debug"]["candidate_counts"]["final"] == 1
    assert result["debug"]["timings_ms"]["generation"] >= 0
    assert service.health()["status"] == "ok"


def test_pending_answer_keeps_its_model_and_scores_when_settings_change(tmp_path, monkeypatch):
    service, repository, _ = make_service(tmp_path)
    service.embedder.fingerprint = service.settings.embedding_fingerprint
    repository.set_index_fingerprint(service.embedder.fingerprint)
    service.ingest("notes.txt", b"retrieval evidence used by both model configurations")
    generator = PausedGenerator()
    service.generator = generator

    class ReplacementGenerator:
        def generate(self, question, context):
            return "answer from replacement model"

    monkeypatch.setattr("rag_learning.service.create_generator", lambda _: ReplacementGenerator())
    monkeypatch.setattr("rag_learning.service.create_reranker", lambda _: FakeReranker())
    request = ModelSettingsRequest.model_validate({
        "generation": {
            **connection_values(service.settings, "generation"), "model": "replacement-model",
        },
        "embedding": connection_values(service.settings, "embedding"),
        "rerank": {"provider": "cross_encoder", "model": "fake-local-reranker"},
    })

    with ThreadPoolExecutor(max_workers=2) as executor:
        original = executor.submit(service.query, "original question", include_debug=True)
        assert generator.started.wait(2)
        try:
            configured = executor.submit(service.update_model_settings, request)
            assert configured.result(timeout=1)["index_requires_rebuild"] is False
            replacement = service.query("edited question", include_debug=True)
            assert replacement["answer"] == "answer from replacement model"
            assert replacement["debug"]["rerank_enabled"] is True
        finally:
            generator.release.set()
        result = original.result(timeout=2)

    assert result["answer"] == "answer: original question"
    assert result["debug"]["rerank_enabled"] is False
    assert result["sources"][0]["score"] == result["debug"]["stages"]["rrf"][0]["score"]
    assert result["sources"][0]["score"] != replacement["sources"][0]["score"]
