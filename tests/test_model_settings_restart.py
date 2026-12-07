"""Real SQLite/Chroma storage survives saved model changes across service restarts."""

from fastapi.testclient import TestClient

from rag_learning.api import create_app, create_service
from rag_learning.config import Settings
from rag_learning.providers import NoOpReranker


class DimensionedEmbedder:
    def __init__(self, settings):
        self.fingerprint = settings.embedding_fingerprint
        self.dimension = 5 if settings.effective_embedding_model == "replacement-embed" else 3

    def embed(self, texts):
        return [[1.0] * self.dimension for _ in texts]


class LocalGenerator:
    def generate(self, question, context):
        return "The indexed lesson explains retrieval."


def test_saved_endpoint_and_model_change_preserves_old_index_until_rebuild_across_restarts(
    tmp_path, monkeypatch,
):
    monkeypatch.setattr(
        "rag_learning.api.create_providers",
        lambda settings: (DimensionedEmbedder(settings), LocalGenerator(), NoOpReranker()),
    )
    monkeypatch.setattr("rag_learning.service.create_embedder", DimensionedEmbedder)
    initial_settings = Settings(data_dir=tmp_path)
    first = create_service(initial_settings)

    with TestClient(create_app(first)) as client:
        uploaded = client.post(
            "/api/v1/documents",
            files={"file": ("lesson.txt", b"Retrieval finds evidence in the indexed lesson.")},
        )
        assert uploaded.status_code == 201
        document_id = uploaded.json()["document_id"]
        original_count = first.vector_store.count()
        original_fingerprint = first.repository.get_index_fingerprint()
        original_collection = first.vector_store._collection.name
        payload = client.get("/api/v1/model-settings").json()
        payload.pop("index_requires_rebuild")
        for connection in payload.values():
            connection.pop("api_key_configured")
        payload["embedding"].update(
            provider="openai", base_url="http://127.0.0.1:9183/v1",
            model="replacement-embed", api_key="restart-test-key",
        )
        saved = client.put("/api/v1/model-settings", json=payload)
        assert saved.status_code == 200
        assert saved.json()["index_requires_rebuild"] is True
        assert "restart-test-key" not in saved.text
        assert first.vector_store.count() == original_count
        assert first.repository.get_index_fingerprint() == original_fingerprint

    # Supplying the original defaults must still pick up the saved endpoint,
    # model and credential, while reopening the original three-dimensional index.
    restarted = create_service(initial_settings)
    assert restarted.settings.embedding_endpoint == "http://127.0.0.1:9183/v1"
    assert restarted.settings.embedding_key == "restart-test-key"
    assert restarted.settings.effective_embedding_model == "replacement-embed"
    assert restarted.embedder.dimension == 5
    assert restarted.vector_store._collection.name == original_collection
    assert restarted.vector_store.count() == original_count
    assert restarted.repository.get_index_fingerprint() == original_fingerprint

    with TestClient(create_app(restarted)) as client:
        assert client.get("/health").json()["status"] == "needs_rebuild"
        blocked = client.post("/api/v1/query", json={"question": "retrieval"})
        assert blocked.status_code == 409
        assert blocked.json()["code"] == "INDEX_REBUILD_REQUIRED"
        rebuilt = client.post("/api/v1/index/rebuild")
        assert rebuilt.status_code == 200
        assert rebuilt.json()["chunks_reembedded"] == original_count
        assert restarted.repository.get_index_collection_name() != original_collection
        answer = client.post("/api/v1/query", json={"question": "retrieval"})
        assert answer.status_code == 200
        assert answer.json()["sources"][0]["document_id"] == document_id

    # Reopen once more: the committed collection pointer must select the new
    # five-dimensional vectors, so a real Chroma query cannot mix dimensions.
    final = create_service(initial_settings)
    assert final.repository.get_index_collection_name() == final.vector_store._collection.name
    assert final.repository.get_index_fingerprint() == final.settings.embedding_fingerprint
    assert final.vector_store.count() == original_count
    with TestClient(create_app(final)) as client:
        assert client.get("/health").json()["status"] == "ok"
        answer = client.post("/api/v1/query", json={"question": "retrieval"})
        assert answer.status_code == 200
        assert answer.json()["sources"][0]["document_id"] == document_id
