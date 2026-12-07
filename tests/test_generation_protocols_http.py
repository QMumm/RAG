"""Native generation protocols survive the workbench and persisted RAG lifecycle."""

import httpx
import pytest
from fastapi.testclient import TestClient

from rag_learning.api import create_app, create_service
from rag_learning.config import Settings


@pytest.mark.parametrize("provider,suffix", [
    ("openai_responses", "/responses"),
    ("anthropic", "/messages"),
    ("gemini", "/models/native-chat:generateContent"),
])
def test_native_generation_is_tested_saved_queried_and_restored(
    tmp_path, monkeypatch, provider, suffix,
):
    generation_url = "https://generation.test/custom/v1"
    embedding_url = "https://embedding.test/v1"
    generation_key, embedding_key = "private-native-key", "private-embedding-key"
    answer_text = "The verification phrase is jade-seven."
    seen = []

    def post(url, **kwargs):
        body, headers = kwargs["json"], kwargs.get("headers", {})
        seen.append((url, headers, body))
        if url == embedding_url + "/embeddings":
            data = {"data": [
                {"index": index, "embedding": [1.0, 2.0, 3.0]}
                for index, _ in enumerate(body["input"])
            ]}
        elif provider == "openai_responses":
            data = {
                "status": "completed",
                "output": [{
                    "type": "message", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": answer_text}],
                }],
            }
        elif provider == "anthropic":
            data = {
                "type": "message", "role": "assistant", "stop_reason": "end_turn",
                "content": [{"type": "text", "text": answer_text}],
            }
        else:
            data = {"candidates": [{
                "finishReason": "STOP",
                "content": {"role": "model", "parts": [{"text": answer_text}]},
            }]}
        return httpx.Response(200, request=httpx.Request("POST", url), json=data)

    monkeypatch.setattr("rag_learning.providers.httpx.post", post)
    initial = Settings(
        data_dir=tmp_path, embedding_provider="openai", embedding_base_url=embedding_url,
        embedding_api_key=embedding_key, openai_embedding_model="fixed-embed",
    )
    service = create_service(initial)
    fingerprint = service.settings.embedding_fingerprint
    payload = {
        "generation": {
            "provider": provider, "base_url": generation_url, "model": "native-chat",
            "api_key": generation_key,
        },
        "embedding": {
            "provider": "openai", "base_url": embedding_url, "model": "fixed-embed",
            "api_key": embedding_key,
        },
    }

    def assert_private(response):
        assert generation_key not in response.text
        assert embedding_key not in response.text

    def assert_query(client, document_id):
        response = client.post(
            "/api/v1/query", json={"question": "What is the verification phrase?"},
        )
        assert response.status_code == 200
        assert_private(response)
        assert response.json()["answer"] == answer_text
        assert response.json()["sources"][0]["document_id"] == document_id

    with TestClient(create_app(service)) as client:
        for target in ("generation", "embedding"):
            probe = client.post(
                "/api/v1/model-settings/test", json={**payload, "target": target},
            )
            assert probe.status_code == 200
            assert probe.json()["target"] == target
            assert_private(probe)
        assert not (tmp_path / "model-settings.json").exists()
        saved = client.put("/api/v1/model-settings", json=payload)
        assert saved.status_code == 200
        assert_private(saved)
        assert saved.json()["index_requires_rebuild"] is False
        assert saved.json()["generation"]["provider"] == provider
        assert saved.json()["generation"]["api_key_configured"] is True
        assert service.settings.embedding_fingerprint == fingerprint
        uploaded = client.post(
            "/api/v1/documents",
            files={"file": ("evidence.txt", b"The verification phrase is jade-seven.")},
        )
        assert uploaded.status_code == 201
        document_id = uploaded.json()["document_id"]
        assert_query(client, document_id)

    # Restart from legacy defaults: the saved native protocol and both independent
    # credentials must still drive real adapters without invalidating the index.
    restored = create_service(Settings(data_dir=tmp_path))
    assert restored.settings.generation_provider == provider
    assert restored.settings.generation_endpoint == generation_url
    assert restored.settings.generation_key == generation_key
    assert restored.settings.effective_generation_model == "native-chat"
    assert restored.settings.embedding_key == embedding_key
    assert restored.settings.embedding_fingerprint == fingerprint
    with TestClient(create_app(restored)) as client:
        configuration = client.get("/api/v1/model-settings")
        assert_private(configuration)
        assert configuration.json()["index_requires_rebuild"] is False
        assert client.get("/health").json()["status"] == "ok"
        assert_query(client, document_id)

    generation_calls = [call for call in seen if call[0] != embedding_url + "/embeddings"]
    assert len(generation_calls) == 3
    for url, headers, body in seen:
        assert generation_key not in url and embedding_key not in url
        if url == embedding_url + "/embeddings":
            assert headers["Authorization"] == "Bearer " + embedding_key
            assert body["model"] == "fixed-embed"
        else:
            assert url == generation_url + suffix
            if provider == "openai_responses":
                assert headers["Authorization"] == "Bearer " + generation_key
                assert body["model"] == "native-chat"
                assert body["store"] is False
            elif provider == "anthropic":
                assert headers["x-api-key"] == generation_key
                assert headers["anthropic-version"] == "2023-06-01"
                assert body["model"] == "native-chat"
                assert "Authorization" not in headers
            else:
                assert headers["x-goog-api-key"] == generation_key
                assert "Authorization" not in headers

    # Both user questions used the saved native adapter with retrieved evidence.
    for _, _, body in generation_calls[1:]:
        if provider == "openai_responses":
            user_text = body["input"][-1]["content"]
        elif provider == "anthropic":
            user_text = body["messages"][-1]["content"]
        else:
            user_text = body["contents"][-1]["parts"][0]["text"]
        assert "jade-seven" in user_text
        assert "evidence.txt" in user_text
        assert "What is the verification phrase?" in user_text
