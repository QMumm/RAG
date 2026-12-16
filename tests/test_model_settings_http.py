"""Exercise model settings through HTTP without opening local network sockets."""

from types import SimpleNamespace

from fastapi.testclient import TestClient

from rag_learning.api import create_app, create_service
from rag_learning.config import Settings


def test_separate_model_ports_and_keys_work_through_real_http_adapters_and_storage(
    tmp_path, monkeypatch,
):
    seen = []
    chat_url, embed_url = "http://127.0.0.1:1234/v1", "http://127.0.0.1:9123/v1"
    service = create_service(Settings(data_dir=tmp_path))

    def post(url, **kwargs):
        body = kwargs["json"]
        role = "generation" if url.endswith("/chat/completions") else "embedding"
        seen.append((role, url, kwargs.get("headers", {}).get("Authorization"), body))
        if role == "generation":
            payload = {"choices": [{"message": {"content": "Retrieval uses indexed evidence."}}]}
        else:
            payload = {"data": [
                {"index": index, "embedding": [1.0, 2.0, 3.0]}
                for index, _ in enumerate(body["input"])
            ]}
        return SimpleNamespace(
            status_code=200,
            raise_for_status=lambda: None,
            json=lambda: payload,
        )

    monkeypatch.setattr("rag_learning.providers.httpx.post", post)
    payload = {
        "generation": {
            "provider": "openai", "base_url": chat_url, "model": "local-chat",
            "api_key": "test-chat-key",
        },
        "embedding": {
            "provider": "openai", "base_url": embed_url, "model": "local-embed",
            "clear_api_key": True,
        },
    }
    with TestClient(create_app(service)) as client:
        for target in ("generation", "embedding"):
            probe = client.post("/api/v1/model-settings/test", json={**payload, "target": target})
            assert probe.status_code == 200
            assert probe.json()["target"] == target
        assert not (tmp_path / "model-settings.json").exists()
        assert client.put("/api/v1/model-settings", json=payload).status_code == 200
        assert client.post("/api/v1/index/rebuild").status_code == 200
        uploaded = client.post(
            "/api/v1/documents",
            files={"file": ("evidence.txt", b"Retrieval uses indexed evidence.")},
        )
        assert uploaded.status_code == 201
        answer = client.post("/api/v1/query", json={"question": "How does retrieval work?"})
        assert answer.status_code == 200
        assert answer.json()["answer"] == "Retrieval uses indexed evidence."
        assert answer.json()["sources"][0]["filename"] == "evidence.txt"

    assert seen
    for role, url, authorization, body in seen:
        if role == "generation":
            assert url == chat_url + "/chat/completions"
            assert authorization == "Bearer test-chat-key"
            assert body["model"] == "local-chat"
        else:
            assert url == embed_url + "/embeddings"
            assert authorization is None
            assert body["model"] == "local-embed"
