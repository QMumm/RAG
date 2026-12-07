"""Discover provider model IDs without generating text, persisting or leaking keys."""

import httpx
import pytest

from rag_learning.model_catalog import list_provider_models
from rag_learning.providers import ProviderError

BASE_URL = "https://provider.test/v1"
KEY = "private-test-key"


def install_transport(monkeypatch, handler):
    seen = []
    client = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False)

    def get(url, **kwargs):
        seen.append((url, kwargs))
        assert kwargs.pop("follow_redirects") is False
        assert 0 < kwargs["timeout"] <= 20
        return client.get(url, **kwargs)

    monkeypatch.setattr("rag_learning.model_catalog.httpx.get", get)
    return seen


@pytest.mark.parametrize("provider,target,path,body", [
    ("openai", "generation", "/v1/models", {"data": [{"id": "z"}, {"id": "a"}]}),
    ("openai_responses", "generation", "/v1/models", {"data": [{"id": "z"}, {"id": "a"}]}),
    ("openai", "embedding", "/v1/models", {"data": [{"id": "z"}, {"id": "a"}]}),
    ("ollama", "generation", "/v1/api/tags", {"models": [{"name": "z"}, {"name": "a"}]}),
    ("ollama", "embedding", "/v1/api/tags", {"models": [{"name": "z"}, {"name": "a"}]}),
])
def test_model_ids_are_sorted_deduplicated_and_only_metadata_returned(
    monkeypatch, provider, target, path, body,
):
    def handler(request):
        assert request.method == "GET"
        assert request.url.path == path
        assert request.headers["authorization"] == f"Bearer {KEY}"
        assert KEY not in str(request.url)
        items = body.get("data", body.get("models"))
        items.append(dict(items[0], private=KEY))
        return httpx.Response(200, json=dict(body, private=KEY))

    seen = install_transport(monkeypatch, handler)
    assert list_provider_models(provider, BASE_URL, KEY, target) == {
        "models": [{"id": "a"}, {"id": "z"}], "truncated": False,
    }
    assert len(seen) == 1


@pytest.mark.parametrize("provider,body", [
    ("openai", {"data": []}), ("ollama", {"models": []}),
    ("anthropic", {"data": [], "has_more": False}), ("gemini", {"models": []}),
])
def test_empty_model_list_is_valid(monkeypatch, provider, body):
    install_transport(monkeypatch, lambda request: httpx.Response(200, json=body))
    assert list_provider_models(provider, BASE_URL, "", "generation") == {
        "models": [], "truncated": False,
    }


def test_anthropic_paginates_only_using_same_url_and_after_id(monkeypatch):
    pages = [
        {"data": [{"id": "b"}], "has_more": True, "last_id": "b",
         "next": "https://attacker.test/models"},
        {"data": [{"id": "a"}, {"id": "b"}], "has_more": False},
    ]

    def handler(request):
        assert request.url.host == "provider.test"
        assert request.url.path == "/v1/models"
        assert request.headers["x-api-key"] == KEY
        assert request.headers["anthropic-version"] == "2023-06-01"
        assert "authorization" not in request.headers
        assert request.url.params["limit"] == "100"
        if len(pages) == 1:
            assert request.url.params["after_id"] == "b"
        else:
            assert "after_id" not in request.url.params
        return httpx.Response(200, json=pages.pop(0))

    seen = install_transport(monkeypatch, handler)
    assert list_provider_models("anthropic", BASE_URL, KEY, "generation") == {
        "models": [{"id": "a"}, {"id": "b"}], "truncated": False,
    }
    assert len(seen) == 2


def test_gemini_paginates_filters_generation_and_strips_one_model_prefix(monkeypatch):
    pages = [
        {"models": [
            {"name": "models/gemini-z", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/embed", "supportedGenerationMethods": ["embedContent"]},
        ], "nextPageToken": "opaque+/=cursor"},
        {"models": [
            {"name": "models/gemini-a", "supportedGenerationMethods": ["generateContent"]},
            {"name": "models/gemini-z", "supportedGenerationMethods": ["generateContent"]},
        ]},
    ]

    def handler(request):
        assert request.url.path == "/v1/models"
        assert request.headers["x-goog-api-key"] == KEY
        assert "authorization" not in request.headers
        assert request.url.params["pageSize"] == "100"
        assert KEY not in str(request.url)
        if len(pages) == 1:
            assert request.url.params["pageToken"] == "opaque+/=cursor"
        else:
            assert "pageToken" not in request.url.params
        return httpx.Response(200, json=pages.pop(0))

    seen = install_transport(monkeypatch, handler)
    assert list_provider_models("gemini", BASE_URL, KEY, "generation") == {
        "models": [{"id": "gemini-a"}, {"id": "gemini-z"}], "truncated": False,
    }
    assert len(seen) == 2


@pytest.mark.parametrize("provider", ["anthropic", "gemini"])
def test_page_limit_returns_explicit_truncation(monkeypatch, provider):
    calls = []

    def handler(request):
        calls.append(request)
        index = str(len(calls))
        body = (
            {"data": [{"id": index}], "has_more": True, "last_id": index}
            if provider == "anthropic" else
            {"models": [{"name": index, "supportedGenerationMethods": ["generateContent"]}],
             "nextPageToken": index}
        )
        return httpx.Response(200, json=body)

    install_transport(monkeypatch, handler)
    result = list_provider_models(provider, BASE_URL, KEY, "generation")
    assert len(calls) == 5
    assert result == {"models": [{"id": str(i)} for i in range(1, 6)], "truncated": True}


def test_total_model_limit_is_bounded_and_reported(monkeypatch):
    body = {"data": [{"id": f"model-{i:03}"} for i in range(501)]}
    install_transport(monkeypatch, lambda request: httpx.Response(200, json=body))
    result = list_provider_models("openai", BASE_URL, KEY, "generation")
    assert result["truncated"] is True
    assert len(result["models"]) == 500
    assert result["models"][0] == {"id": "model-000"}


@pytest.mark.parametrize("provider", ["anthropic", "gemini"])
def test_repeated_pagination_cursor_does_not_loop(monkeypatch, provider):
    body = (
        {"data": [{"id": "same"}], "has_more": True, "last_id": "same"}
        if provider == "anthropic" else
        {"models": [{"name": "same", "supportedGenerationMethods": ["generateContent"]}],
         "nextPageToken": "same"}
    )
    seen = install_transport(monkeypatch, lambda request: httpx.Response(200, json=body))
    with pytest.raises(ProviderError) as captured:
        list_provider_models(provider, BASE_URL, KEY, "generation")
    assert captured.value.category == "invalid_response"
    assert len(seen) == 2


def test_later_page_failure_does_not_return_partial_list(monkeypatch):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(
            200 if len(calls) == 1 else 503,
            json={"data": [{"id": "first"}], "has_more": True, "last_id": "first"},
        )

    install_transport(monkeypatch, handler)
    with pytest.raises(ProviderError) as captured:
        list_provider_models("anthropic", BASE_URL, KEY, "generation")
    assert captured.value.category == "upstream"
    assert captured.value.upstream_status == 503


@pytest.mark.parametrize("provider,body", [
    ("openai", None), ("openai", []), ("openai", "fake"),
    ("openai", {"data": "fake"}), ("openai", {"data": ["fake"]}),
    ("ollama", {"models": [{"name": None}]}),
    ("anthropic", {"data": [], "has_more": "true"}),
    ("anthropic", {"data": [{"id": "a"}], "has_more": True}),
    ("gemini", {"models": [{"name": "a", "supportedGenerationMethods": "generateContent"}]}),
    ("gemini", {"models": [], "nextPageToken": []}),
])
def test_malformed_payload_is_rejected(monkeypatch, provider, body):
    install_transport(monkeypatch, lambda request: httpx.Response(200, json=body))
    with pytest.raises(ProviderError) as captured:
        list_provider_models(provider, BASE_URL, KEY, "generation")
    assert captured.value.category == "invalid_response"


@pytest.mark.parametrize("model_id", [None, 7, True, "", " ", "a\nb", "a\x00b",
                                      "x" * 513, f"model-{KEY}"])
def test_invalid_or_secret_containing_model_ids_are_rejected(monkeypatch, model_id):
    install_transport(monkeypatch, lambda request: httpx.Response(
        200, json={"data": [{"id": model_id}]},
    ))
    with pytest.raises(ProviderError) as captured:
        list_provider_models("openai", BASE_URL, KEY, "generation")
    assert captured.value.category == "invalid_response"


@pytest.mark.parametrize("token", [f"cursor-{KEY}", "bad\nvalue", "x" * 2049])
def test_pagination_tokens_cannot_leak_key_into_url(monkeypatch, token):
    seen = install_transport(monkeypatch, lambda request: httpx.Response(
        200, json={"models": [], "nextPageToken": token},
    ))
    with pytest.raises(ProviderError) as captured:
        list_provider_models("gemini", BASE_URL, KEY, "generation")
    assert captured.value.category == "invalid_response"
    assert len(seen) == 1


@pytest.mark.parametrize("provider,target", [
    ("anthropic", "embedding"), ("gemini", "embedding"),
    ("openai_responses", "embedding"), ("fastembed", "generation"),
    ("openai", "rerank"), ("none", "rerank"), ("unknown", "generation"),
])
def test_unsupported_role_provider_combinations_do_not_call_network(monkeypatch, provider, target):
    monkeypatch.setattr("rag_learning.model_catalog.httpx.get", lambda *a, **k: pytest.fail())
    with pytest.raises(ValueError):
        list_provider_models(provider, BASE_URL, KEY, target)


def test_local_catalog_is_static_and_needs_no_dependency_or_network(monkeypatch):
    monkeypatch.setattr("rag_learning.model_catalog.httpx.get", lambda *a, **k: pytest.fail())
    assert list_provider_models("fastembed", "", "", "embedding") == {
        "models": [{"id": "BAAI/bge-small-zh-v1.5"}], "truncated": False,
    }


@pytest.mark.parametrize("failure,category", [
    (401, "authentication"), (429, "rate_limit"), (503, "upstream"),
    ("timeout", "timeout"), ("connection", "connection"),
])
def test_catalog_preserves_safe_provider_error_classification(
    monkeypatch, caplog, failure, category,
):
    def handler(request):
        if failure == "timeout":
            raise httpx.ReadTimeout(KEY, request=request)
        if failure == "connection":
            raise httpx.ConnectError(KEY, request=request)
        return httpx.Response(failure, json={"error": {"message": KEY}})

    install_transport(monkeypatch, handler)
    with pytest.raises(ProviderError) as captured:
        list_provider_models("openai", BASE_URL, KEY, "generation")
    assert captured.value.category == category
    assert captured.value.upstream_status == (failure if isinstance(failure, int) else None)
    assert KEY not in caplog.text


def test_redirect_is_not_followed(monkeypatch):
    seen = install_transport(monkeypatch, lambda request: httpx.Response(
        302, headers={"Location": f"https://attacker.test/?key={KEY}"},
    ))
    with pytest.raises(ProviderError) as captured:
        list_provider_models("openai", BASE_URL, KEY, "generation")
    assert captured.value.upstream_status == 302
    assert len(seen) == 1


def test_elapsed_budget_stops_before_next_page(monkeypatch):
    times = iter([0.0, 0.0, 21.0])
    monkeypatch.setattr("rag_learning.model_catalog.monotonic", lambda: next(times))
    seen = install_transport(monkeypatch, lambda request: httpx.Response(
        200, json={"data": [{"id": "first"}], "has_more": True, "last_id": "first"},
    ))
    with pytest.raises(ProviderError) as captured:
        list_provider_models("anthropic", BASE_URL, KEY, "generation")
    assert captured.value.category == "timeout"
    assert len(seen) == 1


@pytest.mark.parametrize("url", [
    "https://user:password@provider.test/v1", "https://provider.test/v1?key=secret",
    "https://provider.test/v1#fragment", f"https://{KEY}.test/v1", "file:///models",
])
def test_invalid_or_credential_containing_base_url_is_not_requested(monkeypatch, url):
    monkeypatch.setattr("rag_learning.model_catalog.httpx.get", lambda *a, **k: pytest.fail())
    with pytest.raises(ValueError):
        list_provider_models("openai", url, KEY, "generation")


def test_invalid_json_is_a_provider_failure(monkeypatch):
    install_transport(monkeypatch, lambda request: httpx.Response(200, text="not JSON"))
    with pytest.raises(ProviderError) as captured:
        list_provider_models("openai", BASE_URL, KEY, "generation")
    assert captured.value.category == "invalid_response"
