"""Query generation and citations share complete, scoped evidence windows."""

import pytest
from fastapi.testclient import TestClient
from test_service import make_service

from rag_learning.api import create_app


def install_fragments(service, monkeypatch):
    def fragments(pages, **kwargs):
        return [
            ("Hidden unit proposals are evaluated empirically.", 211),
            ("New hidden units must demonstrate a significant", 212),
            ("improvement before publication.", 213),
        ]

    monkeypatch.setattr("rag_learning.service.chunk_pages", fragments)
    document = service.ingest("book.txt", b"synthetic local evidence")
    chunks = service.repository.chunks_for_document(document.document_id)
    return document, chunks


def test_query_completes_the_evidence_and_exposes_accurate_page_ranges(tmp_path, monkeypatch):
    service, _, store = make_service(tmp_path)
    document, chunks = install_fragments(service, monkeypatch)
    anchor = chunks[1]
    monkeypatch.setattr(service.bm25, "search", lambda *args, **kwargs: [(anchor, 1.0)])
    monkeypatch.setattr(store, "query", lambda *args, **kwargs: [(anchor.chunk_id, 0.0)])
    contexts = []
    monkeypatch.setattr(service.generator, "generate", lambda question, context: (
        contexts.append(context) or "Proposals need a significant improvement."
    ))

    with TestClient(create_app(service)) as client:
        response = client.post("/api/v1/query", json={
            "question": "What must hidden units demonstrate?",
            "top_k": 1, "include_debug": True, "document_ids": [document.document_id],
        })
    assert response.status_code == 200
    result = response.json()
    assert len(contexts) == len(result["sources"]) == 1
    assert all(chunk.text in contexts[0] for chunk in chunks)
    source = result["sources"][0]
    assert all(chunk.text in source["text"] for chunk in chunks)
    assert source["chunk_id"] == anchor.chunk_id
    assert source["page_number"] == 211 and source["page_end"] == 213
    assert source["chunk_ids"] == [chunk.chunk_id for chunk in chunks]
    assert result["debug"]["candidate_counts"]["final"] == 1
    for stage in ("bm25", "vector", "rrf"):
        candidates = result["debug"]["stages"][stage]
        assert len(candidates) == 1
        assert candidates[0]["text"] == anchor.text
        assert candidates[0]["page_number"] == 212


def test_expansion_merges_overlapping_hits_without_leaking_another_document(tmp_path, monkeypatch):
    service, _, store = make_service(tmp_path)
    outside = service.ingest("outside.txt", b"OUTSIDE SECRET")
    document, chunks = install_fragments(service, monkeypatch)
    monkeypatch.setattr(service.bm25, "search", lambda *args, **kwargs: [
        (chunks[1], 2.0), (chunks[2], 1.0),
    ])
    monkeypatch.setattr(store, "query", lambda *args, **kwargs: [
        (chunks[1].chunk_id, 0.0), (chunks[2].chunk_id, 0.1),
    ])
    contexts = []
    monkeypatch.setattr(service.generator, "generate", lambda question, context: (
        contexts.append(context) or "A significant improvement is required."
    ))
    result = service.query("hidden units", document_ids=[document.document_id], include_debug=True)
    assert len(result["sources"]) == 1
    assert "OUTSIDE SECRET" not in contexts[0]
    assert outside.document_id not in str(result["sources"])
    assert result["debug"]["candidate_counts"]["rrf"] == 2
    assert result["debug"]["candidate_counts"]["final"] == 1


def test_oversized_evidence_returns_a_clear_limit_without_generating(tmp_path, monkeypatch):
    service, _, _ = make_service(tmp_path)
    monkeypatch.setattr("rag_learning.service.chunk_pages", lambda *args, **kwargs: [
        ("oversized evidence " * 400, 10),
    ])
    service.ingest("large.txt", b"synthetic evidence")
    monkeypatch.setattr(service.generator, "generate", lambda *args: (
        pytest.fail("Generated an answer with no admissible evidence")
    ))
    result = service.query("oversized evidence", include_debug=True)
    assert "超出上下文预算" in result["answer"]
    assert result["sources"] == []
    assert result["debug"]["candidate_counts"]["final"] == 0
