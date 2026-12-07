"""Document selection must constrain both retrievers before their candidate limits."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_service import make_service

from rag_learning.models import Chunk, Document
from rag_learning.retrieval import BM25Retriever
from rag_learning.service import DocumentScopeError, DocumentScopeNotFoundError, RAGService
from rag_learning.storage import ChromaVectorStore


def test_bm25_filters_before_truncation_without_rebuilding_or_changing_scores():
    retriever = BM25Retriever()
    chunks = [
        Chunk("outside-a", "outside", "outside.txt", "retrieval evidence"),
        Chunk("outside-b", "outside", "outside.txt", "retrieval evidence"),
        Chunk("chosen", "selected", "selected.txt", "retrieval evidence"),
    ]
    retriever.rebuild(chunks)
    scores = [3.0, 2.0, 1.0]
    index = SimpleNamespace(get_scores=lambda _: scores)
    retriever._index = index

    assert retriever.search("retrieval", 1) == [(chunks[0], 3.0)]
    assert retriever.search("retrieval", 1, document_ids={"selected"}) == [(chunks[2], 1.0)]
    assert retriever._index is index
    assert retriever.search("retrieval", 3, document_ids={"selected", "outside"}) == [
        (chunk, score) for chunk, score in zip(chunks, scores, strict=True)
    ]


def test_bm25_empty_scope_does_not_compute_scores():
    retriever = BM25Retriever()
    retriever._index = SimpleNamespace(get_scores=lambda _: pytest.fail("Computed empty scope"))
    assert retriever.search("retrieval", 1, document_ids=set()) == []


@pytest.mark.parametrize("selected,expected", [
    (["b"], "b-chunk"), (["b", "c"], "c-chunk"),
])
def test_chroma_document_metadata_filter_precedes_limit_and_survives_restart(
    tmp_path, selected, expected,
):
    store = ChromaVectorStore(tmp_path / "vectors", "test")
    chunks = [Chunk(f"{key}-chunk", key, f"{key}.txt", key) for key in ("a", "b", "c")]
    store.upsert(chunks, [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    assert store.query([1.0, 0.0], 1)[0][0] == "a-chunk"
    assert store.query([1.0, 0.0], 1, document_ids=selected)[0][0] == expected
    reopened = ChromaVectorStore(
        tmp_path / "vectors", "test", collection_name=store._collection.name,
    )
    assert reopened.query([1.0, 0.0], 1, document_ids=selected)[0][0] == expected
    assert {chunk_id for chunk_id, _ in reopened.query(
        [1.0, 0.0], 10, document_ids=selected,
    )} == {f"{key}-chunk" for key in selected}


def test_chroma_empty_scope_never_queries_collection():
    store = object.__new__(ChromaVectorStore)
    store._collection = SimpleNamespace(query=lambda **_: pytest.fail("Queried empty scope"))
    assert store.query([1.0, 0.0], 5, document_ids=[]) == []


def assert_no_provider_calls(service, monkeypatch):
    monkeypatch.setattr(service.embedder, "embed", lambda _: pytest.fail("Embedded invalid scope"))
    monkeypatch.setattr(
        service.generator, "generate", lambda *_: pytest.fail("Generated invalid scope"),
    )
    monkeypatch.setattr(service.reranker, "score", lambda *_: pytest.fail("Reranked invalid scope"))


@pytest.mark.parametrize("selection", [
    [], "document", ("document",), [""], [" \t"], [None], [True], [3], ["x" * 129],
    ["repeated"] * 101,
])
def test_service_rejects_invalid_scope_before_provider_calls_or_state_changes(
    tmp_path, monkeypatch, selection,
):
    service, repository, store = make_service(tmp_path)
    document = service.ingest("lesson.txt", b"retrieval evidence")
    before_chunks = repository.all_chunks()
    before_fingerprint = repository.get_index_fingerprint()
    assert_no_provider_calls(service, monkeypatch)

    with pytest.raises(DocumentScopeError):
        service.query("retrieval", document_ids=selection)

    assert service.list_documents() == [document]
    assert repository.all_chunks() == before_chunks
    assert store.count() == len(before_chunks)
    assert repository.get_index_fingerprint() == before_fingerprint
    assert not service.index_dirty


def test_service_rejects_missing_and_deleted_documents_as_one_selection(
    tmp_path, monkeypatch,
):
    service, _, _ = make_service(tmp_path)
    kept = service.ingest("kept.txt", b"retrieval evidence")
    deleted = service.ingest("deleted.txt", b"deleted evidence")
    service.delete_document(deleted.document_id)
    assert_no_provider_calls(service, monkeypatch)
    for missing in (deleted.document_id, "private-missing-id"):
        with pytest.raises(DocumentScopeNotFoundError) as captured:
            service.query("retrieval", document_ids=[kept.document_id, missing])
        assert missing not in str(captured.value)
    assert service.list_documents() == [kept]


def test_service_normalizes_duplicate_ids_and_preserves_scope_after_default_query(
    tmp_path, monkeypatch,
):
    service, repository, store = make_service(tmp_path)
    first = service.ingest("first.txt", b"first retrieval evidence")
    second = service.ingest("second.txt", b"second retrieval evidence")
    original_query = store.query
    scopes = []

    def query(embedding, limit, *, document_ids=None):
        scopes.append(document_ids)
        return original_query(embedding, limit, document_ids=document_ids)

    monkeypatch.setattr(store, "query", query)
    selection = [" " + first.document_id + " ", first.document_id, second.document_id]
    result = service.query("retrieval", document_ids=selection)
    assert scopes[-1] == [first.document_id, second.document_id]
    assert {source["document_id"] for source in result["sources"]} == {
        first.document_id, second.document_id,
    }
    assert selection[0].startswith(" ")
    assert repository.is_index_dirty() is False
    service.query("retrieval")
    assert scopes[-1] is None
    result = service.query("retrieval", document_ids=[second.document_id])
    assert {source["document_id"] for source in result["sources"]} == {second.document_id}


@pytest.mark.parametrize("rerank", [False, True])
def test_scope_keeps_evidence_when_outside_candidates_fill_both_global_rankings(
    tmp_path, monkeypatch, rerank,
):
    service, repository, _ = make_service(tmp_path)
    service.settings = replace(
        service.settings, retrieval_candidates=1, default_top_k=1,
        rerank_provider="cross_encoder" if rerank else "none",
    )
    service.vector_store = ChromaVectorStore(tmp_path / "vectors", service.embedder.fingerprint)
    outside = service.ingest("outside.txt", b"retrieval PRIVATE_OUTSIDE_TEXT " * 20)
    selected = service.ingest("selected.txt", b"retrieval SELECTED_EVIDENCE")
    chunks = repository.all_chunks()
    service.vector_store.upsert(chunks, [
        [1.0, 0.0, 0.0] if chunk.document_id == outside.document_id else [0.0, 1.0, 0.0]
        for chunk in chunks
    ])
    service.bm25._index = SimpleNamespace(get_scores=lambda _: [
        10.0 if chunk.document_id == outside.document_id else 1.0 for chunk in chunks
    ])
    monkeypatch.setattr(service.embedder, "embed", lambda _: [[1.0, 0.0, 0.0]])
    seen = {}

    def generate(question, context):
        seen["context"] = context
        return "Answer from SELECTED_EVIDENCE"

    def score(question, documents):
        seen["rerank_documents"] = documents
        return [1.0] * len(documents)

    monkeypatch.setattr(service.generator, "generate", generate)
    monkeypatch.setattr(service.reranker, "score", score)
    assert service.bm25.search("retrieval", 1)[0][0].document_id == outside.document_id
    assert service.vector_store.query([1.0, 0.0, 0.0], 1)[0][0] != next(
        chunk.chunk_id for chunk in chunks if chunk.document_id == selected.document_id
    )

    result = service.query("retrieval", document_ids=[selected.document_id], include_debug=True)

    assert {source["document_id"] for source in result["sources"]} == {selected.document_id}
    assert "SELECTED_EVIDENCE" in seen["context"]
    assert "PRIVATE_OUTSIDE_TEXT" not in str(result) + str(seen)
    assert result["debug"]["candidate_counts"]["bm25"] == 1
    assert result["debug"]["candidate_counts"]["vector"] == 1
    if rerank:
        assert seen["rerank_documents"] == ["retrieval SELECTED_EVIDENCE"]
    else:
        assert "rerank_documents" not in seen


def test_metadata_guard_excludes_outside_results_even_if_adapters_ignore_scope(
    tmp_path, monkeypatch,
):
    service, repository, store = make_service(tmp_path)
    selected = service.ingest("selected.txt", b"retrieval chosen evidence")
    outside = service.ingest("outside.txt", b"retrieval PRIVATE_OUTSIDE_TEXT")
    by_document = {chunk.document_id: chunk for chunk in repository.all_chunks()}
    monkeypatch.setattr(service.bm25, "search", lambda *_args, **_kwargs: [
        (by_document[outside.document_id], 2.0), (by_document[selected.document_id], 1.0),
    ])
    monkeypatch.setattr(store, "query", lambda *_args, **_kwargs: [
        (by_document[outside.document_id].chunk_id, 0.0),
        (by_document[selected.document_id].chunk_id, 0.5),
    ])
    seen = []
    monkeypatch.setattr(
        service.generator, "generate", lambda _q, context: seen.append(context) or "ok",
    )

    result = service.query("retrieval", document_ids=[selected.document_id], include_debug=True)

    assert "PRIVATE_OUTSIDE_TEXT" not in str(result) + str(seen)
    assert {source["document_id"] for source in result["sources"]} == {selected.document_id}
    assert all(
        candidate["filename"] == "selected.txt"
        for stage in result["debug"]["stages"].values() for candidate in stage
    )


def test_existing_document_without_chunks_returns_no_evidence_without_providers(
    tmp_path, monkeypatch,
):
    service, repository, _ = make_service(tmp_path)
    service.ingest("outside.txt", b"outside retrieval evidence")
    repository.add_document(Document(
        "empty", "empty.txt", "unused", 0, 0, "2026-12-06T00:00:00Z",
    ), [])
    assert_no_provider_calls(service, monkeypatch)
    result = service.query("retrieval", document_ids=["empty"], include_debug=True)
    assert result["sources"] == []
    assert result["debug"]["candidate_counts"]["final"] == 0


def test_scoped_service_queries_work_after_reopening_metadata_and_vectors(tmp_path):
    service, repository, _ = make_service(tmp_path)
    service.vector_store = ChromaVectorStore(tmp_path / "vectors", service.embedder.fingerprint)
    selected = service.ingest("selected.txt", b"retrieval chosen evidence")
    service.ingest("outside.txt", b"retrieval outside evidence")
    restarted = RAGService(
        service.settings, type(repository)(repository.path),
        ChromaVectorStore(tmp_path / "vectors", service.embedder.fingerprint),
        service.embedder, service.generator, service.reranker,
    )
    result = restarted.query("retrieval", document_ids=[selected.document_id], include_debug=True)
    assert {source["document_id"] for source in result["sources"]} == {selected.document_id}
