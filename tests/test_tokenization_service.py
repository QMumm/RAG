"""The query pipeline must use normalized lexical evidence without changing stored text."""

import pytest
from test_service import make_service

from rag_learning.service import RAGService


@pytest.mark.parametrize("document_text,question", [
    ("BM25 ranks keyword matches.", "ＢＭ２５"),
    ("ＲＡＧ combines retrieval and generation.", "RAG"),
    ("café is the named topic.", "cafe\u0301"),
])
def test_normalized_lexical_matches_survive_service_restart_and_keep_source_text(
    tmp_path, document_text, question,
):
    service, repository, store = make_service(tmp_path)
    selected = service.ingest("selected.txt", document_text.encode())
    service.ingest("other.txt", b"A completely unrelated lesson.")
    restarted = RAGService(
        service.settings, repository, store,
        service.embedder, service.generator, service.reranker,
    )
    result = restarted.query(
        question, document_ids=[selected.document_id], include_debug=True,
    )
    lexical = result["debug"]["stages"]["bm25"]
    assert lexical
    assert {row["filename"] for row in lexical} == {"selected.txt"}
    assert lexical[0]["text"] == document_text
    assert {source["document_id"] for source in result["sources"]} == {selected.document_id}
    assert result["sources"][0]["text"] == document_text


def test_shared_punctuation_does_not_become_lexical_evidence_in_query_debug(tmp_path):
    service, _, _ = make_service(tmp_path)
    service.ingest("database.txt", "数据库支持事务。".encode())
    service.ingest("ocean.txt", "海豚生活在海洋。".encode())
    result = service.query("香蕉。", include_debug=True)
    assert result["debug"]["stages"]["bm25"] == []
    assert result["debug"]["candidate_counts"]["bm25"] == 0
    # Vector retrieval is independent; lexical hygiene does not assert refusal quality.
    assert result["debug"]["candidate_counts"]["vector"] > 0


def test_punctuation_only_document_can_still_be_stored_and_queried(tmp_path):
    service, repository, store = make_service(tmp_path)
    document = service.ingest("punctuation.txt", b"... !!!")
    result = service.query("...", include_debug=True)
    assert repository.get_document(document.document_id) is not None
    assert store.count() == 1
    assert result["debug"]["stages"]["bm25"] == []
