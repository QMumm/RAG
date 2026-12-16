"""Page through stored chunks without downloading the whole document."""

from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient
from test_service import make_service

from rag_learning.api import create_app
from rag_learning.models import Chunk, Document
from rag_learning.storage import SQLiteRepository


def add_document(repository, texts, doc_id="notes"):
    repository.add_document(
        Document(doc_id, "notes.pdf", "unused", 123, len(texts), "2026-12-15"),
        [Chunk(f"{doc_id}:{i}", doc_id, "notes.pdf", text, i + 1)
         for i, text in enumerate(texts)],
    )


URL = "/api/v1/documents/notes/chunks"


def test_chunk_page_preserves_document_stats_and_original_positions(tmp_path, monkeypatch):
    service, repository, _ = make_service(tmp_path)
    texts = [f"内容 {i} 📚" for i in range(4006)]
    add_document(repository, texts)
    add_document(repository, ["other" * 100], "other")
    with TestClient(create_app(service)) as client:
        original = client.get(URL).json()
        assert len(original["chunks"]) == 4006
        assert "page" not in original

        def unexpected_full_read(*args):
            raise AssertionError("A page must not use the full-document loader")

        monkeypatch.setattr(repository, "chunks_for_document", unexpected_full_read)
        first = client.get(URL, params={"page": 1}).json()
        last = client.get(URL, params={"page": 81, "page_size": 50}).json()
        assert first["chunks"] == original["chunks"][:50]
        assert last["chunks"] == original["chunks"][4000:]
        assert last["chunk_count"] == last["matched_count"] == 4006
        assert last["total_chars"] == original["total_chars"]
        assert last["min_chars"] == len(texts[0])
        assert last["max_chars"] == len(texts[-1])
        assert last["max_page"] == 4006
        assert (last["page"], last["page_size"]) == (81, 50)
        assert client.get(URL, params={"page": 999}).json() == last


def test_search_filters_before_paging_and_keeps_unfiltered_totals(tmp_path):
    service, repository, _ = make_service(tmp_path)
    texts = [f"{i} a+B [1]" if i % 3 == 0 else "其他" for i in range(121)]
    add_document(repository, texts)
    add_document(repository, ["a+b [1]"], "other")
    with TestClient(create_app(service)) as client:
        result = client.get(URL, params={"q": " A+b [1] ", "page_size": 10, "page": 5}).json()
        assert result["matched_count"] == 41
        assert result["page"] == 5
        assert result["chunk_count"] == 121
        assert result["total_chars"] == sum(map(len, texts))
        assert result["min_chars"] == 2
        assert result["max_page"] == 121
        assert [item["index"] for item in result["chunks"]] == [120]
        page_label = client.get(URL, params={"q": "第 121 页"}).json()
        assert page_label["matched_count"] == 1
        assert page_label["chunks"] == result["chunks"]
        empty = client.get(URL, params={"q": "_%", "page": 2}).json()
        assert empty["matched_count"] == 0
        assert empty["page"] == 1
        assert empty["chunks"] == []
        assert empty["total_chars"] == result["total_chars"]


@pytest.mark.parametrize(("query", "indices"), [
    ("i", [1]), ("İ", [0]), ("ss", [2]), ("ß", [3, 4]), ("σ", [5, 6]),
    ("📚", [7]), ("第 1 页", []), ("  ", list(range(8))),
])
def test_unicode_literal_matches_and_non_pdf_chunks(tmp_path, query, indices):
    service, repository, _ = make_service(tmp_path)
    texts = ["İ", "I", "ss", "ß", "ẞ", "ς", "Σ", "a\x00📚"]
    repository.add_document(
        Document("notes", "notes.md", "unused", 50, len(texts), "2026-12-15"),
        [Chunk(str(i), "notes", "notes.md", text) for i, text in enumerate(texts)],
    )
    result = service.get_document_chunks("notes", query=query)
    assert [item["index"] for item in result["chunks"]] == indices
    assert result["max_page"] is None
    assert result["max_chars"] == 3
    assert result["total_chars"] == sum(map(len, texts))


def test_missing_and_empty_documents_and_page_limits(tmp_path):
    service, repository, _ = make_service(tmp_path)
    add_document(repository, [])
    with TestClient(create_app(service)) as client:
        missing = client.get("/api/v1/documents/unknown/chunks?page=1")
        assert missing.status_code == 404
        assert missing.json()["code"] == "DOCUMENT_NOT_FOUND"
        empty = client.get(URL, params={"page_size": 100}).json()
        assert empty["chunks"] == []
        assert empty["chunk_count"] == empty["matched_count"] == empty["total_chars"] == 0
        assert empty["min_chars"] is empty["max_chars"] is empty["max_page"] is None
        assert (empty["page"], empty["page_size"]) == (1, 100)
        for params in [{"page": 0}, {"page_size": -1}, {"page_size": 101}, {"q": "字" * 501}]:
            error = client.get(URL, params=params)
            assert error.status_code == 422
            assert error.json()["code"] == "VALIDATION_ERROR"


def test_existing_database_gains_preview_index_and_keeps_document_order(tmp_path):
    repository = SQLiteRepository(tmp_path / "existing.sqlite3")
    add_document(repository, ["first", "second", "third 📚"])
    with repository._connect() as connection:
        connection.execute("DROP INDEX idx_chunks_preview")
        connection.execute("CREATE INDEX idx_chunks_document ON chunks(document_id)")

    reopened = SQLiteRepository(repository.path)
    page = reopened.document_chunk_page("notes", 2, 2, "")
    assert page.total_chars == 18
    assert [(index, chunk.text) for index, chunk in page.chunks] == [(2, "third 📚")]
    with reopened._connect() as connection:
        plan = connection.execute(
            "EXPLAIN QUERY PLAN SELECT * FROM chunks WHERE document_id = ? "
            "ORDER BY chunk_index LIMIT ? OFFSET ?", ("notes", 2, 2),
        ).fetchall()
    assert any("idx_chunks_preview" in row[3] for row in plan)
    assert all("TEMP B-TREE" not in row[3] for row in plan)


def test_reparse_between_counts_and_page_read_uses_same_snapshot(tmp_path, monkeypatch):
    service, repository, _ = make_service(tmp_path)
    add_document(repository, ["first", "second"])
    connect = repository._connect
    replaced = []

    def replace_before_page_read(sql):
        if "LIMIT" in sql and not replaced:
            with connect() as writer:
                writer.execute("UPDATE chunks SET text='new'")
            replaced.append(True)

    @contextmanager
    def replace_during_read():
        with connect() as connection:
            connection.set_trace_callback(replace_before_page_read)
            yield connection

    monkeypatch.setattr(repository, "_connect", replace_during_read)
    result = service.get_document_chunks("notes", page=2, page_size=1)
    assert replaced
    assert result["total_chars"] == 11
    assert result["chunks"][0]["text"] == "second"
    refreshed = service.get_document_chunks("notes", page=2, page_size=1)
    assert refreshed["total_chars"] == 6
    assert refreshed["chunks"][0]["text"] == "new"
