from __future__ import annotations

import math

import pytest

from rag_learning.config import Settings
from rag_learning.models import Chunk
from rag_learning.service import IndexRebuildError, RAGService
from rag_learning.storage import SQLiteRepository


class FakeEmbedder:
    fingerprint = "fake:test-v1"

    def embed(self, texts):
        return [[float(len(text)), float(sum(map(ord, text)) % 997), 1.0] for text in texts]


class FakeGenerator:
    def generate(self, question, context):
        return f"依据检索资料回答：{question}。"


class FakeReranker:
    def score(self, query, documents):
        return [float(len(document)) for document in documents]


class FakeVectorStore:
    def __init__(self):
        self.items: dict[str, tuple[Chunk, list[float]]] = {}

    def upsert(self, chunks, embeddings):
        self.items.update({
            chunk.chunk_id: (chunk, vector)
            for chunk, vector in zip(chunks, embeddings, strict=True)
        })

    def query(self, embedding, limit, *, document_ids=None):
        def cosine(vector):
            dot = sum(a * b for a, b in zip(vector, embedding, strict=True))
            norms = math.sqrt(sum(a * a for a in vector)) * math.sqrt(sum(b * b for b in embedding))
            return dot / norms if norms else 0.0

        eligible = (
            row for row in self.items.items()
            if document_ids is None or row[1][0].document_id in document_ids
        )
        ranked = sorted(eligible, key=lambda row: (-cosine(row[1][1]), row[0]))
        return [(chunk_id, 1 - cosine(item[1])) for chunk_id, item in ranked[:limit]]

    def delete(self, chunk_ids):
        for chunk_id in chunk_ids:
            self.items.pop(chunk_id, None)

    def count(self):
        return len(self.items)

    def matches_chunk_ids(self, chunk_ids):
        return len(chunk_ids) == len(set(chunk_ids)) and set(chunk_ids) == set(self.items)

    def replace(self, chunks, embeddings, commit):
        replacement = {
            chunk.chunk_id: (chunk, vector)
            for chunk, vector in zip(chunks, embeddings, strict=True)
        }
        commit("fake_replacement")
        self.items = replacement


def make_service(tmp_path):
    settings = Settings(
        data_dir=tmp_path, chunk_size=250, chunk_overlap=30, retrieval_candidates=10,
    )
    settings.validate()
    repository = SQLiteRepository(settings.sqlite_path)
    vector_store = FakeVectorStore()
    embedder = FakeEmbedder()
    service = RAGService(
        settings, repository, vector_store, embedder, FakeGenerator(), FakeReranker(),
    )
    return service, repository, vector_store


def test_ingest_query_delete_round_trip(tmp_path):
    service, repository, vector_store = make_service(tmp_path)
    document = service.ingest(
        "../lesson.md",
        "RAG 有索引阶段和查询阶段。\n\nBM25 检索关键词，RRF 融合排名。".encode(),
    )

    assert document.filename == "lesson.md"
    assert len(service.list_documents()) == 1
    assert vector_store.count() > 0
    result = service.query("RRF 如何融合排名？", include_debug=True)
    assert "依据检索资料" in result["answer"]
    assert result["sources"][0]["filename"] == "lesson.md"
    assert result["debug"]

    assert service.delete_document(document.document_id)
    assert repository.all_chunks() == []
    assert vector_store.count() == 0
    assert not service.delete_document(document.document_id)


def test_failed_vector_indexing_rolls_back_database_and_upload(tmp_path):
    service, repository, _ = make_service(tmp_path)

    class BrokenVectorStore(FakeVectorStore):
        def upsert(self, chunks, embeddings):
            super().upsert(chunks, embeddings)
            raise RuntimeError("simulated partial write")

    service.vector_store = BrokenVectorStore()
    with pytest.raises(RuntimeError, match="partial write"):
        service.ingest("lesson.txt", b"Rollback this indexed lesson.")

    assert repository.all_chunks() == []
    assert service.vector_store.count() == 0
    assert list(service.settings.upload_dir.glob("*")) == []


def test_embedding_change_requires_rebuild(tmp_path):
    service, repository, vector_store = make_service(tmp_path)
    document = service.ingest("lesson.txt", b"A short lesson about retrieval.")
    service.embedder = type(
        "ChangedEmbedder", (), {"fingerprint": "fake:changed", "embed": FakeEmbedder.embed},
    )()
    service.index_mismatch = True

    with pytest.raises(RuntimeError, match="Rebuild the index"):
        service.query("retrieval")

    assert service.rebuild_index() == document.chunk_count
    assert not service.index_mismatch
    assert repository.get_index_fingerprint() == "fake:changed"
    assert vector_store.count() == document.chunk_count


def test_upload_rejects_oversized_content(tmp_path):
    service, _, _ = make_service(tmp_path)
    service.settings = Settings(data_dir=tmp_path, max_upload_bytes=8)

    with pytest.raises(ValueError, match="upload limit"):
        service.ingest("lesson.txt", b"x" * 9)


def test_long_upload_batches_embeddings_and_keeps_chunk_vector_alignment(tmp_path):
    service, repository, vector_store = make_service(tmp_path)
    original_embed = service.embedder.embed
    batches = []

    def limited_embed(texts):
        if len(texts) > 64:
            raise ValueError("provider batch limit exceeded")
        batches.append(list(texts))
        return original_embed(texts)

    service.embedder.embed = limited_embed
    document = service.ingest("long.txt", b"retrieval " * 2_000)

    assert document.chunk_count > 64
    assert len(batches) > 1
    chunks = repository.chunks_for_document(document.document_id)
    assert [text for batch in batches for text in batch] == [chunk.text for chunk in chunks]
    for chunk in chunks:
        assert vector_store.items[chunk.chunk_id][1] == original_embed([chunk.text])[0]


def test_later_upload_embedding_batch_failure_has_no_persistent_side_effects(tmp_path):
    service, repository, vector_store = make_service(tmp_path)
    original_embed = service.embedder.embed
    calls = 0

    def fail_later(texts):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("second upload batch failed")
        return original_embed(texts)

    service.embedder.embed = fail_later
    with pytest.raises(RuntimeError, match="second upload batch failed"):
        service.ingest("long.txt", b"retrieval " * 2_000)

    assert repository.list_documents() == []
    assert repository.all_chunks() == []
    assert vector_store.count() == 0
    assert list(service.settings.upload_dir.glob("*")) == []


def test_empty_question_is_rejected_before_retrieval(tmp_path):
    service, _, _ = make_service(tmp_path)

    with pytest.raises(ValueError, match="must not be empty"):
        service.query("   ")


def test_ingest_rejects_embedding_count_mismatch_without_side_effects(tmp_path):
    service, repository, vector_store = make_service(tmp_path)

    class BrokenEmbedder:
        fingerprint = "fake:wrong-count"

        def embed(self, texts):
            return []

    service.embedder = BrokenEmbedder()
    with pytest.raises(ValueError, match="different number of vectors"):
        service.ingest("lesson.txt", b"A lesson that should not be saved.")

    assert repository.all_chunks() == []
    assert vector_store.count() == 0
    assert list(service.settings.upload_dir.glob("*")) == []


def test_rebuild_failure_preserves_previous_fingerprint_and_vectors(tmp_path):
    service, repository, vector_store = make_service(tmp_path)
    document = service.ingest("lesson.txt", b"A lesson that already has vectors.")
    original_fingerprint = repository.get_index_fingerprint()
    original_count = vector_store.count()

    class BrokenEmbedder:
        fingerprint = "fake:rebuild-fails"

        def embed(self, texts):
            return []

    service.embedder = BrokenEmbedder()
    with pytest.raises(ValueError, match="different number of vectors"):
        service.rebuild_index()

    assert repository.get_index_fingerprint() == original_fingerprint
    assert vector_store.count() == original_count == document.chunk_count
    assert service.index_mismatch is False


def test_rebuild_embedding_failure_on_later_batch_preserves_active_vectors(tmp_path):
    service, repository, vector_store = make_service(tmp_path)
    document = service.ingest("long-lesson.txt", b"retrieval " * 10_000)
    assert document.chunk_count > 64
    original_embedder = service.embedder
    original_vectors = {
        chunk_id: vector.copy() for chunk_id, (_, vector) in vector_store.items.items()
    }

    class FailsOnSecondBatch:
        fingerprint = original_embedder.fingerprint

        def __init__(self):
            self.calls = 0

        def embed(self, texts):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("simulated second batch failure")
            return [[999.0, 999.0, 1.0] for _ in texts]

    service.embedder = FailsOnSecondBatch()
    with pytest.raises(RuntimeError, match="second batch failure"):
        service.rebuild_index()

    service.embedder = original_embedder
    assert repository.get_index_fingerprint() == original_embedder.fingerprint
    updated_vectors = {
        chunk_id: vector for chunk_id, (_, vector) in vector_store.items.items()
    }
    assert updated_vectors == original_vectors
    assert service.index_mismatch is False
    assert service.query("retrieval")["sources"]


def test_rebuild_commit_failure_keeps_active_index_queryable(tmp_path, monkeypatch):
    service, repository, vector_store = make_service(tmp_path)
    service.ingest("lesson.txt", b"A searchable lesson about retrieval.")
    original_vectors = vector_store.items.copy()
    original_fingerprint = repository.get_index_fingerprint()

    def fail_commit(fingerprint, collection_name):
        raise OSError("disk full with private storage path")

    monkeypatch.setattr(repository, "set_index_state", fail_commit)
    with pytest.raises(IndexRebuildError, match="previous index was preserved") as error:
        service.rebuild_index()

    assert "private storage path" not in str(error.value)
    assert repository.get_index_fingerprint() == original_fingerprint
    assert repository.get_index_collection_name() is None
    assert vector_store.items == original_vectors
    assert service.query("retrieval")["sources"]


def test_rebuild_empty_index_removes_orphan_vectors(tmp_path):
    service, repository, vector_store = make_service(tmp_path)
    orphan = Chunk("orphan", "deleted-document", "deleted.txt", "old vector")
    vector_store.upsert([orphan], [[1.0, 2.0, 3.0]])

    assert service.rebuild_index() == 0

    assert vector_store.count() == 0
    assert repository.get_index_collection_name() == "fake_replacement"
    assert service.health()["status"] == "ok"


def test_query_debug_contains_ranked_retrieval_stages(tmp_path):
    service, _, _ = make_service(tmp_path)
    service.ingest("lesson.md", b"RAG uses retrieval and BM25 ranking.")

    result = service.query("BM25 ranking", include_debug=True)
    debug = result["debug"]

    assert debug["rerank_enabled"] is False
    assert set(debug["timings_ms"]) == {"bm25", "vector", "rrf", "rerank", "generation", "total"}
    assert debug["candidate_counts"]["final"] == 1
    assert all(value >= 0 for value in debug["timings_ms"].values())
    assert all(debug["candidate_counts"][stage] == len(items)
               for stage, items in debug["stages"].items())
    assert list(debug["stages"]) == ["bm25", "vector", "rrf", "rerank"]
    assert debug["stages"]["rerank"] == []
    for stage_name in ("bm25", "vector", "rrf"):
        candidates = debug["stages"][stage_name]
        assert candidates
        assert [c["rank"] for c in candidates] == list(range(1, len(candidates) + 1))
        required_keys = {"chunk_id", "filename", "page_number", "text", "score", "score_label"}
        assert all(required_keys <= candidate.keys() for candidate in candidates)
        assert all(candidate["filename"] == "lesson.md" for candidate in candidates)


def test_rerank_debug_reports_candidates_when_enabled(tmp_path):
    service, _, _ = make_service(tmp_path)
    service.settings = Settings(
        data_dir=tmp_path, chunk_size=250, chunk_overlap=30, retrieval_candidates=10,
        rerank_provider="cross_encoder",
    )
    service.ingest("lesson.md", b"BM25 and vector results are fused by reciprocal rank fusion.")

    debug = service.query("BM25 RRF", include_debug=True)["debug"]

    assert debug["rerank_enabled"] is True
    assert debug["stages"]["rerank"]
    reranked = debug["stages"]["rerank"]
    assert [candidate["rank"] for candidate in reranked] == list(range(1, len(reranked) + 1))
    assert all(candidate["score_label"] == "reranker" for candidate in reranked)


def test_debug_is_omitted_when_not_requested_and_empty_index_is_consistent(tmp_path):
    service, _, _ = make_service(tmp_path)

    empty = service.query("question", include_debug=True)
    assert empty["debug"]["stages"] == {"bm25": [], "vector": [], "rrf": [], "rerank": []}
    assert empty["debug"]["rerank_enabled"] is False
    assert empty["debug"]["candidate_counts"]["final"] == 0

    service.ingest("lesson.txt", b"A small searchable lesson.")
    assert service.query("searchable", include_debug=False)["debug"] is None
