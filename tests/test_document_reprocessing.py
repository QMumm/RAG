from pathlib import Path
from sqlite3 import IntegrityError

import pytest
from fastapi.testclient import TestClient
from test_service import FakeEmbedder, FakeGenerator, FakeReranker, make_service

from rag_learning.api import create_app, create_service
from rag_learning.config import Settings
from rag_learning.ingestion import DocumentParseError
from rag_learning.models import Chunk, TextPage
from rag_learning.service import IndexRebuildError
from rag_learning.storage import ChromaVectorStore, SQLiteRepository


def prepare(tmp_path, monkeypatch):
    service, repository, vectors = make_service(tmp_path)
    document = service.ingest('book.txt', b'DeepLearning and old damaged extraction.')
    monkeypatch.setattr('rag_learning.service.parse_document', lambda *_: [
        TextPage('Deep Learning uses neural networks.', 7),
    ])
    return service, repository, vectors, document


def test_reprocessing_replaces_text_vectors_and_bm25_without_replacing_document(
    tmp_path, monkeypatch,
):
    service, repository, vectors, original = prepare(tmp_path, monkeypatch)
    original_bytes = Path(original.stored_path).read_bytes()
    assert service.rebuild_index(reparse_documents=True) == 1
    document = repository.get_document(original.document_id)
    assert document == original
    assert Path(document.stored_path).read_bytes() == original_bytes
    chunks = repository.all_chunks()
    assert chunks[0].text == 'Deep Learning uses neural networks.'
    assert chunks[0].page_number == 7
    assert vectors.items[chunks[0].chunk_id][0].text == chunks[0].text
    result = service.query('neural networks', include_debug=True)
    assert result['sources'][0]['text'] == f'[第 7 页]\n{chunks[0].text}'
    assert result['sources'][0]['page_end'] == 7
    assert result['debug']['stages']['bm25'][0]['text'] == chunks[0].text
    assert service.health()['status'] == 'ok'


@pytest.mark.parametrize('failure', ['parse', 'embedding', 'vectors', 'commit'])
def test_failed_reprocessing_preserves_all_active_text_and_index(tmp_path, monkeypatch, failure):
    service, repository, vectors, original = prepare(tmp_path, monkeypatch)
    before_chunks = repository.all_chunks()
    before_vectors = dict(vectors.items)
    before_fingerprint = repository.get_index_fingerprint()

    def fail(*_):
        raise RuntimeError('simulated reprocessing failure')

    if failure == 'parse':
        monkeypatch.setattr('rag_learning.service.parse_document', fail)
    elif failure == 'embedding':
        monkeypatch.setattr(service.embedder, 'embed', fail)
    elif failure == 'vectors':
        monkeypatch.setattr(vectors, 'replace', fail)
    else:
        monkeypatch.setattr(repository, 'replace_chunks_and_index_state', fail)
    with pytest.raises((RuntimeError, IndexRebuildError)):
        service.rebuild_index(reparse_documents=True)
    assert repository.all_chunks() == before_chunks
    assert vectors.items == before_vectors
    assert repository.get_index_fingerprint() == before_fingerprint
    assert repository.get_document(original.document_id) == original
    assert service.health()['status'] == 'ok'


def test_repository_replacement_rolls_back_chunks_and_pointer_together(tmp_path, monkeypatch):
    service, repository, _, original = prepare(tmp_path, monkeypatch)
    repository.set_index_state(service.embedder.fingerprint, 'old-index')
    before = repository.all_chunks()
    bad_chunks = [Chunk('duplicate', original.document_id, original.filename, 'first'),
                  Chunk('duplicate', original.document_id, original.filename, 'second')]
    with pytest.raises(IntegrityError):
        repository.replace_chunks_and_index_state(bad_chunks, 'new-fingerprint', 'new-index')
    assert repository.all_chunks() == before
    assert repository.get_index_collection_name() == 'old-index'
    assert repository.get_index_fingerprint() == service.embedder.fingerprint


@pytest.mark.parametrize('source', ['missing', 'outside'])
def test_missing_or_untrusted_source_is_rejected_without_changing_index(
    tmp_path, monkeypatch, source,
):
    service, repository, vectors, document = prepare(tmp_path, monkeypatch)
    before = repository.all_chunks()
    if source == 'missing':
        Path(document.stored_path).unlink()
    else:
        with repository._connect() as connection:
            connection.execute(
                'UPDATE documents SET stored_path=?', (str(tmp_path / 'outside.txt'),),
            )
    with pytest.raises(DocumentParseError):
        service.rebuild_index(reparse_documents=True)
    assert repository.all_chunks() == before
    assert vectors.count() == len(before)


def test_http_reprocessing_refreshes_existing_source_and_preserves_document_selection(
    tmp_path, monkeypatch,
):
    service, repository, _, document = prepare(tmp_path, monkeypatch)
    with TestClient(create_app(service)) as client:
        response = client.post('/api/v1/index/rebuild?reparse_documents=true')
        assert response.status_code == 200
        assert response.json()['chunks_reembedded'] == 1
        result = client.post('/api/v1/query', json={
            'question': 'neural networks', 'document_ids': [document.document_id],
        })
        assert result.status_code == 200
        assert result.json()['sources'][0]['text'] == (
            '[第 7 页]\nDeep Learning uses neural networks.'
        )
        assert result.json()['sources'][0]['page_end'] == 7
    assert repository.list_documents()[0].document_id == document.document_id


def test_http_reprocessing_reports_missing_upload_and_keeps_old_index(tmp_path, monkeypatch):
    service, repository, _, document = prepare(tmp_path, monkeypatch)
    before = repository.all_chunks()
    Path(document.stored_path).unlink()
    with TestClient(create_app(service)) as client:
        response = client.post('/api/v1/index/rebuild?reparse_documents=true')
    assert response.status_code == 400
    assert response.json()['code'] == 'INVALID_DOCUMENT'
    assert str(tmp_path) not in response.text
    assert repository.all_chunks() == before


def test_normal_rebuild_still_uses_saved_text_and_does_not_read_source(tmp_path, monkeypatch):
    service, repository, _, document = prepare(tmp_path, monkeypatch)
    before = repository.all_chunks()
    Path(document.stored_path).unlink()
    assert service.rebuild_index() == len(before)
    assert repository.all_chunks() == before


def test_reprocessing_preserves_math_code_and_original_nonempty_page_numbers(tmp_path, monkeypatch):
    service, repository, _, _ = prepare(tmp_path, monkeypatch)
    formula = '𝑥² + 𝑦₁ ≤ α; ∑ᵢ pᵢ = 1'
    code = 'model.fit(x_train, y_train)'
    monkeypatch.setattr('rag_learning.service.parse_document', lambda *_: [
        TextPage('', 1), TextPage(formula, 2), TextPage('   ', 3), TextPage(code, 4),
    ])
    assert service.rebuild_index(reparse_documents=True) == 2
    assert [(chunk.text, chunk.page_number) for chunk in repository.all_chunks()] == [
        (formula, 2), (code, 4),
    ]


def test_empty_reparsed_document_cannot_erase_active_text(tmp_path, monkeypatch):
    service, repository, vectors, _ = prepare(tmp_path, monkeypatch)
    before_chunks = repository.all_chunks()
    before_vectors = dict(vectors.items)
    monkeypatch.setattr('rag_learning.service.parse_document', lambda *_: [TextPage('', 1)])
    with pytest.raises(DocumentParseError):
        service.rebuild_index(reparse_documents=True)
    assert repository.all_chunks() == before_chunks
    assert vectors.items == before_vectors


def test_actual_sqlite_pointer_failure_restores_old_text_and_chroma_after_restart(
    tmp_path, monkeypatch,
):
    embedder = FakeEmbedder()
    monkeypatch.setattr('rag_learning.api.create_providers', lambda _: (
        embedder, FakeGenerator(), FakeReranker(),
    ))
    service = create_service(Settings(data_dir=tmp_path))
    original = service.ingest('book.txt', b'DeepLearning and old extraction.')
    repository = service.repository
    old_name = service.vector_store._collection.name
    repository.set_index_state(embedder.fingerprint, old_name)
    before_chunks = repository.all_chunks()
    monkeypatch.setattr('rag_learning.service.parse_document', lambda *_: [
        TextPage('Deep Learning uses neural networks.', 7),
    ])
    with repository._connect() as connection:
        connection.execute(
            "CREATE TRIGGER reject_reparse_pointer BEFORE INSERT ON settings "
            "WHEN NEW.key='index_collection_name' "
            "BEGIN SELECT RAISE(ABORT, 'simulated commit failure'); END"
        )
    with pytest.raises(IndexRebuildError):
        service.rebuild_index(reparse_documents=True)

    restarted_repository = SQLiteRepository(repository.path)
    assert restarted_repository.all_chunks() == before_chunks
    assert restarted_repository.get_index_collection_name() == old_name
    assert restarted_repository.get_index_fingerprint() == embedder.fingerprint
    restarted_vectors = ChromaVectorStore(
        service.settings.chroma_dir, embedder.fingerprint, collection_name=old_name,
    )
    assert restarted_vectors.matches_chunk_ids([chunk.chunk_id for chunk in before_chunks])
    assert service.vector_store._collection.name == old_name
    assert [item.name for item in service.vector_store._client.list_collections()] == [old_name]
    assert service.query('old extraction')['sources'][0]['text'] == before_chunks[0].text
    assert repository.get_document(original.document_id) == original
