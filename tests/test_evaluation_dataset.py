"""Keep the versioned teaching set varied and all evidence labels resolvable."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from rag_learning.evaluation import build_chunks, load_dataset, resolve_relevance
from rag_learning.models import Chunk

MANIFEST = Path(__file__).resolve().parents[1] / "data" / "evaluation" / "v1" / "manifest.json"


def test_teaching_dataset_declares_synthetic_provenance_and_has_varied_questions():
    dataset = load_dataset(MANIFEST)

    assert dataset.dataset_id == "rag-teaching-v1"
    assert dataset.version == 1
    assert dataset.synthetic is True
    assert len(dataset.documents) == 6
    assert len(dataset.queries) == 35
    assert len({query.query_id for query in dataset.queries}) == len(dataset.queries)
    assert sum(not query.answerable for query in dataset.queries) == 6
    assert any(len(query.relevance) > 1 for query in dataset.queries)
    assert any(
        len({label.document_id for label in query.relevance}) > 1
        for query in dataset.queries
    )


def test_teaching_labels_match_default_chunked_corpus():
    dataset = load_dataset(MANIFEST)
    chunks = build_chunks(dataset, chunk_size=250, chunk_overlap=40, chunk_strategy="paragraph")
    relevant = resolve_relevance(dataset, chunks)

    assert len(chunks) >= 20
    assert set(relevant) == {query.query_id for query in dataset.queries}
    for query in dataset.queries:
        assert bool(relevant[query.query_id]) is query.answerable
    assert all(chunk.chunk_id.startswith(f"{chunk.document_id}:") for chunk in chunks)


def test_teaching_dataset_fingerprint_and_chunk_ids_are_repeatable():
    first = load_dataset(MANIFEST)
    second = load_dataset(MANIFEST)

    assert first.fingerprint == second.fingerprint
    assert len(first.fingerprint) == 64
    assert [chunk.chunk_id for chunk in build_chunks(first)] == [
        chunk.chunk_id for chunk in build_chunks(second)
    ]


def _manifest():
    return {
        "id": "small-v1", "version": 1, "synthetic": True,
        "documents": [{"id": "first", "path": "first.md"}],
        "queries": [{
            "id": "q1", "question": "Which evidence?", "answerable": True,
            "relevance": [{"document_id": "first", "snippet": "known evidence"}],
        }],
    }


def _write_dataset(directory, manifest=None, *, text="known evidence"):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "first.md").write_text(text, encoding="utf-8")
    path = directory / "manifest.json"
    path.write_text(json.dumps(manifest or _manifest()), encoding="utf-8")
    return path


def test_fingerprint_tracks_labels_and_corpus_but_not_location_or_json_formatting(tmp_path):
    first_path = _write_dataset(tmp_path / "first")
    second_path = _write_dataset(tmp_path / "second")
    original = load_dataset(first_path)
    second_path.write_text(json.dumps(_manifest(), indent=4, sort_keys=True), encoding="utf-8")
    relocated = load_dataset(second_path)

    assert relocated.fingerprint == original.fingerprint
    assert build_chunks(relocated) == build_chunks(original)

    (second_path.parent / "first.md").write_text("changed evidence", encoding="utf-8")
    assert load_dataset(second_path).fingerprint != original.fingerprint
    changed_labels = _manifest()
    changed_labels["queries"][0]["question"] = "A different question"
    changed_path = _write_dataset(tmp_path / "labels", changed_labels)
    assert load_dataset(changed_path).fingerprint != original.fingerprint


@pytest.mark.parametrize("source", ["../outside.md", "/outside.md", "C:\\outside.md"])
def test_dataset_rejects_document_paths_outside_its_directory(tmp_path, source):
    manifest = _manifest()
    manifest["documents"][0]["path"] = source
    with pytest.raises(ValueError, match="inside the dataset directory"):
        load_dataset(_write_dataset(tmp_path, manifest))


@pytest.mark.parametrize("field", ["documents", "queries"])
def test_dataset_rejects_duplicate_ids(tmp_path, field):
    manifest = _manifest()
    manifest[field].append(deepcopy(manifest[field][0]))
    with pytest.raises(ValueError, match="Duplicate"):
        load_dataset(_write_dataset(tmp_path, manifest))


@pytest.mark.parametrize("mutation", [
    lambda value: value.update(version=True),
    lambda value: value.update(synthetic="yes"),
    lambda value: value.update(documents=[]),
    lambda value: value["queries"][0].update(question=" "),
    lambda value: value["queries"][0].update(answerable=False),
    lambda value: value["queries"][0]["relevance"][0].update(document_id="missing"),
    lambda value: value["queries"][0]["relevance"][0].update(snippet=""),
])
def test_dataset_rejects_invalid_metadata_and_labels(tmp_path, mutation):
    manifest = _manifest()
    mutation(manifest)
    with pytest.raises(ValueError):
        load_dataset(_write_dataset(tmp_path, manifest))


def test_relevance_uses_document_identity_and_normalizes_whitespace(tmp_path):
    dataset = load_dataset(_write_dataset(tmp_path, text="known\n evidence"))
    chunks = build_chunks(dataset)
    chunks.append(Chunk("unrelated", "other-document", "other.md", "known evidence"))

    assert resolve_relevance(dataset, chunks) == {"q1": {chunks[0].chunk_id}}
    with pytest.raises(ValueError, match="q1.*first"):
        resolve_relevance(dataset, chunks[1:])


def test_changed_chunking_cannot_silently_drop_evidence(tmp_path):
    dataset = load_dataset(_write_dataset(tmp_path))
    chunks = build_chunks(dataset, chunk_size=7, chunk_overlap=0, chunk_strategy="fixed")

    with pytest.raises(ValueError, match="not found"):
        resolve_relevance(dataset, chunks)


def test_relevance_rejects_duplicate_chunk_ids(tmp_path):
    dataset = load_dataset(_write_dataset(tmp_path))
    chunks = build_chunks(dataset)
    with pytest.raises(ValueError, match="Duplicate evaluation chunk id"):
        resolve_relevance(dataset, chunks + chunks)
