"""Small document selections must not enumerate corpus-wide common-term postings."""

import sys

import pytest

from rag_learning.models import Chunk
from rag_learning.retrieval import BM25Retriever


class CountedPostings(list):
    def __init__(self, values):
        super().__init__(values)
        self.visits = 0

    def __iter__(self):
        for index in range(len(self)):
            yield self[index]

    def __getitem__(self, index):
        self.visits += 1
        return super().__getitem__(index)


@pytest.mark.parametrize("fallback", [False, True], ids=["rank_bm25", "fallback"])
def test_small_scope_does_not_scan_global_common_term_postings(monkeypatch, fallback):
    if fallback:
        monkeypatch.setitem(sys.modules, "rank_bm25", None)
    retriever = BM25Retriever()
    selected = {7, 6001, 9999}
    chunks = [
        Chunk(str(index), "selected" if index in selected else "outside", "notes.txt",
              "common evidence" if index != 6001 else "different evidence")
        for index in range(12000)
    ]
    retriever.rebuild(chunks)
    expected = retriever.search("common common", 10, document_ids={"selected"})
    assert {chunk.chunk_id for chunk, _ in expected} == {"7", "9999"}
    postings = CountedPostings(retriever._postings["common"])
    retriever._postings["common"] = postings

    assert retriever.search("common common", 10, document_ids={"selected"}) == expected
    # Three eligible rows need only logarithmic probes in the sorted posting list.
    assert postings.visits <= 60


def test_rare_terms_keep_short_posting_scan_with_large_selection():
    retriever = BM25Retriever()
    chunks = [
        Chunk(str(index), "selected" if index < 999 else "outside", "notes.txt",
              "rare evidence" if index in {7, 999} else "common evidence")
        for index in range(1000)
    ]
    retriever.rebuild(chunks)
    postings = CountedPostings(retriever._postings["rare"])
    retriever._postings["rare"] = postings

    assert [chunk.chunk_id for chunk, _ in retriever.search(
        "rare", 10, document_ids={"selected"},
    )] == ["7"]
    assert postings.visits <= 2


def test_scope_positions_are_replaced_on_rebuild():
    retriever = BM25Retriever()
    retriever.rebuild([Chunk("old", "removed", "old.txt", "common evidence")])
    replacement = [
        Chunk(str(index), "selected" if index in {2, 19} else "outside", "notes.txt",
              "common evidence")
        for index in range(20)
    ]
    retriever.rebuild(replacement)
    assert retriever.search("common", 10, document_ids={"removed"}) == []
    assert [chunk.chunk_id for chunk, _ in retriever.search(
        "common", 10, document_ids={"selected", "missing"},
    )] == ["2", "19"]

    retriever.rebuild(replacement[::-1])
    assert [chunk.chunk_id for chunk, _ in retriever.search(
        "common", 10, document_ids={"selected"},
    )] == ["19", "2"]
    retriever.rebuild([])
    assert retriever.search("common", 10, document_ids={"selected"}) == []


def test_duplicate_scope_ids_do_not_become_an_unscoped_query():
    retriever = BM25Retriever()
    chunks = [
        Chunk("selected", "selected", "selected.txt", "common evidence"),
        Chunk("outside", "outside", "outside.txt", "common evidence"),
    ]
    retriever.rebuild(chunks)

    assert [chunk.chunk_id for chunk, _ in retriever.search(
        "common", 10, document_ids=["selected", "selected"],
    )] == ["selected"]
