"""Scoped sparse BM25 queries must not rescore unrelated corpus rows."""

import sys

import pytest

from rag_learning.models import Chunk
from rag_learning.retrieval import BM25Retriever


class CountedRows(list):
    def __init__(self, values):
        super().__init__(values)
        self.visited = []

    def __iter__(self):
        for index in range(len(self)):
            yield self[index]

    def __getitem__(self, index):
        self.visited.append(index)
        return super().__getitem__(index)


@pytest.mark.parametrize("fallback", [False, True], ids=["rank_bm25", "fallback"])
@pytest.mark.parametrize("scoped", [False, True], ids=["all_documents", "selected_document"])
def test_sparse_scoped_query_scores_only_eligible_matches(monkeypatch, fallback, scoped):
    if fallback:
        monkeypatch.setitem(sys.modules, "rank_bm25", None)
    retriever = BM25Retriever()
    chunks = [
        Chunk(f"chunk-{index}", f"doc-{index % 2}", "notes.txt",
              "needle evidence" if index in {7, 8, 57} else "common background text")
        for index in range(300)
    ]
    retriever.rebuild(chunks)
    expected_scores = retriever._index.get_scores(["needle", "needle"])
    eligible = [7, 57] if scoped else [7, 8, 57]
    expected = sorted(
        [(chunks[index], float(expected_scores[index])) for index in eligible],
        key=lambda item: (-item[1], chunks.index(item[0])),
    )
    attribute = "term_frequencies" if fallback else "doc_freqs"
    counted = CountedRows(getattr(retriever._index, attribute))
    setattr(retriever._index, attribute, counted)

    scope = {"doc-1"} if scoped else None
    assert retriever.search("needle needle", 10, document_ids=scope) == expected
    assert set(counted.visited) == set(eligible)


def test_dense_query_preserves_vectorized_scoring_and_tie_order(monkeypatch):
    retriever = BM25Retriever()
    chunks = [Chunk(str(index), "doc", "notes.txt", "common evidence") for index in range(20)]
    retriever.rebuild(chunks)
    expected_scores = retriever._index.get_scores(["common"])
    monkeypatch.setattr(
        retriever._index, "get_batch_scores",
        lambda *_: pytest.fail("Dense query used sparse scoring"),
    )
    assert retriever.search("common", 3) == [
        (chunks[index], float(expected_scores[index])) for index in range(3)
    ]
