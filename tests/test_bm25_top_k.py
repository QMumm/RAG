"""Optimized lexical candidate selection must preserve full-corpus ranking semantics."""

import random
import sys
from types import SimpleNamespace

import pytest

from rag_learning.models import Chunk
from rag_learning.retrieval import BM25Retriever, tokenize


@pytest.fixture(params=[False, True], ids=["rank_bm25", "fallback"])
def retriever(request, monkeypatch):
    if request.param:
        monkeypatch.setitem(sys.modules, "rank_bm25", None)
    return BM25Retriever()


def exhaustive_results(retriever, chunks, query, limit, scope):
    """Reference the former full scan/sort, including corpus-order tie breaking."""
    query_tokens = tokenize(query)
    if not query_tokens or retriever._index is None:
        return []
    scores = retriever._index.get_scores(query_tokens)
    matches = [
        (index, chunk, float(scores[index]))
        for index, chunk in enumerate(chunks)
        if (scope is None or chunk.document_id in scope)
        and set(query_tokens).intersection(tokenize(chunk.text))
    ]
    matches.sort(key=lambda row: (-row[2], row[0]))
    return [(chunk, score) for _, chunk, score in matches[:limit]]


def test_top_k_matches_exhaustive_ranking_for_queries_and_scopes(retriever):
    rng = random.Random(7381)
    vocabulary = ["alpha", "beta", "gamma", "delta", "epsilon", "retrieval"]
    chunks = [
        Chunk(
            f"chunk-{index}", f"doc-{index % 5}", "lesson.txt",
            " ".join(rng.choices(vocabulary, k=rng.randrange(1, 22))),
        )
        for index in range(90)
    ]
    chunks.extend([
        Chunk("punctuation", "doc-0", "symbols.txt", "!!! 😀"),
        Chunk("empty", "doc-1", "empty.txt", ""),
    ])
    rng.shuffle(chunks)
    retriever.rebuild(chunks)

    for query in ("alpha", "beta gamma", "alpha alpha beta", "ＢＥＴＡ?", "unseen", "!!!"):
        for scope in (None, {"doc-2"}, {"doc-1", "doc-3"}, {"missing"}, set()):
            for limit in (1, 3, 20, 150):
                expected = exhaustive_results(retriever, chunks, query, limit, scope)
                assert retriever.search(query, limit, document_ids=scope) == expected


def test_equal_scores_follow_corpus_order_before_and_after_rebuild(retriever):
    chunks = [
        Chunk(key, "doc", "lesson.txt", "identical repeated evidence")
        for key in ("z-last-alphabetically", "a-first-alphabetically", "middle")
    ]
    retriever.rebuild(chunks)
    assert [chunk for chunk, _ in retriever.search("evidence", 2)] == chunks[:2]

    reordered = [chunks[2], chunks[0], chunks[1]]
    retriever.rebuild(reordered)
    assert [chunk for chunk, _ in retriever.search("evidence", 2)] == reordered[:2]


@pytest.mark.parametrize("score", [0.0, -0.5])
def test_matching_terms_keep_nonpositive_scores_and_ignore_nonmatches(monkeypatch, score):
    class FixedScores:
        def __init__(self, corpus):
            self.corpus = corpus

        def get_scores(self, query_tokens):
            terms = set(query_tokens)
            return [score if terms.intersection(tokens) else 0.0 for tokens in self.corpus]

    monkeypatch.setitem(sys.modules, "rank_bm25", SimpleNamespace(BM25Okapi=FixedScores))
    retriever = BM25Retriever()
    chunks = [
        Chunk("unrelated", "doc-0", "other.txt", "unrelated topic"),
        Chunk("second", "doc-1", "evidence.txt", "matching evidence"),
        Chunk("first", "doc-1", "evidence.txt", "matching evidence"),
    ]
    retriever.rebuild(chunks)

    assert retriever.search("evidence", 1) == [(chunks[1], score)]
    assert retriever.search("evidence", 5, document_ids={"doc-1"}) == [
        (chunks[1], score), (chunks[2], score),
    ]
    assert retriever.search("evidence", 5, document_ids={"doc-0"}) == []


def test_rebuild_discards_previous_terms_and_reassigns_candidate_positions(retriever):
    retriever.rebuild([
        Chunk("old", "removed", "old.txt", "obsolete evidence"),
        Chunk("retained", "doc", "lesson.txt", "retained evidence"),
    ])
    assert [chunk.chunk_id for chunk, _ in retriever.search("obsolete", 5)] == ["old"]

    replacement = [
        Chunk("new-first", "new", "new.txt", "fresh topic"),
        Chunk("retained", "doc", "lesson.txt", "retained evidence"),
        Chunk("new-last", "new", "new.txt", "fresh topic"),
    ]
    retriever.rebuild(replacement)
    assert retriever.search("obsolete", 5) == []
    assert [chunk.chunk_id for chunk, _ in retriever.search("retained", 5)] == ["retained"]
    assert [chunk.chunk_id for chunk, _ in retriever.search("fresh", 5)] == [
        "new-first", "new-last",
    ]

    retriever.rebuild([])
    assert retriever.search("fresh evidence", 5) == []
    retriever.rebuild([Chunk("symbols", "doc", "symbols.txt", "!!! 😀")])
    assert retriever.search("fresh evidence", 5) == []

    retriever.rebuild(replacement[::-1])
    assert [chunk.chunk_id for chunk, _ in retriever.search("fresh", 1)] == ["new-last"]
