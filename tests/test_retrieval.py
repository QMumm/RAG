import sys
from types import SimpleNamespace

import pytest

from rag_learning.models import Chunk
from rag_learning.providers import ProviderError
from rag_learning.retrieval import BM25Retriever, apply_reranking, reciprocal_rank_fusion


def chunk(chunk_id: str) -> Chunk:
    return Chunk(chunk_id=chunk_id, document_id="doc", source="file.md", text=chunk_id)


def test_rrf_fuses_and_deduplicates_by_chunk_id():
    chunks = {key: chunk(key) for key in ("a", "b", "c")}
    fused = reciprocal_rank_fusion(
        [(chunks["a"], 1.0), (chunks["b"], 0.5)],
        [("b", 0.1), ("c", 0.2), ("a", 0.3)],
        chunks,
        rrf_k=60,
    )

    assert [item.chunk_id for item in fused] == ["b", "a", "c"]
    assert fused[0].bm25_rank == 2
    assert fused[0].vector_rank == 1
    assert len({item.chunk_id for item in fused}) == 3


def test_reranker_changes_order_and_preserves_ranks():
    candidates = [
        Chunk("a", "doc", "file.md", "a", rank_score=0.04, bm25_rank=1),
        Chunk("b", "doc", "file.md", "b", rank_score=0.03, vector_rank=1),
    ]

    class Reranker:
        def score(self, query, documents):
            return [0.1, 0.9]

    result = apply_reranking("query", candidates, Reranker(), top_k=1)

    assert [item.chunk_id for item in result] == ["b"]
    assert result[0].vector_rank == 1
    assert result[0].rerank_score == 0.9


@pytest.mark.parametrize("scores", [
    None, [], [True], ["0.5"], [None], [float("nan")], [float("inf")],
])
def test_reranking_rejects_invalid_scores_from_any_adapter(scores):
    reranker = SimpleNamespace(score=lambda query, documents: scores)

    with pytest.raises(ProviderError) as captured:
        apply_reranking("query", [chunk("a")], reranker, top_k=1)

    assert captured.value.category == "invalid_response"


def test_rrf_ignores_candidates_without_metadata():
    fused = reciprocal_rank_fusion([], [("unknown", 0.1)], {}, rrf_k=60)

    assert fused == []


@pytest.mark.parametrize("rrf_k", [-1, -60])
@pytest.mark.parametrize("has_candidates", [False, True])
def test_rrf_rejects_negative_smoothing_before_ranking(rrf_k, has_candidates):
    candidate = chunk("a")
    results = [(candidate, 1.0)] if has_candidates else []

    with pytest.raises(ValueError, match="rrf_k must be nonnegative"):
        reciprocal_rank_fusion(results, [], {"a": candidate}, rrf_k=rrf_k)


def test_rrf_accepts_zero_smoothing_with_one_based_ranks():
    chunks = {key: chunk(key) for key in ("a", "b")}

    fused = reciprocal_rank_fusion(
        [(chunks["a"], 1.0), (chunks["b"], 0.5)], [], chunks, rrf_k=0,
    )

    assert [candidate.chunk_id for candidate in fused] == ["a", "b"]
    assert [candidate.rank_score for candidate in fused] == [1.0, 0.5]


def test_bm25_returns_single_document_matches_even_when_scores_are_negative(monkeypatch):
    class NegativeScoreBM25:
        def __init__(self, corpus):
            self.corpus = corpus

        def get_scores(self, query_tokens):
            return [
                -0.5 if set(query_tokens).intersection(tokens) else 0.0
                for tokens in self.corpus
            ]

    monkeypatch.setitem(sys.modules, "rank_bm25", SimpleNamespace(BM25Okapi=NegativeScoreBM25))
    retriever = BM25Retriever()
    matching = Chunk("match", "doc", "lesson.md", "RAG uses BM25 ranking.")
    retriever.rebuild([matching])

    results = retriever.search("BM25 ranking", limit=5)

    assert [candidate.chunk_id for candidate, _ in results] == ["match"]
