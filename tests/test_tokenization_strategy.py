"""Lexical evidence comes from terms, with the same rules for queries and chunks."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from rag_learning.evaluation import evaluate_dataset, load_dataset
from rag_learning.evaluation_comparison import compare_evaluation_reports
from rag_learning.models import Chunk
from rag_learning.retrieval import BM25Retriever, tokenize

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("query", [".", "。", "?!！？", "—_+#", "😀 🐱", " \t\n "])
def test_punctuation_and_symbols_alone_do_not_retrieve(fallback, query, monkeypatch):
    if fallback:
        monkeypatch.setitem(sys.modules, "jieba", None)
    retriever = BM25Retriever()
    retriever.rebuild([
        Chunk("recipe", "recipe", "recipe.txt", "Tomatoes need careful cooking.。😀"),
        Chunk("search", "search", "search.txt", "RAG combines retrieval and generation.。🐱"),
    ])

    assert tokenize(query) == []
    assert retriever.search(query, 5) == []


@pytest.mark.parametrize("fallback", [False, True])
def test_an_unseen_term_does_not_match_shared_punctuation(fallback, monkeypatch):
    if fallback:
        monkeypatch.setitem(sys.modules, "jieba", None)
    retriever = BM25Retriever()
    retriever.rebuild([
        Chunk("recipe", "recipe", "recipe.txt", "Tomatoes need careful cooking."),
        Chunk("search", "search", "search.txt", "RAG combines retrieval and generation."),
    ])

    assert retriever.search("unseen.", 5) == []


@pytest.mark.parametrize("fallback", [False, True])
def test_mixed_identifiers_retain_their_letters_and_numbers(fallback, monkeypatch):
    if fallback:
        monkeypatch.setitem(sys.modules, "jieba", None)
    tokens = tokenize("C++ C# node.js v1.2.3 SKU-123 数据２０２６ Café")

    assert all(any(character.isalnum() for character in token) for token in tokens)
    joined = "".join(tokens)
    assert all(term in joined for term in ("c", "node", "js", "v1", "2", "3", "sku", "123"))
    assert "2026" in joined
    assert "café" in joined
    assert "数" in joined and "据" in joined
    assert all(token == token.strip().casefold() for token in tokens)


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("stored,query", [
    ("ＢＭ２５ ranks evidence", "BM25"),
    ("BM25 ranks evidence", "ＢＭ２５"),
    ("Café contains accents", "Cafe\u0301"),
    ("Cafe\u0301 contains accents", "CAFÉ"),
    ("Straße contains letters", "STRASSE"),
])
def test_equivalent_unicode_and_case_forms_retrieve_each_other(
    fallback, stored, query, monkeypatch,
):
    if fallback:
        monkeypatch.setitem(sys.modules, "jieba", None)
    retriever = BM25Retriever()
    retriever.rebuild([Chunk("matching", "matching", "matching.txt", stored)])

    assert [chunk.chunk_id for chunk, _ in retriever.search(query, 5)] == ["matching"]


@pytest.mark.parametrize("fallback", [False, True])
def test_a_corpus_without_lexical_terms_can_be_rebuilt_and_queried(fallback, monkeypatch):
    if fallback:
        monkeypatch.setitem(sys.modules, "jieba", None)
    retriever = BM25Retriever()
    retriever.rebuild([
        Chunk("empty", "empty", "empty.txt", ""),
        Chunk("punctuation", "punctuation", "punctuation.txt", "。?! 😀 +#"),
    ])

    assert retriever.search("RAG", 5) == []
    assert retriever.search("。", 5) == []
    assert retriever.search("RAG", 5, document_ids={"punctuation"}) == []

    retriever.rebuild([Chunk("real", "real", "real.txt", "RAG retrieves evidence.")])
    assert [chunk.chunk_id for chunk, _ in retriever.search("RAG?", 5)] == ["real"]
    retriever.rebuild([Chunk("symbols", "symbols", "symbols.txt", "！")])
    assert retriever.search("RAG", 5) == []


@pytest.mark.parametrize("fallback", [False, True])
def test_empty_token_chunks_keep_alignment_and_document_scope(fallback, monkeypatch):
    if fallback:
        monkeypatch.setitem(sys.modules, "jieba", None)
    retriever = BM25Retriever()
    retriever.rebuild([
        Chunk("empty-a", "empty", "empty.txt", "!!!"),
        Chunk("selected", "selected", "selected.txt", "evidence appears here."),
        Chunk("empty-b", "empty", "empty.txt", "😀"),
        Chunk("outside", "outside", "outside.txt", "evidence appears outside."),
    ])

    assert [chunk.chunk_id for chunk, _ in retriever.search(
        "evidence.", 5, document_ids={"selected"},
    )] == ["selected"]
    assert retriever.search("unseen.", 5) == []


def test_filtering_punctuation_keeps_negative_bm25_term_matches(monkeypatch):
    class NegativeScoreBM25:
        def __init__(self, corpus):
            self.corpus = corpus

        def get_scores(self, tokens):
            return [-0.5 if set(tokens).intersection(row) else 0 for row in self.corpus]

    monkeypatch.setitem(sys.modules, "rank_bm25", SimpleNamespace(BM25Okapi=NegativeScoreBM25))
    retriever = BM25Retriever()
    retriever.rebuild([Chunk("real", "real", "real.txt", "BM25 ranks matching terms.")])

    results = retriever.search("BM25?", 5)
    assert [(chunk.chunk_id, score) for chunk, score in results] == [("real", -0.5)]
    assert retriever.search("unseen.", 5) == []


def test_the_bundled_lexical_baseline_has_no_aggregate_or_query_regression():
    baseline = json.loads((ROOT / "docs/evaluation-baseline.json").read_text(encoding="utf-8"))
    report = evaluate_dataset(load_dataset(ROOT / "data/evaluation/v1/manifest.json"))
    comparison = compare_evaluation_reports(baseline, report)

    assert comparison["passed"] is True
    assert comparison["query_regressions"] == []
    assert all(
        values["delta"] == 0
        for values in comparison["metrics"]["bm25"].values()
    )
