"""BM25, vector retrieval, reciprocal-rank fusion, and optional reranking."""

from __future__ import annotations

import math
import re
import unicodedata
from bisect import bisect_left
from collections import Counter
from collections.abc import Sequence
from heapq import nsmallest

from .models import Chunk
from .providers import validate_rerank_scores


def tokenize(text: str) -> list[str]:
    """Normalize term variants; punctuation alone is not shared lexical evidence."""
    text = unicodedata.normalize("NFKC", text).casefold()
    try:
        import jieba

        tokens = jieba.cut(text)
    except ImportError:
        # Preserve the character-level Chinese fallback and Unicode words/numbers.
        tokens = re.findall(r"[\u4e00-\u9fff]|[^\W_]+", text)
    return [
        token.strip() for token in tokens
        if any(character.isalnum() for character in token)
    ]


class BM25Retriever:
    def __init__(self):
        self.chunks: list[Chunk] = []
        self._tokens: list[list[str]] = []
        self._postings: dict[str, list[int]] = {}
        self._document_indices: dict[str, list[int]] = {}
        self._index = None

    def rebuild(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = list(chunks)
        self._tokens = [tokenize(chunk.text) for chunk in self.chunks]
        self._postings = {}
        self._document_indices = {}
        for index, tokens in enumerate(self._tokens):
            self._document_indices.setdefault(self.chunks[index].document_id, []).append(index)
            for term in set(tokens):
                self._postings.setdefault(term, []).append(index)
        if not self.chunks or not any(self._tokens):
            self._index = None
            return
        try:
            from rank_bm25 import BM25Okapi

            self._index = BM25Okapi(self._tokens)
        except ImportError:
            self._index = _SimpleBM25(self._tokens)

    def search(
        self, query: str, limit: int, *, document_ids: set[str] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Rank selected documents with the existing corpus-wide IDF before truncation."""
        if self._index is None or (document_ids is not None and not document_ids):
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        scope_ids = set(document_ids) if document_ids is not None else None
        matching_indices: set[int] = set()
        scope_size = (
            sum(len(self._document_indices.get(document_id, ())) for document_id in scope_ids)
            if scope_ids is not None else 0
        )
        if document_ids is not None and not scope_size:
            return []
        scoped_indices: list[int] | None = None
        filter_scope = False
        for term in set(query_tokens):
            postings = self._postings.get(term, ())
            if scope_ids is None or scope_size == len(self.chunks):
                matching_indices.update(postings)
            elif scope_size * len(postings).bit_length() < len(postings):
                # Common terms can hit almost the entire corpus. Probe the sorted
                # postings from a small document selection instead of reading them all.
                if scoped_indices is None:
                    scoped_indices = [
                        index for document_id in scope_ids
                        for index in self._document_indices.get(document_id, ())
                    ]
                for index in scoped_indices:
                    position = bisect_left(postings, index)
                    if position < len(postings) and postings[position] == index:
                        matching_indices.add(index)
            else:
                # Rare terms already have short postings; avoid expanding a large scope.
                matching_indices.update(postings)
                filter_scope = True
        if filter_scope:
            matching_indices = {
                index for index in matching_indices
                if self.chunks[index].document_id in scope_ids
            }
        if not matching_indices:
            return []
        # Keep corpus-wide BM25 scores, including zero and negative matches.
        # Batch scoring avoids scanning unrelated term-frequency rows for sparse
        # queries. Dense queries use the vectorized full-corpus path to avoid
        # allocating another candidate/score mapping for most of the corpus.
        batch_scores = getattr(self._index, "get_batch_scores", None)
        if callable(batch_scores) and len(matching_indices) * 2 < len(self.chunks):
            candidate_indices = list(matching_indices)
            scores = batch_scores(query_tokens, candidate_indices)
            if len(scores) != len(candidate_indices):
                raise ValueError("BM25 scores must match candidate count")
            ranked_positions = nsmallest(
                limit, range(len(candidate_indices)),
                key=lambda position: (-float(scores[position]), candidate_indices[position]),
            )
            return [
                (self.chunks[candidate_indices[position]], float(scores[position]))
                for position in ranked_positions
            ]
        # Keep support for lightweight adapters that only expose get_scores.
        scores = self._index.get_scores(query_tokens)
        ranked = nsmallest(
            limit, matching_indices, key=lambda index: (-float(scores[index]), index),
        )
        return [(self.chunks[index], float(scores[index])) for index in ranked]


class _SimpleBM25:
    """Small BM25 fallback so the core ranking logic remains runnable without the extra."""

    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.corpus = corpus
        self.k1, self.b = k1, b
        self.lengths = [len(tokens) for tokens in corpus]
        self.average_length = sum(self.lengths) / len(self.lengths) if corpus else 0
        document_frequency: Counter[str] = Counter()
        self.term_frequencies = [Counter(tokens) for tokens in corpus]
        for frequencies in self.term_frequencies:
            document_frequency.update(frequencies.keys())
        self.idf = {
            term: math.log(1 + (len(corpus) - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        return self.get_batch_scores(query_tokens, range(len(self.corpus)))

    def get_batch_scores(self, query_tokens: list[str], doc_ids: Sequence[int]) -> list[float]:
        scores = [0.0] * len(doc_ids)
        for output_index, index in enumerate(doc_ids):
            frequencies = self.term_frequencies[index]
            length_norm = (
                self.k1 * (1 - self.b + self.b * self.lengths[index] / self.average_length)
                if self.average_length else 0
            )
            for term in query_tokens:
                frequency = frequencies.get(term, 0)
                if frequency:
                    scores[output_index] += (
                        self.idf[term] * frequency * (self.k1 + 1) / (frequency + length_norm)
                    )
        return scores


def reciprocal_rank_fusion(
    bm25_results: Sequence[tuple[Chunk, float]],
    vector_results: Sequence[tuple[str, float]],
    chunks_by_id: dict[str, Chunk],
    *,
    rrf_k: int = 60,
) -> list[Chunk]:
    """Fuse rankings by stable chunk ID, with one-based ranks and deterministic tie-breaking."""
    if rrf_k < 0:
        raise ValueError("rrf_k must be nonnegative")
    scores: dict[str, float] = {}
    ranks: dict[str, dict[str, int]] = {}
    for source, results in (("bm25", bm25_results), ("vector", vector_results)):
        seen: set[str] = set()
        for rank, item in enumerate(results, start=1):
            chunk_id = item[0].chunk_id if source == "bm25" else item[0]
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            ranks.setdefault(chunk_id, {})[source] = rank

    ordered = sorted(scores, key=lambda key: (-scores[key], key))
    return [
        Chunk(
            chunk_id=chunks_by_id[key].chunk_id,
            document_id=chunks_by_id[key].document_id,
            source=chunks_by_id[key].source,
            text=chunks_by_id[key].text,
            page_number=chunks_by_id[key].page_number,
            rank_score=scores[key],
            vector_rank=ranks.get(key, {}).get("vector"),
            bm25_rank=ranks.get(key, {}).get("bm25"),
        )
        for key in ordered
        if key in chunks_by_id
    ]


def apply_reranking(query: str, candidates: Sequence[Chunk], reranker, top_k: int) -> list[Chunk]:
    if not candidates:
        return []
    scores = validate_rerank_scores(
        reranker.score(query, [chunk.text for chunk in candidates]), len(candidates)
    )
    ranked = sorted(
        zip(candidates, scores, strict=True),
        key=lambda item: (-float(item[1]), -(item[0].rank_score or 0.0), item[0].chunk_id),
    )
    return [
        Chunk(
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            source=chunk.source,
            text=chunk.text,
            page_number=chunk.page_number,
            rank_score=chunk.rank_score,
            vector_rank=chunk.vector_rank,
            bm25_rank=chunk.bm25_rank,
            rerank_score=float(score),
        )
        for chunk, score in ranked[:top_k]
    ]
