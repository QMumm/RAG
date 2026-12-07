"""Load versioned evaluation corpora and resolve evidence against actual chunks."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Literal

from .chunking import chunk_pages
from .ingestion import parse_document
from .models import Chunk, TextPage
from .providers import EmbeddingProvider, ProviderError, Reranker
from .retrieval import BM25Retriever, apply_reranking, reciprocal_rank_fusion


@dataclass(frozen=True)
class EvaluationDocument:
    document_id: str
    source: str
    pages: tuple[TextPage, ...]


@dataclass(frozen=True)
class RelevanceLabel:
    document_id: str
    snippet: str


@dataclass(frozen=True)
class EvaluationQuery:
    query_id: str
    question: str
    answerable: bool
    relevance: tuple[RelevanceLabel, ...]


@dataclass(frozen=True)
class EvaluationDataset:
    dataset_id: str
    version: int
    synthetic: bool
    documents: tuple[EvaluationDocument, ...]
    queries: tuple[EvaluationQuery, ...]
    fingerprint: str


def _nonempty_string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value


def _records(value: object, field: str) -> list[dict]:
    if not isinstance(value, list) or not value or any(
        not isinstance(item, dict) for item in value
    ):
        raise ValueError(f"{field} must be a nonempty list of objects")
    return value


def _document_path(directory: Path, value: object) -> tuple[str, Path]:
    source = _nonempty_string(value, "document path").replace("\\", "/")
    relative = PurePosixPath(source)
    if (
        relative.is_absolute() or PureWindowsPath(source).drive
        or ".." in relative.parts
    ):
        raise ValueError("Document path must stay inside the dataset directory")
    target = (directory / relative).resolve()
    if not target.is_relative_to(directory):
        raise ValueError("Document path must stay inside the dataset directory")
    return relative.as_posix(), target


def load_dataset(manifest_path: str | Path) -> EvaluationDataset:
    """Read and validate a manifest and its contained files without external providers.

    The SHA-256 fingerprint covers canonical manifest content and source bytes,
    independently of the dataset's absolute location or JSON formatting.
    """
    manifest_path = Path(manifest_path).resolve()
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError(f"Could not read evaluation manifest: {manifest_path}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("Evaluation manifest must be an object")
    dataset_id = _nonempty_string(manifest.get("id"), "dataset id")
    version = manifest.get("version")
    if type(version) is not int or version < 1:
        raise ValueError("Dataset version must be a positive integer")
    synthetic = manifest.get("synthetic")
    if type(synthetic) is not bool:
        raise ValueError("Dataset synthetic must be a boolean")

    documents: list[EvaluationDocument] = []
    document_ids: set[str] = set()
    content_hashes: list[dict[str, str]] = []
    for record in _records(manifest.get("documents"), "documents"):
        document_id = _nonempty_string(record.get("id"), "document id")
        if document_id in document_ids:
            raise ValueError(f"Duplicate document id: {document_id}")
        document_ids.add(document_id)
        source, target = _document_path(manifest_path.parent, record.get("path"))
        try:
            content = target.read_bytes()
            pages = tuple(parse_document(source, content))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Could not read evaluation document: {document_id}") from exc
        documents.append(EvaluationDocument(document_id, source, pages))
        content_hashes.append({"id": document_id, "sha256": hashlib.sha256(content).hexdigest()})

    queries: list[EvaluationQuery] = []
    query_ids: set[str] = set()
    for record in _records(manifest.get("queries"), "queries"):
        query_id = _nonempty_string(record.get("id"), "query id")
        if query_id in query_ids:
            raise ValueError(f"Duplicate query id: {query_id}")
        query_ids.add(query_id)
        question = _nonempty_string(record.get("question"), f"{query_id} question")
        answerable = record.get("answerable")
        if type(answerable) is not bool:
            raise ValueError(f"{query_id} answerable must be a boolean")
        raw_labels = record.get("relevance")
        if not isinstance(raw_labels, list) or any(
            not isinstance(label, dict) for label in raw_labels
        ):
            raise ValueError(f"{query_id} relevance must be a list of objects")
        if answerable != bool(raw_labels):
            raise ValueError(f"{query_id} answerable must match whether relevance is nonempty")
        labels: list[RelevanceLabel] = []
        for label in raw_labels:
            document_id = _nonempty_string(label.get("document_id"), "label document_id")
            if document_id not in document_ids:
                raise ValueError(f"{query_id} references unknown document: {document_id}")
            snippet = _nonempty_string(label.get("snippet"), f"{query_id} snippet")
            labels.append(RelevanceLabel(document_id, snippet))
        queries.append(EvaluationQuery(query_id, question, answerable, tuple(labels)))

    canonical = json.dumps(
        {"manifest": manifest, "contents": content_hashes},
        ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return EvaluationDataset(
        dataset_id, version, synthetic, tuple(documents), tuple(queries),
        hashlib.sha256(canonical).hexdigest(),
    )


def build_chunks(
    dataset: EvaluationDataset, *, chunk_size: int = 250, chunk_overlap: int = 40,
    chunk_strategy: Literal["paragraph", "fixed", "markdown_heading"] = "paragraph",
) -> list[Chunk]:
    """Apply the application's chunker with deterministic, content-derived chunk IDs."""
    chunks: list[Chunk] = []
    for document in dataset.documents:
        pieces = chunk_pages(
            document.pages, max_chars=chunk_size, overlap=chunk_overlap,
            strategy=chunk_strategy,
        )
        for index, (text, page_number) in enumerate(pieces):
            identity = json.dumps(
                [chunk_size, chunk_overlap, chunk_strategy, text, page_number],
                ensure_ascii=False, separators=(",", ":"),
            ).encode("utf-8")
            digest = hashlib.sha256(identity).hexdigest()[:16]
            chunks.append(Chunk(
                f"{document.document_id}:{index}:{digest}", document.document_id,
                document.source, text, page_number,
            ))
    return chunks


def resolve_relevance(
    dataset: EvaluationDataset, chunks: Sequence[Chunk],
) -> dict[str, set[str]]:
    """Map every label to matching chunks in its document; reject lost evidence.

    Whitespace is normalized in the same way as text chunking. Evidence split
    across chunks is deliberately rejected, so changed chunking cannot silently
    produce an invalid benchmark.
    """
    by_document: dict[str, list[tuple[str, str]]] = {}
    seen_ids: set[str] = set()
    for chunk in chunks:
        if chunk.chunk_id in seen_ids:
            raise ValueError(f"Duplicate evaluation chunk id: {chunk.chunk_id}")
        seen_ids.add(chunk.chunk_id)
        normalized = re.sub(r"\s+", " ", chunk.text).strip()
        by_document.setdefault(chunk.document_id, []).append((chunk.chunk_id, normalized))

    relevant: dict[str, set[str]] = {}
    for query in dataset.queries:
        matched: set[str] = set()
        for label in query.relevance:
            snippet = re.sub(r"\s+", " ", label.snippet).strip()
            matches = {
                chunk_id for chunk_id, text in by_document.get(label.document_id, [])
                if snippet in text
            }
            if not matches:
                raise ValueError(
                    f"Evidence for {query.query_id} in {label.document_id} "
                    "was not found in the generated chunks"
                )
            matched.update(matches)
        relevant[query.query_id] = matched
    return relevant


def precision_at_k(ranked_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    if k <= 0 or not relevant_ids:
        return 0.0
    return len(set(ranked_ids[:k]) & relevant_ids) / k


def recall_at_k(ranked_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    if k <= 0 or not relevant_ids:
        return 0.0
    return len(set(ranked_ids[:k]) & relevant_ids) / len(relevant_ids)


def ndcg_at_k(ranked_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    if k <= 0 or not relevant_ids:
        return 0.0
    seen: set[str] = set()
    dcg = 0.0
    for rank, chunk_id in enumerate(ranked_ids[:k], start=1):
        if chunk_id in relevant_ids and chunk_id not in seen:
            dcg += 1.0 / math.log2(rank + 1)
        seen.add(chunk_id)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant_ids), k) + 1))
    return dcg / ideal


def reciprocal_rank(ranked_ids: Sequence[str], relevant_ids: set[str]) -> float:
    return next(
        (1.0 / rank for rank, chunk_id in enumerate(ranked_ids, 1) if chunk_id in relevant_ids),
        0.0,
    )


def ranking_metrics(
    ranked_ids: Sequence[str], relevant_ids: set[str], k: int,
) -> dict[str, float]:
    return {
        "precision": precision_at_k(ranked_ids, relevant_ids, k),
        "recall": recall_at_k(ranked_ids, relevant_ids, k),
        "ndcg": ndcg_at_k(ranked_ids, relevant_ids, k),
        "hit_rate": float(k > 0 and bool(set(ranked_ids[:k]) & relevant_ids)),
        "mrr": reciprocal_rank(ranked_ids, relevant_ids),
    }


@dataclass(frozen=True)
class EvaluationOptions:
    chunk_size: int = 250
    chunk_overlap: int = 40
    chunk_strategy: Literal["paragraph", "fixed", "markdown_heading"] = "paragraph"
    candidates: int = 20
    k: int = 3
    rrf_k: int = 60

    def validate(self) -> None:
        if self.chunk_size < 1 or not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("Chunk size must be positive and overlap must be smaller")
        if self.chunk_strategy not in {"paragraph", "fixed", "markdown_heading"}:
            raise ValueError("Unknown chunk strategy")
        if self.k < 1 or self.candidates < self.k:
            raise ValueError("Candidates must be at least k, and k must be positive")
        if self.rrf_k < 0:
            raise ValueError("RRF constant must be nonnegative")


def _embed_batches(embedder: EmbeddingProvider, texts: Sequence[str]) -> list[list[float]]:
    vectors: list[list[float]] = []
    dimension: int | None = None
    for start in range(0, len(texts), 64):
        batch = texts[start : start + 64]
        result = embedder.embed(batch)
        if len(result) != len(batch):
            raise ProviderError(
                "Embedding count does not match inputs", category="invalid_response",
            )
        for vector in result:
            if not vector or any(
                isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in vector
            ):
                raise ProviderError("Invalid evaluation embedding", category="invalid_response")
            if dimension is None:
                dimension = len(vector)
            if len(vector) != dimension:
                raise ProviderError("Embedding dimensions changed", category="invalid_response")
        vectors.extend(result)
    return vectors


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ProviderError("Query embedding dimension changed", category="invalid_response")
    # Scale before normalization to avoid overflow for large finite provider values.
    left_scale, right_scale = max(map(abs, left)), max(map(abs, right))
    if not left_scale or not right_scale:
        return 0.0
    left = [value / left_scale for value in left]
    right = [value / right_scale for value in right]
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    return dot / (math.sqrt(sum(a * a for a in left)) * math.sqrt(sum(b * b for b in right)))


def evaluate_dataset(
    dataset: EvaluationDataset,
    options: EvaluationOptions | None = None,
    *,
    embedder: EmbeddingProvider | None = None,
    reranker: Reranker | None = None,
) -> dict:
    """Compare the service's retrieval stages and return a reproducible JSON report.

    Omitting the embedder runs BM25 without any model service. A reranker requires
    embeddings; absence of a reranker is reported as skipped, never as a scored model.
    Unanswerable queries have null metrics and are excluded from method averages.
    """
    options = options or EvaluationOptions()
    options.validate()
    if reranker is not None and embedder is None:
        raise ValueError("Reranking evaluation requires an embedding provider")
    chunks = build_chunks(
        dataset, chunk_size=options.chunk_size, chunk_overlap=options.chunk_overlap,
        chunk_strategy=options.chunk_strategy,
    )
    relevant = resolve_relevance(dataset, chunks)
    bm25 = BM25Retriever()
    bm25.rebuild(chunks)
    chunk_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    answerable = [query for query in dataset.queries if query.answerable]
    vectors = _embed_batches(embedder, [chunk.text for chunk in chunks]) if embedder else []
    query_vectors = (
        _embed_batches(embedder, [query.question for query in answerable]) if embedder else []
    )
    methods = ["bm25"] + (["vector", "rrf"] if embedder else [])
    if reranker is not None:
        methods.append("rerank")
    scores: dict[str, list[dict[str, float]]] = {method: [] for method in methods}
    rows: list[dict] = []
    query_index = 0
    for query in dataset.queries:
        if not query.answerable:
            rows.append({"query_id": query.query_id, "answerable": False, "metrics": None})
            continue
        lexical = bm25.search(query.question, options.candidates)
        rankings = {"bm25": [chunk.chunk_id for chunk, _ in lexical]}
        if embedder is not None:
            vector = sorted(
                (
                    (chunk.chunk_id, _cosine(query_vectors[query_index], embedding))
                    for chunk, embedding in zip(chunks, vectors, strict=True)
                ),
                key=lambda item: (-item[1], item[0]),
            )[: options.candidates]
            fused = reciprocal_rank_fusion(lexical, vector, chunk_by_id, rrf_k=options.rrf_k)
            rankings["vector"] = [chunk_id for chunk_id, _ in vector]
            rankings["rrf"] = [chunk.chunk_id for chunk in fused]
            if reranker is not None:
                reranked = apply_reranking(
                    query.question, fused[: options.candidates], reranker, options.candidates,
                )
                rankings["rerank"] = [chunk.chunk_id for chunk in reranked]
        query_index += 1
        metrics = {
            method: ranking_metrics(ids, relevant[query.query_id], options.k)
            for method, ids in rankings.items()
        }
        for method, values in metrics.items():
            scores[method].append(values)
        rows.append({
            "query_id": query.query_id, "answerable": True,
            "relevant_ids": sorted(relevant[query.query_id]),
            "rankings": rankings, "metrics": metrics,
        })
    averages = {
        method: {
            key: sum(row[key] for row in values) / len(values) for key in values[0]
        } if values else None
        for method, values in scores.items()
    }
    return {
        "schema_version": 1,
        "dataset": {
            "id": dataset.dataset_id, "version": dataset.version, "synthetic": dataset.synthetic,
            "fingerprint": dataset.fingerprint, "documents": len(dataset.documents),
            "queries": len(dataset.queries), "answerable": len(answerable),
            "unanswerable": len(dataset.queries) - len(answerable), "chunks": len(chunks),
        },
        "config": {
            "chunk_size": options.chunk_size, "chunk_overlap": options.chunk_overlap,
            "chunk_strategy": options.chunk_strategy, "candidates": options.candidates,
            "k": options.k, "rrf_k": options.rrf_k,
            "embedding_provider": type(embedder).__name__ if embedder else None,
            "embedding_model": getattr(embedder, "model", None),
            "reranker": type(reranker).__name__ if reranker else None,
        },
        "skipped": {
            **({"vector": "lexical_only", "rrf": "lexical_only"} if embedder is None else {}),
            **({"rerank": "not_enabled"} if reranker is None else {}),
        },
        "metrics": averages, "results": rows,
    }
