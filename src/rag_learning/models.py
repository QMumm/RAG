"""Small shared data objects used by ingestion, retrieval, and API layers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TextPage:
    text: str
    page_number: int | None = None


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    document_id: str
    source: str
    text: str
    page_number: int | None = None
    rank_score: float | None = None
    vector_rank: int | None = None
    bm25_rank: int | None = None
    rerank_score: float | None = None


@dataclass(frozen=True)
class Document:
    document_id: str
    filename: str
    stored_path: str
    size_bytes: int
    chunk_count: int
    created_at: str


@dataclass(frozen=True)
class DocumentChunkPage:
    document: Document
    total_chars: int
    min_chars: int | None
    max_chars: int | None
    max_page: int | None
    matched_count: int
    page: int
    chunks: list[tuple[int, Chunk]]
