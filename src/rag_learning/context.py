"""Expand ranked hits into bounded, source-preserving evidence windows."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from .models import Chunk


@dataclass(frozen=True)
class ContextWindow:
    anchor: Chunk
    text: str
    chunk_ids: tuple[str, ...]
    page_numbers: tuple[int, ...]

    @property
    def page_number(self) -> int | None:
        return min(self.page_numbers) if self.page_numbers else None

    @property
    def page_end(self) -> int | None:
        return max(self.page_numbers) if self.page_numbers else None


def _overlap(left: str, right: str) -> int:
    """Only remove substantial, exact suffix/prefix overlap from stored chunks."""
    if len(right) < 32:
        return 0
    start = left.find(right[:32], max(0, len(left) - len(right)))
    while start >= 0:
        size = len(left) - start
        if left[start:] == right[:size]:
            return size
        start = left.find(right[:32], start + 1)
    return 0


def _render(chunks: Sequence[Chunk]) -> str:
    sections: list[str] = []
    body = ""
    page: int | None = None
    for index, chunk in enumerate(chunks):
        if index and chunk.page_number != page:
            label = f"[第 {page} 页]\n" if page is not None else ""
            sections.append(label + body)
            body = ""
        page = chunk.page_number
        if body:
            overlap = _overlap(body, chunk.text)
            body += chunk.text[overlap:] if overlap else "\n\n" + chunk.text
        else:
            body = chunk.text
    if chunks:
        label = f"[第 {page} 页]\n" if page is not None else ""
        sections.append(label + body)
    return "\n\n".join(sections)


def _neighbors(chunks: Sequence[Chunk], position: int):
    """Prefer the current PDF page, then one immediately adjacent page block."""
    page = chunks[position].page_number
    if page is None:
        for index in (position - 1, position + 1):
            if 0 <= index < len(chunks) and chunks[index].page_number is None:
                yield index
        return
    start = end = position
    while start and chunks[start - 1].page_number == page:
        start -= 1
    while end + 1 < len(chunks) and chunks[end + 1].page_number == page:
        end += 1
    for distance in range(1, max(position - start, end - position) + 1):
        for index in (position - distance, position + distance):
            if start <= index <= end:
                yield index
    if start and chunks[start - 1].page_number == page - 1:
        yield start - 1
    if end + 1 < len(chunks) and chunks[end + 1].page_number == page + 1:
        yield end + 1


def build_context_windows(
    ranked: Sequence[Chunk],
    all_chunks: Sequence[Chunk],
    *,
    document_ids: set[str] | None = None,
    max_chars: int = 24_000,
    window_chars: int = 4_800,
) -> list[ContextWindow]:
    """Keep whole blocks and reserve room for later ranked evidence before expanding.

    ``all_chunks`` must retain ingestion order within each document. Missing
    anchors remain usable on their own; a page-number gap is never bridged.
    The budget includes page labels and separators in each window's text.
    """
    if max_chars <= 0 or window_chars <= 0:
        raise ValueError("Context character budgets must be positive")
    documents: dict[str, list[Chunk]] = defaultdict(list)
    positions: dict[tuple[str, str], int] = {}
    for chunk in all_chunks:
        if document_ids is not None and chunk.document_id not in document_ids:
            continue
        key = (chunk.document_id, chunk.chunk_id)
        if key not in positions:
            positions[key] = len(documents[chunk.document_id])
            documents[chunk.document_id].append(chunk)

    # Admit anchors in rank order before spending any space on neighbors.
    anchors: list[Chunk] = []
    costs: dict[str, int] = {}
    reserved = 0
    for anchor in ranked:
        if document_ids is not None and anchor.document_id not in document_ids:
            continue
        if anchor.chunk_id in costs:
            continue
        cost = len(_render([anchor]))
        if cost <= window_chars and reserved + cost <= max_chars:
            anchors.append(anchor)
            costs[anchor.chunk_id] = cost
            reserved += cost

    windows: list[ContextWindow] = []
    covered: set[str] = set()
    used = 0
    for anchor in anchors:
        if anchor.chunk_id in covered:
            continue
        reserved -= costs[anchor.chunk_id]
        selected = {anchor.chunk_id}
        parts = [anchor]
        text = _render(parts)
        document = documents.get(anchor.document_id, [])
        position = positions.get((anchor.document_id, anchor.chunk_id))
        if position is not None and document[position].page_number == anchor.page_number:
            left = right = position
            for index in _neighbors(document, position):
                # A skipped or already emitted block must not create a false join.
                if index not in (left - 1, right + 1):
                    continue
                neighbor = document[index]
                if neighbor.chunk_id in covered:
                    continue
                trial_parts = [neighbor, *parts] if index < left else [*parts, neighbor]
                trial_text = _render(trial_parts)
                recovered_reservation = costs.get(neighbor.chunk_id, 0)
                if (
                    len(trial_text) <= window_chars
                    and used + len(trial_text) + reserved - recovered_reservation <= max_chars
                ):
                    parts, text = trial_parts, trial_text
                    selected.add(neighbor.chunk_id)
                    reserved -= recovered_reservation
                    left, right = min(left, index), max(right, index)
        covered.update(selected)
        used += len(text)
        windows.append(ContextWindow(
            anchor=anchor,
            text=text,
            chunk_ids=tuple(chunk.chunk_id for chunk in parts),
            page_numbers=tuple(dict.fromkeys(
                chunk.page_number for chunk in parts if chunk.page_number is not None
            )),
        ))
    return windows
