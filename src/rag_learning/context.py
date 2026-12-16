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


def _neighbors(chunks: Sequence[Chunk], position: int, blocked: set[str] | None = None):
    """Prefer the current PDF page, then one immediately adjacent page block."""
    blocked = blocked if blocked is not None else set()
    page = chunks[position].page_number
    if page is None:
        for index, direction in ((position - 1, "left"), (position + 1, "right")):
            if direction in blocked or not 0 <= index < len(chunks):
                continue
            if chunks[index].page_number is None:
                yield index, direction
        return

    cursors = {"left": position - 1, "right": position + 1}
    active = {direction for direction in cursors if direction not in blocked}
    adjacent_page: dict[str, int] = {}

    # Advance both sides in distance order without first walking to the ends
    # of a potentially very large PDF page. A neighboring page is held until
    # every same-page candidate has had its turn.
    while active:
        progressed = False
        for direction in ("left", "right"):
            if direction not in active or direction in blocked:
                active.discard(direction)
                continue
            index = cursors[direction]
            if not 0 <= index < len(chunks):
                active.remove(direction)
                continue
            candidate_page = chunks[index].page_number
            if candidate_page == page:
                cursors[direction] += -1 if direction == "left" else 1
                progressed = True
                yield index, direction
                continue
            is_adjacent_page = (
                candidate_page == page - 1 if direction == "left" else candidate_page == page + 1
            )
            if is_adjacent_page:
                adjacent_page[direction] = index
            active.remove(direction)
        if not progressed and not active:
            break

    for direction in ("left", "right"):
        if direction not in blocked and direction in adjacent_page:
            yield adjacent_page[direction], direction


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

    if not anchors:
        return []

    # Only admitted anchors can produce windows. Avoid allocating adjacency
    # entries for the rest of the corpus, including over-budget anchor documents.
    context_documents = {anchor.document_id for anchor in anchors}
    documents: dict[str, list[Chunk]] = defaultdict(list)
    positions: dict[tuple[str, str], int] = {}
    for chunk in all_chunks:
        if chunk.document_id not in context_documents:
            continue
        key = (chunk.document_id, chunk.chunk_id)
        if key not in positions:
            positions[key] = len(documents[chunk.document_id])
            documents[chunk.document_id].append(chunk)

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
            blocked: set[str] = set()
            for index, direction in _neighbors(document, position, blocked):
                # A skipped or already emitted block must not create a false join.
                adjacent = left - 1 if direction == "left" else right + 1
                if index != adjacent:
                    blocked.add(direction)
                    continue
                neighbor = document[index]
                if neighbor.chunk_id in covered:
                    blocked.add(direction)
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
                else:
                    blocked.add(direction)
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
