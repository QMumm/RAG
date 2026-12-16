"""Evidence expansion must not index documents that cannot contribute a window."""

import pytest

import rag_learning.context as context_module
from rag_learning.context import build_context_windows
from rag_learning.models import Chunk


class UnrelatedChunk(Chunk):
    def __getattribute__(self, name):
        if name == "chunk_id":
            pytest.fail("Built an adjacency entry for an unrelated document")
        return super().__getattribute__(name)


def test_only_admitted_anchor_documents_are_indexed_without_losing_neighbors():
    target = [
        Chunk(f"target:{index}", "target", "target.pdf", f"paragraph {index}", 7)
        for index in range(3)
    ]
    unrelated = UnrelatedChunk("other:0", "other", "other.pdf", "Unrelated text", 1)
    rejected = Chunk("too-large:0", "too-large", "large.pdf", "x" * 1000, 1)
    rejected_snapshot = UnrelatedChunk(
        rejected.chunk_id, rejected.document_id, rejected.source, rejected.text, 1,
    )

    windows = build_context_windows(
        [target[1], rejected], [unrelated, *target, rejected_snapshot],
        max_chars=200, window_chars=200,
    )

    assert windows == build_context_windows([target[1]], target, max_chars=200, window_chars=200)
    assert windows[0].chunk_ids == ("target:0", "target:1", "target:2")


def test_missing_anchor_stays_standalone_without_indexing_other_documents():
    anchor = Chunk("missing:0", "missing", "missing.txt", "Standalone evidence")
    unrelated = UnrelatedChunk("other:0", "other", "other.pdf", "Other text", 1)

    windows = build_context_windows([anchor], [unrelated])

    assert windows == build_context_windows([anchor], [])
    assert windows[0].chunk_ids == (anchor.chunk_id,)


def test_no_admitted_anchors_do_not_read_the_snapshot():
    class UnusedSnapshot:
        def __iter__(self):
            pytest.fail("Read the snapshot when no anchor can produce a window")

    anchor = Chunk("large:0", "large", "large.txt", "x" * 201)
    assert build_context_windows([anchor], UnusedSnapshot(), window_chars=200) == []
    assert build_context_windows([], UnusedSnapshot()) == []
    assert build_context_windows([anchor], UnusedSnapshot(), document_ids={"other"}) == []


def test_stops_examining_a_direction_after_its_first_blocked_neighbor(monkeypatch):
    chunks = [
        Chunk("doc:0", "doc", "doc.pdf", "left beyond gap", 1),
        Chunk("doc:1", "doc", "doc.pdf", "L" * 50, 1),
        Chunk("doc:2", "doc", "doc.pdf", "A", 1),
        Chunk("doc:3", "doc", "doc.pdf", "R1", 1),
        Chunk("doc:4", "doc", "doc.pdf", "R2", 1),
        Chunk("doc:5", "doc", "doc.pdf", "R" * 50, 1),
        *[
            Chunk(f"doc:{index}", "doc", "doc.pdf", "unreachable", 1)
            for index in range(6, 50_006)
        ],
    ]
    original = context_module._neighbors
    examined = 0

    def count_examined(*args, **kwargs):
        nonlocal examined
        for candidate in original(*args, **kwargs):
            examined += 1
            yield candidate

    monkeypatch.setattr(context_module, "_neighbors", count_examined)

    windows = build_context_windows([chunks[2]], chunks, max_chars=32, window_chars=32)

    assert windows[0].chunk_ids == ("doc:2", "doc:3", "doc:4")
    assert "L" * 50 not in windows[0].text
    assert "left beyond gap" not in windows[0].text
    assert windows[0].text.endswith("R2")
    assert examined < 10


@pytest.mark.parametrize("anchor_position", [0, 5_000, 9_999])
def test_full_window_does_not_read_the_rest_of_a_long_pdf_page(anchor_position):
    class CountedChunk(Chunk):
        page_reads = 0

        def __getattribute__(self, name):
            if name == "page_number":
                type(self).page_reads += 1
            return super().__getattribute__(name)

    chunks = [
        CountedChunk(
            f"doc:{index}", "doc", "doc.pdf", "A" if index == anchor_position else "X" * 100, 1,
        )
        for index in range(10_000)
    ]

    windows = build_context_windows(
        [chunks[anchor_position]], chunks, max_chars=32, window_chars=32,
    )

    assert windows[0].chunk_ids == (f"doc:{anchor_position}",)
    assert CountedChunk.page_reads < 32


def test_same_page_evidence_precedes_a_nearer_adjacent_page():
    chunks = [
        Chunk("doc:0", "doc", "doc.pdf", "L" * 20, 6),
        Chunk("doc:1", "doc", "doc.pdf", "A" * 5, 7),
        Chunk("doc:2", "doc", "doc.pdf", "R" * 20, 7),
        Chunk("doc:3", "doc", "doc.pdf", "F" * 100, 7),
    ]

    windows = build_context_windows([chunks[1]], chunks, max_chars=45, window_chars=45)

    assert windows[0].chunk_ids == ("doc:1", "doc:2")
    assert windows[0].text.endswith("R" * 20)


def test_adjacent_pdf_pages_contribute_only_their_nearest_block():
    chunks = [
        Chunk("doc:0", "doc", "doc.pdf", "far left", 6),
        Chunk("doc:1", "doc", "doc.pdf", "near left", 6),
        Chunk("doc:2", "doc", "doc.pdf", "anchor", 7),
        Chunk("doc:3", "doc", "doc.pdf", "near right", 8),
        Chunk("doc:4", "doc", "doc.pdf", "far right", 8),
    ]

    window = build_context_windows([chunks[2]], chunks)[0]

    assert window.chunk_ids == ("doc:1", "doc:2", "doc:3")
