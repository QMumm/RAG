"""Keep long-paragraph boundaries bounded while preserving existing grouping."""

import random

import pytest

from rag_learning.chunking import _split_long_paragraph, chunk_pages
from rag_learning.models import TextPage


def bounded_reference(text, max_chars):
    """The previous suffix-copying algorithm, with its search boundary corrected."""
    pieces = []
    remaining = text.strip()
    while len(remaining) > max_chars:
        cut = remaining.rfind("。", 0, max_chars)
        if cut < max_chars // 2:
            cut = remaining.rfind(" ", 0, max_chars)
        if cut < max_chars // 2:
            cut = max_chars
        else:
            cut += 1
        pieces.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    if remaining:
        pieces.append(remaining)
    return pieces


@pytest.mark.parametrize("position", [99, 100, 101])
def test_sentence_boundary_never_creates_oversized_intermediate_piece(position):
    text = "甲" * position + "。末尾证据"

    pieces = _split_long_paragraph(text, 100)

    assert pieces
    assert all(0 < len(piece) <= 100 for piece in pieces)
    assert "".join(pieces) == text
    if position == 99:
        assert pieces[0].endswith("。")
    else:
        assert pieces[0] == "甲" * 100


@pytest.mark.parametrize("strategy", ["paragraph", "markdown_heading", "fixed"])
@pytest.mark.parametrize("overlap", [0, 20, 99])
def test_boundary_sentence_stays_with_following_text_and_keeps_pages(strategy, overlap):
    pages = [TextPage("甲" * 100 + "。末尾证据", 2), TextPage("乙" * 100 + "。次页证据", 9)]

    chunks = chunk_pages(pages, max_chars=100, overlap=overlap, strategy=strategy)

    assert all(0 < len(text) <= 100 for text, _ in chunks)
    assert {page for _, page in chunks} == {2, 9}
    assert any("。末尾证据" in text for text, page in chunks if page == 2)
    assert any("。次页证据" in text for text, page in chunks if page == 9)
    assert all("乙" not in text for text, page in chunks if page == 2)
    assert all("甲" not in text for text, page in chunks if page == 9)


@pytest.mark.parametrize("max_chars", [1, 2, 7, 80, 100])
def test_cursor_matches_bounded_reference_for_mixed_text_and_whitespace(max_chars):
    randomizer = random.Random(1207)
    examples = [
        "", " \t\r\n\u3000 ", "中文English" * 50,
        "  第一段。\r\nSecond sentence with words.\t" * 40,
        "a" * 100 + " " * 150 + "尾段。", "甲" * 100 + "。tail",
    ]
    alphabet = "甲乙中文abcXYZ012。 \t\r\n\u3000\u00a0"
    examples.extend(
        "".join(randomizer.choice(alphabet) for _ in range(randomizer.randrange(500)))
        for _ in range(40)
    )
    for text in examples:
        pieces = _split_long_paragraph(text, max_chars)
        assert pieces == bounded_reference(text, max_chars)
        assert all(0 < len(piece) <= max_chars for piece in pieces)
        assert "".join("".join(pieces).split()) == "".join(text.split())


@pytest.mark.parametrize("strategy", ["paragraph", "markdown_heading"])
@pytest.mark.parametrize("overlap", [0, 20, 99])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_grouping_matches_bounded_reference_across_sections_and_pages(
    monkeypatch, strategy, overlap, newline,
):
    text = newline.join([
        "# 中文章节", "甲" * 100 + "。结束", "", "英文 English words " * 20,
        "", "## Next section", "乙" * 320,
    ])
    pages = [TextPage(text, 3), TextPage(" \t。另页。 " + "tail " * 70, 4), TextPage("  ", 5)]
    actual = chunk_pages(pages, max_chars=100, overlap=overlap, strategy=strategy)
    with monkeypatch.context() as reference:
        reference.setattr("rag_learning.chunking._split_long_paragraph", bounded_reference)
        expected = chunk_pages(pages, max_chars=100, overlap=overlap, strategy=strategy)

    assert actual == expected
    assert {page for _, page in actual} == {3, 4}
    assert all(0 < len(chunk) <= 100 for chunk, _ in actual)
