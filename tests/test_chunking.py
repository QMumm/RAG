import pytest

from rag_learning.chunking import chunk_pages
from rag_learning.models import TextPage


def test_chunks_respect_size_and_keep_page_metadata():
    pages = [TextPage("甲" * 250, page_number=3), TextPage("乙" * 80, page_number=4)]
    chunks = chunk_pages(pages, max_chars=100, overlap=20)

    assert chunks
    assert all(len(text) <= 100 for text, _ in chunks)
    assert {page for _, page in chunks} == {3, 4}
    assert any(
        text[-20:] == next_text[:20]
        for (text, page), (next_text, next_page) in zip(chunks, chunks[1:])
        if page == next_page
    )


def test_paragraphs_are_grouped_until_limit():
    chunks = chunk_pages([TextPage("alpha\n\nbeta\n\ngamma")], max_chars=12, overlap=0)

    assert chunks == [("alpha\n\nbeta", None), ("gamma", None)]


def test_overlapping_paragraphs_preserve_word_boundaries():
    text = "a" * 75 + " tail\n\nhead " + "b" * 40

    chunks = chunk_pages([TextPage(text, page_number=2)], max_chars=100, overlap=20)

    assert len(chunks) == 2
    assert "tail\n\nhead" in chunks[1][0]
    assert all("tailhead" not in chunk for chunk, _ in chunks)
    assert all(len(chunk) <= 100 and page == 2 for chunk, page in chunks)


def test_paragraph_separator_is_counted_toward_the_chunk_limit():
    text = "a" * 90 + " tail\n\nhead " + "b" * 90

    chunks = chunk_pages([TextPage(text)], max_chars=100, overlap=20)

    assert all(len(chunk) <= 100 for chunk, _ in chunks)
    assert any("tail\n\nhead" in chunk for chunk, _ in chunks)


def test_fixed_strategy_creates_overlapping_windows():
    chunks = chunk_pages([TextPage("0123456789" * 3)], max_chars=12, overlap=4, strategy="fixed")

    assert chunks == [
        ("012345678901", None),
        ("890123456789", None),
        ("678901234567", None),
        ("456789", None),
    ]


def test_markdown_heading_strategy_keeps_heading_with_its_section():
    chunks = chunk_pages(
        [TextPage("# 第一章\n内容一\n\n## 第二节\n内容二")],
        max_chars=100,
        overlap=0,
        strategy="markdown_heading",
    )

    assert len(chunks) == 2
    assert chunks[0][0].startswith("# 第一章")
    assert chunks[1][0].startswith("## 第二节")


def test_markdown_overlap_does_not_leak_between_sections():
    chunks = chunk_pages(
        [TextPage("# Alpha\n" + "a" * 160 + "\n\n## Beta\n" + "b" * 160, 4)],
        max_chars=80, overlap=20, strategy="markdown_heading",
    )
    assert all(len(text) <= 80 and page == 4 for text, page in chunks)
    assert all(not ("a" * 10 in text and "b" * 10 in text) for text, _ in chunks)


@pytest.mark.parametrize("max_chars,overlap", [(0, 0), (80, -1), (80, 80)])
def test_invalid_chunk_parameters_are_rejected(max_chars, overlap):
    with pytest.raises(ValueError):
        chunk_pages([TextPage("example")], max_chars=max_chars, overlap=overlap)
