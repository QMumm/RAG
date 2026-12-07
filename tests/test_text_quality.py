"""PDF extraction repairs must be conservative and retain source page numbers."""

from types import SimpleNamespace

import pytest

from rag_learning.ingestion import parse_document


def extracted_pages(monkeypatch, *texts):
    """Exercise the public parser while fixing the PDF extractor's raw text."""
    pages = [SimpleNamespace(extract_text=lambda text=text, **_kwargs: text) for text in texts]
    monkeypatch.setattr("pypdf.PdfReader", lambda _content: SimpleNamespace(pages=pages))
    return parse_document("book.pdf", b"%PDF-1.7 mocked extraction")


def extraction_choices(monkeypatch, plain, layout):
    calls = []

    def extract_text(**kwargs):
        calls.append(kwargs)
        if kwargs.get("extraction_mode") == "layout":
            if isinstance(layout, Exception):
                raise layout
            return layout
        return plain

    monkeypatch.setattr("pypdf.PdfReader", lambda _content: SimpleNamespace(pages=[
        SimpleNamespace(extract_text=extract_text),
    ]))
    pages = parse_document("book.pdf", b"%PDF-1.7 mocked extraction")
    return pages, calls


def test_pdf_restores_missing_word_spacing_from_layout_positions(monkeypatch):
    plain = "Representationlearningallowscomputerstounderstandtheworld. " * 4
    layout = "Representation learning allows computers to understand the world.\n" * 4
    pages, calls = extraction_choices(monkeypatch, plain, layout)
    assert pages[0].text == layout
    assert calls == [{}, {"extraction_mode": "layout", "layout_mode_strip_rotated": False}]


def test_pdf_uses_layout_for_short_low_space_cover_text(monkeypatch):
    plain = "DeepLearning\nIanGoodfellow\nYoshuaBengio\nAaronCourville"
    layout = "Deep Learning\nIan Goodfellow\nYoshua Bengio\nAaron Courville"
    pages, _ = extraction_choices(monkeypatch, plain, layout)
    assert pages[0].text == layout


@pytest.mark.parametrize("layout", [
    "Representation learning allows computers to understand the world.\n" * 3,
    "Representation learning allows computers to understand the world.\n" * 5,
    "Representation learning allows computers to understand the world?\n" * 4,
    "",
    RuntimeError("Layout failed on unusual fonts"),
])
def test_pdf_fallback_cannot_lose_duplicate_or_rewrite_original_glyphs(monkeypatch, layout):
    plain = "Representationlearningallowscomputerstounderstandtheworld. " * 4
    pages, _ = extraction_choices(monkeypatch, plain, layout)
    assert pages[0].text == plain


def test_pdf_leaves_well_spaced_pages_on_original_parser(monkeypatch):
    plain = "Representation learning allows computers to understand the world. " * 4
    pages, calls = extraction_choices(monkeypatch, plain, AssertionError("Unexpected layout"))
    assert pages[0].text == plain
    assert calls == [{}]


def test_pdf_keeps_original_when_layout_does_not_improve_spacing(monkeypatch):
    plain = "Representationlearningallowscomputerstounderstandtheworld. " * 4
    pages, _ = extraction_choices(monkeypatch, plain, plain)
    assert pages[0].text == plain


def test_pdf_normalizes_printing_ligatures_before_indexing(monkeypatch):
    pages = extracted_pages(monkeypatch, "An eﬃcient classiﬁer uses ﬂoating-point values.")
    assert pages[0].text == "An efficient classifier uses floating-point values."
    assert pages[0].page_number == 1


def test_pdf_joins_a_word_explicitly_split_by_soft_hyphen(monkeypatch):
    pages = extracted_pages(monkeypatch, "Learn a repre\u00ad\nsentation with co\u00adoperation.")
    assert pages[0].text == "Learn a representation with cooperation."


@pytest.mark.parametrize("text", [
    "𝑥² + 𝑦₁ ≤ α; ∑ᵢ pᵢ = 1",
    "well-known methods; x-y; neural-network",
    "Representationlearning has no reliable boundaries.",
    "Lossy OCR: \ufffd and (cid:127) must remain detectable.",
    "```python\nmodel.fit(x_train, y_train)\n```",
])
def test_pdf_does_not_guess_lost_words_or_rewrite_math_and_code(monkeypatch, text):
    assert extracted_pages(monkeypatch, text)[0].text == text


def test_pdf_cleanup_keeps_page_boundaries(monkeypatch):
    pages = extracted_pages(monkeypatch, "The eﬃcient model.", "A classiﬁcation task.")
    assert [(page.text, page.page_number) for page in pages] == [
        ("The efficient model.", 1), ("A classification task.", 2),
    ]


def test_literal_text_file_is_not_treated_as_pdf_ocr():
    text = "A Unicode example: ﬃ and co\u00adoperation.\n\n```xml\n<value>𝑥²</value>\n```"
    assert parse_document("unicode.md", text.encode())[0].text == text
