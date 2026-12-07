import io

import pytest
from docx import Document as DocxDocument
from pypdf import PdfWriter

from rag_learning.ingestion import DocumentParseError, parse_document


def test_parse_utf8_text_and_markdown():
    for filename in ("notes.txt", "notes.md"):
        assert parse_document(filename, "学习 RAG".encode())[0].text == "学习 RAG"


def test_rejects_unsupported_and_empty_files():
    with pytest.raises(DocumentParseError, match="Unsupported"):
        parse_document("notes.csv", b"a,b")
    with pytest.raises(DocumentParseError, match="empty"):
        parse_document("notes.txt", b"")


def test_parse_docx():
    document = DocxDocument()
    document.add_paragraph("DOCX 教学内容")
    buffer = io.BytesIO()
    document.save(buffer)

    assert "DOCX 教学内容" in parse_document("lesson.docx", buffer.getvalue())[0].text


def test_parse_docx_table_only_document():
    document = DocxDocument()
    document.add_table(rows=1, cols=1).cell(0, 0).text = "Table evidence"
    buffer = io.BytesIO()
    document.save(buffer)

    assert parse_document("table.docx", buffer.getvalue())[0].text == "Table evidence"


def test_parse_docx_keeps_paragraph_and_table_order():
    document = DocxDocument()
    document.add_paragraph("Before table")
    table = document.add_table(rows=2, cols=2)
    for row, values in zip(table.rows, (("Topic", "Evidence"), ("RAG", "Facts")), strict=True):
        for cell, value in zip(row.cells, values, strict=True):
            cell.text = value
    document.add_paragraph("After table")
    buffer = io.BytesIO()
    document.save(buffer)

    assert parse_document("mixed.docx", buffer.getvalue())[0].text == (
        "Before table\n\nTopic\tEvidence\n\nRAG\tFacts\n\nAfter table"
    )


def test_parse_docx_keeps_nested_table_order():
    document = DocxDocument()
    cell = document.add_table(rows=1, cols=1).cell(0, 0)
    cell.text = "Before nested table"
    cell.add_table(rows=1, cols=1).cell(0, 0).text = "Nested evidence"
    cell.add_paragraph("After nested table")
    buffer = io.BytesIO()
    document.save(buffer)

    assert parse_document("nested.docx", buffer.getvalue())[0].text == (
        "Before nested table\n\nNested evidence\n\nAfter nested table"
    )


@pytest.mark.parametrize("direction", ["horizontal", "vertical"])
def test_parse_docx_does_not_repeat_merged_cell_text(direction):
    document = DocxDocument()
    table = document.add_table(rows=2, cols=2)
    target = table.cell(0, 1) if direction == "horizontal" else table.cell(1, 0)
    table.cell(0, 0).merge(target).text = "Merged cell evidence"
    buffer = io.BytesIO()
    document.save(buffer)

    text = parse_document("merged.docx", buffer.getvalue())[0].text

    assert text.count("Merged cell evidence") == 1


def test_parse_pdf_retains_page_number():
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    buffer = io.BytesIO()
    writer.write(buffer)

    with pytest.raises(DocumentParseError, match="No searchable text"):
        parse_document("scan.pdf", buffer.getvalue())
