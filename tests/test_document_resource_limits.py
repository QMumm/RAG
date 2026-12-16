"""Compressed documents and retained uploads must respect parsing boundaries."""

import io
import zipfile
import zlib
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import pytest
from docx import Document as DocxDocument
from fastapi.testclient import TestClient
from test_service import make_service

from rag_learning import ingestion
from rag_learning.api import create_app
from rag_learning.ingestion import DocumentParseError, parse_document


@pytest.fixture
def compressed_document():
    document = DocxDocument()
    document.add_paragraph("Searchable retrieval evidence. " * 200)
    output = io.BytesIO()
    document.save(output)
    return output.getvalue()


def restrict_archive(monkeypatch, content, boundary):
    with ZipFile(io.BytesIO(content)) as archive:
        entries = archive.infolist()
    if boundary == "size":
        # Every individual member fits; their aggregate expansion exceeds the budget.
        limit = max(entry.file_size for entry in entries) + 1
        assert len(content) < limit < sum(entry.file_size for entry in entries)
        monkeypatch.setattr(ingestion, "MAX_DOCX_UNCOMPRESSED_BYTES", limit)
        return "uncompressed"
    monkeypatch.setattr(ingestion, "MAX_DOCX_MEMBERS", len(entries) - 1)
    return "entries"


@pytest.mark.parametrize("boundary", ["size", "members"])
def test_docx_rejects_expansion_before_loading_parts(
    compressed_document, monkeypatch, boundary,
):
    expected = restrict_archive(monkeypatch, compressed_document, boundary)
    loader = Mock(wraps=DocxDocument)
    monkeypatch.setattr("docx.Document", loader)
    with pytest.raises(DocumentParseError, match=expected):
        parse_document("lesson.docx", compressed_document)
    loader.assert_not_called()


def test_docx_accepts_exact_archive_boundaries(compressed_document, monkeypatch):
    with ZipFile(io.BytesIO(compressed_document)) as archive:
        entries = archive.infolist()
    monkeypatch.setattr(
        ingestion, "MAX_DOCX_UNCOMPRESSED_BYTES",
        sum(entry.file_size for entry in entries),
    )
    monkeypatch.setattr(ingestion, "MAX_DOCX_MEMBERS", len(entries))
    assert "retrieval evidence" in parse_document("lesson.docx", compressed_document)[0].text


def test_forged_zip_size_cannot_force_unbounded_decompression(compressed_document, monkeypatch):
    with ZipFile(io.BytesIO(compressed_document)) as archive:
        members = [(entry.filename, archive.read(entry)) for entry in archive.infolist()]
    budget = sum(len(content) for _, content in members)
    monkeypatch.setattr(ingestion, "MAX_DOCX_UNCOMPRESSED_BYTES", budget)
    output = io.BytesIO()
    with ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in members:
            suffix = b" " * (budget * 2) if name == "word/document.xml" else b""
            archive.writestr(name, content + suffix)
            if suffix:
                # zipfile trusts the central directory, truncates the expanded result
                # to this size, and verifies only the truncated bytes' CRC.
                entry = archive.getinfo(name)
                entry.file_size = len(content)
                entry.CRC = zlib.crc32(content)
    assert len(output.getvalue()) < budget
    allocations = []
    original_decompressor = zipfile._get_decompressor

    class ObservedDecompressor:
        def __init__(self, inner):
            self.inner = inner

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def decompress(self, data, *args):
            expanded = self.inner.decompress(data, *args)
            allocations.append(len(expanded))
            return expanded

    def observe(compression):
        inner = original_decompressor(compression)
        return ObservedDecompressor(inner) if inner is not None else None

    monkeypatch.setattr(zipfile, "_get_decompressor", observe)
    assert "retrieval evidence" in parse_document("lesson.docx", output.getvalue())[0].text
    assert allocations and max(allocations) <= budget


@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_docx_accepts_standard_compression(compressed_document, compression):
    output = io.BytesIO()
    with ZipFile(io.BytesIO(compressed_document)) as source, ZipFile(
        output, "w", compression=compression,
    ) as target:
        for entry in source.infolist():
            target.writestr(entry.filename, source.read(entry))
    assert "retrieval evidence" in parse_document("lesson.docx", output.getvalue())[0].text


@pytest.mark.parametrize("compression", [zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA])
def test_docx_rejects_nonstandard_compression(compression):
    output = io.BytesIO()
    with ZipFile(output, "w", compression=compression) as archive:
        archive.writestr("word/document.xml", b"private document text")
    with pytest.raises(DocumentParseError, match="unsupported ZIP compression"):
        parse_document("lesson.docx", output.getvalue())


@pytest.mark.parametrize("route", ["/api/v1/documents", "/api/v1/chunk-preview"])
@pytest.mark.parametrize("boundary", ["size", "members"])
def test_upload_and_preview_reject_docx_expansion_without_mutation(
    tmp_path, compressed_document, monkeypatch, route, boundary,
):
    service, repository, vectors = make_service(tmp_path)
    expected = restrict_archive(monkeypatch, compressed_document, boundary)
    with TestClient(create_app(service)) as client:
        response = client.post(route, files={"file": ("lesson.docx", compressed_document)})
    assert response.status_code == 400
    assert response.json()["code"] == "INVALID_DOCUMENT"
    assert expected in response.json()["detail"]
    assert response.json()["request_id"] == response.headers["X-Request-ID"]
    assert repository.list_documents() == []
    assert not repository.is_index_dirty()
    assert vectors.count() == 0
    assert not list(service.settings.upload_dir.glob("*"))


def test_reparse_rejects_oversized_original_before_embedding(tmp_path, monkeypatch):
    service, repository, vectors = make_service(tmp_path)
    document = service.ingest("lesson.txt", b"old evidence")
    before = repository.all_chunks()
    service.settings = replace(service.settings, max_upload_bytes=32)
    Path(document.stored_path).write_bytes(b"new evidence " * 10)
    monkeypatch.setattr(
        service.embedder, "embed", lambda _: pytest.fail("Embedded an oversized original"),
    )
    with pytest.raises(DocumentParseError, match="size limit"):
        service.rebuild_index(reparse_documents=True)
    assert repository.all_chunks() == before
    assert vectors.count() == len(before)
    assert service.health()["status"] == "ok"


def test_reparse_accepts_original_at_upload_limit(tmp_path):
    service, repository, _ = make_service(tmp_path)
    document = service.ingest("lesson.txt", b"old evidence")
    content = b"new evidence"
    service.settings = replace(service.settings, max_upload_bytes=len(content))
    Path(document.stored_path).write_bytes(content)
    assert service.rebuild_index(reparse_documents=True) == 1
    assert repository.all_chunks()[0].text == content.decode()


def test_docx_reparse_obeys_the_same_expansion_limit(
    tmp_path, compressed_document, monkeypatch,
):
    service, repository, vectors = make_service(tmp_path)
    service.ingest("lesson.docx", compressed_document)
    before = repository.all_chunks()
    restrict_archive(monkeypatch, compressed_document, "size")
    monkeypatch.setattr(
        service.embedder, "embed", lambda _: pytest.fail("Embedded an expanded original"),
    )
    with pytest.raises(DocumentParseError, match="uncompressed"):
        service.rebuild_index(reparse_documents=True)
    assert repository.all_chunks() == before
    assert vectors.count() == len(before)
    assert service.health()["status"] == "ok"
