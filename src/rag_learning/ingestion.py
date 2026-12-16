"""Safe parsing for a deliberately small set of common learning-document formats."""

from __future__ import annotations

import io
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import SpooledTemporaryFile
from typing import BinaryIO
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from .models import TextPage
from .text_quality import extract_pdf_text

SUPPORTED_SUFFIXES = {".txt", ".md", ".pdf", ".docx"}
# The upload budget applies to compressed bytes. Check the package directory
# before python-docx loads its parts into memory as uncompressed XML and media.
MAX_DOCX_UNCOMPRESSED_BYTES = 100 * 1024 * 1024
MAX_DOCX_MEMBERS = 10_000


class DocumentParseError(ValueError):
    pass


@contextmanager
def _docx_package(content: bytes) -> Iterator[BinaryIO]:
    with (
        ZipFile(io.BytesIO(content)) as archive,
        SpooledTemporaryFile(max_size=8 * 1024 * 1024) as package,
    ):
        entries = archive.infolist()
        if len(entries) > MAX_DOCX_MEMBERS:
            raise DocumentParseError("DOCX contains too many archive entries. Split the document.")
        if sum(entry.file_size for entry in entries) > MAX_DOCX_UNCOMPRESSED_BYTES:
            raise DocumentParseError(
                "DOCX exceeds the uncompressed size limit. "
                "Remove large embedded files or split the document."
            )
        # ZipFile.read() decompresses before truncating to the declared file_size.
        # A forged size/CRC can therefore hide a much larger expansion. Bound each
        # read and hand python-docx a stored package, never the original stream.
        expanded_bytes = 0
        with ZipFile(package, "w", compression=ZIP_STORED) as normalized:
            for entry in entries:
                if entry.compress_type not in {ZIP_STORED, ZIP_DEFLATED}:
                    raise DocumentParseError("DOCX uses an unsupported ZIP compression method.")
                if entry.is_dir():
                    continue
                with (
                    archive.open(entry) as source,
                    normalized.open(entry.filename, "w", force_zip64=True) as target,
                ):
                    while block := source.read(64 * 1024):
                        expanded_bytes += len(block)
                        if expanded_bytes > MAX_DOCX_UNCOMPRESSED_BYTES:
                            raise DocumentParseError("DOCX exceeds the uncompressed size limit.")
                        target.write(block)
        package.seek(0)
        yield package


def _docx_text_blocks(element, parent) -> list[str]:
    """Read body/cell blocks in order, visiting each merged table cell once."""
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    blocks: list[str] = []
    for child in element.iterchildren():
        if isinstance(child, CT_P):
            text = Paragraph(child, parent).text
            if text.strip():
                blocks.append(text)
        elif isinstance(child, CT_Tbl):
            table = Table(child, parent)
            seen_cells = set()
            for row in table.rows:
                cells: list[str] = []
                for cell in row.cells:
                    if cell._tc in seen_cells:
                        continue
                    seen_cells.add(cell._tc)
                    text = "\n\n".join(_docx_text_blocks(cell._tc, cell))
                    if text.strip():
                        cells.append(text)
                if cells:
                    blocks.append("\t".join(cells))
    return blocks


def parse_document(filename: str, content: bytes) -> list[TextPage]:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        allowed = ", ".join(sorted(SUPPORTED_SUFFIXES))
        raise DocumentParseError(f"Unsupported file type. Allowed extensions: {allowed}")
    if not content:
        raise DocumentParseError("The uploaded file is empty")

    if suffix in {".txt", ".md"}:
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise DocumentParseError("Text files must be encoded as UTF-8") from exc
        pages = [TextPage(text=text)]
    elif suffix == ".pdf":
        try:
            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(content))
            pages = [
                TextPage(text=extract_pdf_text(page), page_number=index + 1)
                for index, page in enumerate(reader.pages)
            ]
        except Exception as exc:
            raise DocumentParseError("Could not read PDF. Check that the file is valid.") from exc
    else:
        try:
            from docx import Document as DocxDocument

            with _docx_package(content) as package:
                document = DocxDocument(package)
                blocks = _docx_text_blocks(document.element.body, document)
                pages = [TextPage(text="\n\n".join(blocks))]
        except DocumentParseError:
            raise
        except Exception as exc:
            raise DocumentParseError("Could not read DOCX. Check that the file is valid.") from exc

    if not any(page.text.strip() for page in pages):
        raise DocumentParseError("No searchable text was found in the uploaded file")
    return pages
