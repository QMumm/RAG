"""Paragraph-aware chunking with a simple, visible overlap strategy."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Literal

from .models import TextPage


def _split_long_paragraph(text: str, max_chars: int) -> list[str]:
    pieces: list[str] = []
    text = text.strip()
    start, end = 0, len(text)
    while end - start > max_chars:
        # Keep delimiters inside the emitted window and search the original
        # string instead of copying the entire remaining paragraph each time.
        minimum_cut = start + max_chars // 2
        cut = text.rfind("。", start, start + max_chars)
        if cut < minimum_cut:
            cut = text.rfind(" ", start, start + max_chars)
        if cut < minimum_cut:
            cut = start + max_chars
        else:
            cut += 1
        pieces.append(text[start:cut].strip())
        start = cut
        while start < end and text[start].isspace():
            start += 1
    if start < end:
        pieces.append(text[start:])
    return pieces


def chunk_pages(
    pages: Iterable[TextPage], *, max_chars: int = 800, overlap: int = 120,
    strategy: Literal["paragraph", "fixed", "markdown_heading"] = "paragraph",
) -> list[tuple[str, int | None]]:
    """Return chunks with source pages using a visible, comparable chunking strategy."""
    if max_chars < 1 or not 0 <= overlap < max_chars:
        raise ValueError("max_chars must be positive and overlap must be smaller than max_chars")
    if strategy not in {"paragraph", "fixed", "markdown_heading"}:
        raise ValueError("strategy must be paragraph, fixed, or markdown_heading")

    result: list[tuple[str, int | None]] = []
    for page in pages:
        if strategy == "fixed":
            normalized = re.sub(r"\s+", " ", page.text).strip()
            start = 0
            while start < len(normalized):
                end = min(start + max_chars, len(normalized))
                result.append((normalized[start:end], page.page_number))
                if end == len(normalized):
                    break
                start = end - overlap
            continue

        if strategy == "markdown_heading":
            sections = re.split(r"(?=^\s{0,3}#{1,6}\s+.+$)", page.text, flags=re.MULTILINE)
            for section in sections:
                if section.strip():
                    result.extend(
                        chunk_pages(
                            [TextPage(section, page.page_number)],
                            max_chars=max_chars,
                            overlap=overlap,
                            strategy="paragraph",
                        )
                    )
            continue
        else:
            raw_paragraphs = re.split(r"\n\s*\n", page.text)
        paragraphs = [re.sub(r"\s+", " ", p).strip() for p in raw_paragraphs]
        paragraphs = [p for p in paragraphs if p]
        expanded = [
            part
            for paragraph in paragraphs
            for part in _split_long_paragraph(paragraph, max_chars)
        ]
        current = ""
        for paragraph in expanded:
            candidate = f"{current}\n\n{paragraph}" if current else paragraph
            if len(candidate) <= max_chars:
                current = candidate
                continue
            if current:
                result.append((current, page.page_number))
            prefix = current[-overlap:] if overlap and current else ""
            current = f"{prefix}\n\n{paragraph}".strip() if prefix else paragraph
            while len(current) > max_chars:
                result.append((current[:max_chars], page.page_number))
                current = current[max_chars - overlap :] if overlap else current[max_chars:]
        if current:
            result.append((current, page.page_number))
    return result
