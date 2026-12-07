"""Conservative PDF text recovery using character positions, never word guesses."""

from __future__ import annotations

import re
from collections import Counter

_LATIN_LETTERS = re.compile(r"[A-Za-z]")
_LATIN_WORDS = re.compile(r"[A-Za-z]+")
_LONG_LATIN_WORDS = re.compile(r"[A-Za-z]{24,}")
_LIGATURES = str.maketrans({
    "\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi",
    "\ufb04": "ffl", "\ufb05": "st", "\ufb06": "st",
})
_SOFT_LINE_BREAK = re.compile(
    r"(?<=[A-Za-z])\u00ad[ \t]*(?:\r\n|\r|\n)[ \t]*(?=[A-Za-z])",
)


def normalize_pdf_text(text: str) -> str:
    """Expand printing ligatures and explicit discretionary word breaks only."""
    # NFKC would also rewrite mathematical letters, powers and subscripts.
    # Real hyphens and unknown/broken glyphs remain visible in source excerpts.
    text = text.translate(_LIGATURES)
    return _SOFT_LINE_BREAK.sub("", text).replace("\u00ad", "")


def _long_word_characters(text: str) -> int:
    return sum(len(word) for word in _LONG_LATIN_WORDS.findall(text))


def _suspect_missing_spaces(text: str) -> bool:
    letters = len(_LATIN_LETTERS.findall(text))
    return (
        letters >= 80 and _long_word_characters(text) >= max(48, letters / 10)
    ) or (
        letters >= 40 and text.count(" ") < letters / 80
    )


def _same_glyphs(original: str, candidate: str) -> bool:
    # Layout mode can otherwise silently omit rotated labels or duplicate text.
    # Require every non-whitespace glyph and its multiplicity to survive.
    return Counter(char for char in original if not char.isspace()) == Counter(
        char for char in candidate if not char.isspace()
    )


def _better_spacing(original: str, candidate: str) -> bool:
    original_long = _long_word_characters(original)
    candidate_long = _long_word_characters(candidate)
    if candidate_long != original_long:
        return candidate_long < original_long
    # Short titles/author names can lose spaces without producing 24-letter runs.
    return len(_LATIN_WORDS.findall(candidate)) > len(_LATIN_WORDS.findall(original))


def extract_pdf_text(page) -> str:
    """Fall back to positioned extraction when the default joins English words."""
    original = page.extract_text() or ""
    if _suspect_missing_spaces(original):
        try:
            candidate = page.extract_text(
                extraction_mode="layout", layout_mode_strip_rotated=False,
            ) or ""
        except Exception:
            # Some valid PDFs have fonts/layouts unsupported by this optional path.
            candidate = ""
        if candidate and _same_glyphs(original, candidate) and _better_spacing(original, candidate):
            original = candidate
    return normalize_pdf_text(original)
