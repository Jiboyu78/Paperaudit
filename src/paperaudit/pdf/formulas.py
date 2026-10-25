"""Detection of formula blocks and extraction of the symbols they introduce.

Two independent signals are used to decide whether a block of text is a
formula:

* *math fonts* — papers produced by LaTeX use the Computer Modern math fonts
  (``CMMI``, ``CMSY``, ``CMEX``) or the AMS fonts (``MSAM``, ``MSBM``) for
  the mathematical parts of an equation; MathJax-based pipelines embed a
  ``MathJax`` font.
* *symbol density* — a formula is short and made of symbols rather than
  words.  The density of non-alphanumeric characters is a cheap and very
  reliable indicator.

The symbols a formula introduces are extracted with :data:`SYMBOL_PATTERN`,
which matches single latin letters that are not part of a word plus greek
letters.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping

from paperaudit.models import FormulaBlock, TextBlock

__all__ = [
    "MATH_FONT_PATTERN",
    "SYMBOL_PATTERN",
    "detect_formulas",
    "extract_symbols",
]

MATH_FONT_PATTERN = re.compile(r"(CMMI|CMSY|CMEX|MSAM|MSBM|MathJax)", re.IGNORECASE)
"""Matches the names of the fonts LaTeX/MathJax use for mathematical output."""

SYMBOL_PATTERN = re.compile(r"(?<![A-Za-z])[A-Za-z](?![A-Za-z])|[\u0370-\u03ff\u1f00-\u1fff]")
"""Matches a single latin letter that does not belong to a word, or a greek
letter."""

GREEK_PATTERN = re.compile(r"[\u0370-\u03ff\u1f00-\u1fff]")
"""Matches greek letters."""

OPERATOR_PATTERN = re.compile(
    r"[=+\u2212\-\u00d7\u00f7/<>\u2264\u2265\u2248\u2260"
    r"\u2211\u220f\u222b\u221a\u2202\u2207\u2208\u2282\u2286"
    r"\u222a\u2229\u2192\u21d2\u27e8\u27e9\u00b1\u00b7\u2217\u2297]"
)
"""Matches the mathematical operators that mark a block of text as a formula."""

MAX_FORMULA_LENGTH = 240
"""Formulas longer than this are treated as prose, not as equations."""

DENSITY_WITH_MATH_FONT = 0.15
"""Symbol-density threshold used when the document embeds math fonts."""

DENSITY_WITHOUT_MATH_FONT = 0.25
"""Symbol-density threshold used when no math font was seen."""


def extract_symbols(text: str) -> list[str]:
    """Extract the mathematical symbols introduced by a piece of text.

    A symbol is a single latin letter that does not form part of a longer
    word (``x`` in ``x = 1`` but not the letters of ``model``) or a greek
    letter (``alpha``, ``beta``, ...).

    Args:
        text: the text to scan.

    Returns:
        The symbols in order of first appearance, without duplicates.
    """
    seen: dict[str, None] = {}
    for match in SYMBOL_PATTERN.finditer(text):
        seen.setdefault(match.group(0), None)
    return list(seen)


def _is_symbol_char(char: str) -> bool:
    """Return ``True`` when *char* counts as a mathematical symbol."""
    if char.isspace():
        return False
    if GREEK_PATTERN.match(char):
        return True
    return not char.isalnum()


def symbol_density(text: str) -> float:
    """Return the fraction of non-space characters of *text* that are symbols."""
    stripped = "".join(text.split())
    if not stripped:
        return 0.0
    symbols = sum(1 for char in stripped if _is_symbol_char(char))
    return symbols / len(stripped)


def detect_formulas(
    blocks: list[TextBlock],
    fonts: Mapping[int, Iterable[str]] | Iterable[str] = (),
) -> list[FormulaBlock]:
    """Detect the formula blocks of a page.

    Args:
        blocks: the text blocks of the page in reading order.
        fonts: either a mapping from the index of a block (in *blocks*) to the
            font names used by that block, or a flat iterable with all font
            names used in the document.  When a math font is present the
            symbol-density threshold is relaxed, because LaTeX sets ordinary
            prose in the text font and only the equation in math fonts.

    Returns:
        One :class:`~paperaudit.models.FormulaBlock` per detected formula, in
        the order of the input blocks.
    """
    per_block: dict[int, set[str]] = {}
    document_fonts: set[str] = set()
    if isinstance(fonts, Mapping):
        for key, names in fonts.items():
            per_block[int(key)] = {str(name) for name in names}
            document_fonts |= per_block[int(key)]
    else:
        document_fonts = {str(name) for name in fonts}

    has_math_font = any(MATH_FONT_PATTERN.search(name) for name in document_fonts)
    threshold = DENSITY_WITH_MATH_FONT if has_math_font else DENSITY_WITHOUT_MATH_FONT

    formulas: list[FormulaBlock] = []
    for index, block in enumerate(blocks):
        text = block.text.strip()
        if not text or len(text) > MAX_FORMULA_LENGTH:
            continue
        block_fonts = per_block.get(index, set())
        if any(MATH_FONT_PATTERN.search(name) for name in block_fonts):
            formulas.append(
                FormulaBlock(
                    text=" ".join(text.split()),
                    page=block.page,
                    bbox=block.bbox,
                    symbols=extract_symbols(text),
                )
            )
            continue
        if symbol_density(text) < threshold:
            continue
        if not OPERATOR_PATTERN.search(text) and not GREEK_PATTERN.search(text):
            continue
        formulas.append(
            FormulaBlock(
                text=" ".join(text.split()),
                page=block.page,
                bbox=block.bbox,
                symbols=extract_symbols(text),
            )
        )
    return formulas
