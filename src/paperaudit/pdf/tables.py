"""Reconstruction of tables from PDF pages.

The primary strategy is PyMuPDF's own table finder (``page.find_tables()``),
which understands both ruled tables and "text strategy" tables.  When the
finder fails (or finds nothing) a geometric fallback is used: the horizontal
rules drawn on the page are collected, clustered into row boundaries, and the
text is assigned to cells by clustering the word positions horizontally.

A table region that cannot be reconstructed is still reported, with
``parsed=False`` and the raw text of the region, so that no content of the
paper is silently dropped.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Iterable
from typing import Any

import pymupdf

from paperaudit.models import PaperTable

__all__ = [
    "NUMBER_PATTERN",
    "extract_table_numbers",
    "reconstruct_tables",
]

NUMBER_PATTERN = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
"""Matches a plain number such as ``42``, ``0.95`` or ``1e-05``."""

THOUSANDS_SEPARATOR = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
"""Matches a thousands separator inside a number."""

CAPTION_PATTERN = re.compile(r"^\s*(?:table|tab\.)\s*\d+", re.IGNORECASE)
"""Matches the beginning of a table caption such as ``Table 1``."""

RULE_TOLERANCE = 1.5
"""Maximum vertical deviation (in points) that still counts as a horizontal
rule."""

COLUMN_GAP = 8.0
"""Minimum horizontal whitespace (in points) that separates two table
columns."""


def _as_rect(values: Iterable[Any]) -> tuple[float, float, float, float]:
    """Convert an arbitrary sequence of numbers into a rectangle tuple."""
    items = [float(value) for value in values]
    padded = [*items, 0.0, 0.0, 0.0, 0.0][:4]
    return (padded[0], padded[1], padded[2], padded[3])


def _words(page: pymupdf.Page) -> list[tuple[Any, ...]]:
    """Return the words of a page as ``(x0, y0, x1, y1, text, ...)`` tuples."""
    return list(page.get_text("words"))  # type: ignore[no-untyped-call]


def _text_in_rect(words: list[tuple[Any, ...]], rect: tuple[float, float, float, float]) -> str:
    """Join the words that lie inside *rect* into a single string."""
    x0, y0, x1, y1 = rect
    selected = [
        w
        for w in words
        if (y0 - 0.5) <= ((float(w[1]) + float(w[3])) / 2.0) <= (y1 + 0.5)
        and (float(w[0]) < x1)
        and (float(w[2]) > x0)
    ]
    selected.sort(key=lambda w: (round(float(w[1]), 1), float(w[0])))
    return " ".join(str(w[4]) for w in selected).strip()


def _find_caption(page: pymupdf.Page, bbox: tuple[float, float, float, float]) -> str:
    """Find the caption of a table, i.e. the ``Table N`` line right above it."""
    tx0, ty0, tx1, _ty1 = bbox
    best = ""
    best_distance = float("inf")
    try:
        blocks = page.get_text("blocks")  # type: ignore[no-untyped-call]
    except Exception:  # pragma: no cover - defensive, PyMuPDF rarely fails here
        return ""
    for block in blocks:
        try:
            bx0, _by0, bx1, by1, text = block[0], block[1], block[2], block[3], block[4]
        except (IndexError, TypeError):  # pragma: no cover - defensive
            continue
        if not isinstance(text, str) or not CAPTION_PATTERN.match(text):
            continue
        if by1 > ty0 + 3.0:
            continue
        if bx1 < tx0 - 5.0 or bx0 > tx1 + 5.0:
            continue
        distance = ty0 - by1
        if distance < best_distance:
            best_distance = distance
            best = " ".join(text.split())
    return best


def _table_from_finder(
    page: pymupdf.Page, page_no: int, words: list[tuple[Any, ...]]
) -> list[PaperTable]:
    """Reconstruct tables with PyMuPDF's table finder."""
    tables: list[PaperTable] = []
    finder = page.find_tables()  # type: ignore[no-untyped-call]
    for found in finder:
        bbox = _as_rect(found.bbox)
        rows: list[list[str]] = []
        for row in found.rows:
            cells = getattr(row, "cells", None) or []
            row_texts: list[str] = []
            for cell in cells:
                if cell is None:
                    row_texts.append("")
                else:
                    row_texts.append(_text_in_rect(words, _as_rect(cell)))
            rows.append(row_texts)
        if not rows:
            continue
        parsed = any(any(cell.strip() for cell in row) for row in rows)
        if not parsed:
            # The region is a table but its cells could not be recovered; keep
            # the raw text so that nothing is silently dropped.
            raw = _text_in_rect(words, bbox)
            if raw:
                rows = [[raw]]
        tables.append(
            PaperTable(
                page=page_no,
                rows=rows,
                bbox=bbox,
                parsed=parsed,
                caption=_find_caption(page, bbox),
            )
        )
    return tables


def _horizontal_rules(page: pymupdf.Page) -> list[tuple[float, float, float]]:
    """Collect the horizontal rules of a page as ``(x0, x1, y)`` tuples."""
    rules: list[tuple[float, float, float]] = []
    try:
        drawings = page.get_drawings()
    except Exception:  # pragma: no cover - defensive
        return rules
    for drawing in drawings:
        items = drawing.get("items", []) if isinstance(drawing, dict) else []
        for item in items:
            if not isinstance(item, (tuple, list)) or len(item) < 3:
                continue
            kind = item[0]
            if kind == "l":
                p1, p2 = item[1], item[2]
                if abs(float(p1.y) - float(p2.y)) <= RULE_TOLERANCE:
                    x0 = min(float(p1.x), float(p2.x))
                    x1 = max(float(p1.x), float(p2.x))
                    if x1 - x0 >= 5.0:
                        rules.append((x0, x1, (float(p1.y) + float(p2.y)) / 2.0))
            elif kind == "re":
                rect = item[1]
                rules.append((float(rect.x0), float(rect.x1), float(rect.y0)))
                rules.append((float(rect.x0), float(rect.x1), float(rect.y1)))
    return rules


def _group_rules(
    rules: list[tuple[float, float, float]],
) -> list[list[tuple[float, float, float]]]:
    """Group horizontal rules that belong to the same table."""
    groups: list[list[tuple[float, float, float]]] = []
    for rule in sorted(rules, key=lambda r: (r[2], r[0])):
        placed = False
        for group in groups:
            group_x0 = min(r[0] for r in group)
            group_x1 = max(r[1] for r in group)
            group_y1 = max(r[2] for r in group)
            overlap = min(group_x1, rule[1]) - max(group_x0, rule[0])
            width = max(min(group_x1 - group_x0, rule[1] - rule[0]), 1.0)
            if overlap / width >= 0.5 and rule[2] - group_y1 < 400.0:
                group.append(rule)
                placed = True
                break
        if not placed:
            groups.append([rule])
    return groups


def _column_groups(
    words: list[tuple[Any, ...]], rect: tuple[float, float, float, float]
) -> list[tuple[float, float]]:
    """Group the words inside *rect* into columns using horizontal whitespace."""
    x0, y0, x1, y1 = rect
    inside = [
        w
        for w in words
        if (y0 - 1.0) <= ((float(w[1]) + float(w[3])) / 2.0) <= (y1 + 1.0)
        and float(w[2]) > x0
        and float(w[0]) < x1
    ]
    inside.sort(key=lambda w: (float(w[0]), float(w[1])))
    groups: list[tuple[float, float]] = []
    current: tuple[float, float] | None = None
    for word in inside:
        wx0, wx1 = float(word[0]), float(word[2])
        if current is None:
            current = (wx0, wx1)
            continue
        if wx0 - current[1] > COLUMN_GAP:
            groups.append(current)
            current = (wx0, wx1)
        else:
            current = (min(current[0], wx0), max(current[1], wx1))
    if current is not None:
        groups.append(current)
    return groups


def _tables_from_rules(
    page: pymupdf.Page, page_no: int, words: list[tuple[Any, ...]]
) -> list[PaperTable]:
    """Reconstruct tables from the horizontal rules drawn on the page."""
    tables: list[PaperTable] = []
    for group in _group_rules(_horizontal_rules(page)):
        if len(group) < 2:
            continue
        boundaries = sorted({round(r[2], 1) for r in group})
        if len(boundaries) < 2:
            continue
        x0 = min(r[0] for r in group)
        x1 = max(r[1] for r in group)
        region = (x0, boundaries[0], x1, boundaries[-1])

        columns = _column_groups(words, region)
        rows: list[list[str]] = []
        for top, bottom in itertools.pairwise(boundaries):
            row: list[str] = []
            for cx0, cx1 in columns:
                row.append(_text_in_rect(words, (cx0, top, cx1, bottom)))
            rows.append(row)
        # The raw text of the region is kept so that a table that cannot be
        # reconstructed is still reported instead of being dropped.
        raw = _text_in_rect(words, region)
        parsed = bool(columns) and any(any(cell.strip() for cell in row) for row in rows)
        tables.append(
            PaperTable(
                page=page_no,
                rows=rows if parsed else [[raw]],
                bbox=region,
                parsed=parsed,
                caption=_find_caption(page, region),
            )
        )
    return tables


def reconstruct_tables(page: pymupdf.Page, page_no: int) -> list[PaperTable]:
    """Reconstruct every table that can be found on a page.

    The primary strategy is PyMuPDF's table finder.  If it raises or finds
    nothing, the geometric fallback (horizontal rules) is used.  A region that
    is known to be a table but cannot be reconstructed is still returned with
    ``parsed=False`` and its raw text.

    Args:
        page: the PyMuPDF page to analyse.
        page_no: the 1-based page number of *page*.

    Returns:
        The tables found on the page, in reading order.
    """
    words = _words(page)
    tables: list[PaperTable] = []
    try:
        tables = _table_from_finder(page, page_no, words)
    except Exception:
        tables = []
    if tables:
        return tables
    try:
        return _tables_from_rules(page, page_no, words)
    except Exception:
        return []


def extract_table_numbers(table: PaperTable) -> list[float]:
    """Extract every number that appears in the cells of a table.

    Args:
        table: the table to inspect.

    Returns:
        The numeric values of all cells, in the order in which they appear.
        Cells without a number contribute nothing.
    """
    numbers: list[float] = []
    for row in table.rows:
        for cell in row:
            cleaned = THOUSANDS_SEPARATOR.sub("", cell)
            for match in NUMBER_PATTERN.findall(cleaned):
                try:
                    numbers.append(float(match))
                except ValueError:  # pragma: no cover - the regex cannot produce this
                    continue
    return numbers
