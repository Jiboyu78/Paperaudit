"""Deterministic parsing of a research paper PDF.

This module implements Stage 1 of PaperAudit: the paper is turned into a
structured :class:`~paperaudit.models.ParsedPaper` **without any language
model**.  Everything is derived from the geometry and the text of the PDF, so
the result is reproducible and auditable.

The pipeline of :func:`parse_pdf` is:

#. read the file and compute its SHA-256 digest;
#. extract the positioned text blocks of every page;
#. detect the column layout of the page and reorder the blocks into reading
   order;
#. detect the section headings, split the blocks into paragraphs and assign
   every paragraph to its section;
#. reconstruct the tables and detect the formula blocks;
#. extract the title of the paper.

A page that cannot be processed does not abort the run: the problem is
recorded in :attr:`~paperaudit.models.ParsedPaper.warnings` and the remaining
pages are still parsed.
"""

from __future__ import annotations

import hashlib
import re
import statistics
from pathlib import Path
from typing import TYPE_CHECKING, Any

from paperaudit.models import (
    FormulaBlock,
    PaperTable,
    Paragraph,
    ParsedPaper,
    Section,
    TextBlock,
)
from paperaudit.pdf.formulas import detect_formulas
from paperaudit.pdf.layout import detect_columns, order_blocks
from paperaudit.pdf.tables import _as_rect, reconstruct_tables

if TYPE_CHECKING:  # pragma: no cover - typing only
    import pymupdf
else:  # pragma: no cover - runtime import
    try:
        import pymupdf
    except ImportError:  # PyMuPDF < 1.24.3 only ships the ``fitz`` name.
        import fitz as pymupdf

__all__ = [
    "detect_sections",
    "extract_title",
    "group_into_sections",
    "parse_pdf",
    "split_paragraphs",
]

NUMBERED_HEADING_RE = re.compile(r"^(?P<number>\d+(?:\.\d+)*)\.?\s+(?P<title>\S.*)$")
"""Matches a numbered heading such as ``3.2 Method`` or ``4 Experiments``."""

ROMAN_HEADING_RE = re.compile(r"^(?P<number>[IVXLCDM]{1,7})\.\s+(?P<title>\S.*)$")
"""Matches a roman-numeral heading such as ``IV. Experiments``."""

NAMED_HEADINGS = frozenset(
    {
        "abstract",
        "introduction",
        "background",
        "related work",
        "related works",
        "preliminaries",
        "method",
        "methods",
        "methodology",
        "our method",
        "proposed method",
        "approach",
        "materials and methods",
        "experimental setup",
        "experiments",
        "experiment",
        "experimental results",
        "evaluation",
        "results",
        "ablation study",
        "discussion",
        "conclusion",
        "conclusions",
        "future work",
        "limitations",
        "acknowledgments",
        "acknowledgements",
        "references",
        "bibliography",
        "appendix",
    }
)
"""Headings that are usually not numbered but are unambiguous nonetheless."""

MAX_HEADING_LENGTH = 120
"""A heading longer than this is treated as prose."""

PARAGRAPH_GAP_RATIO = 0.45
"""A vertical gap larger than this multiple of the font size starts a new
paragraph."""

HEADING_SIZE_MARGIN = 0.5
"""How much larger (in points) a heading must be to be recognised without
being bold."""

TERMINAL_PUNCTUATION = (".", "!", "?", ":", ";", "…")
"""Characters that end a paragraph."""

TITLE_TOP_RATIO = 0.45
"""The title is looked for in the upper part of the first page."""


# --------------------------------------------------------------------------------------
# Low level helpers
# --------------------------------------------------------------------------------------


def _line_text(line: dict[str, Any]) -> str:
    """Concatenate the spans of a text line."""
    return "".join(str(span.get("text", "")) for span in line.get("spans", []))


def _line_size(line: dict[str, Any]) -> float:
    """Return the largest font size used in a text line."""
    sizes = [float(span.get("size", 0.0)) for span in line.get("spans", [])]
    return max(sizes) if sizes else 0.0


def _span_is_bold(span: dict[str, Any]) -> bool:
    """Return ``True`` when a span is rendered in a bold font."""
    flags = int(span.get("flags", 0))
    if flags & 16:
        return True
    return "bold" in str(span.get("font", "")).lower()


def _union_bbox(
    rects: list[tuple[float, float, float, float]],
) -> tuple[float, float, float, float]:
    """Return the smallest rectangle that contains all of *rects*."""
    x0 = min(r[0] for r in rects)
    y0 = min(r[1] for r in rects)
    x1 = max(r[2] for r in rects)
    y1 = max(r[3] for r in rects)
    return (x0, y0, x1, y1)


def _group_lines(lines: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Split the lines of a raw PDF block at large vertical gaps.

    PyMuPDF happily merges a heading and the paragraph below it into a single
    block.  Splitting on the vertical gap keeps the geometry of every piece
    available, which the paragraph splitter relies on.
    """
    if not lines:
        return []
    groups: list[list[dict[str, Any]]] = [[lines[0]]]
    for line in lines[1:]:
        previous = groups[-1][-1]
        gap = float(line["bbox"][1]) - float(previous["bbox"][3])
        size = max(_line_size(previous), _line_size(line), 1.0)
        if gap > PARAGRAPH_GAP_RATIO * size:
            groups.append([line])
        else:
            groups[-1].append(line)
    return groups


def _extract_page_blocks(
    page: pymupdf.Page, page_no: int
) -> tuple[list[TextBlock], dict[int, list[str]]]:
    """Extract the positioned text blocks of a page.

    Args:
        page: the PyMuPDF page.
        page_no: the 1-based page number.

    Returns:
        The text blocks of the page and a mapping from the block number to the
        font names used inside that block.
    """
    raw = page.get_text("dict")  # type: ignore[no-untyped-call]
    blocks: list[TextBlock] = []
    fonts: dict[int, list[str]] = {}
    for raw_block in raw.get("blocks", []) or []:
        if not isinstance(raw_block, dict):
            continue
        if int(raw_block.get("type", 0)) != 0:
            continue
        lines = [
            line
            for line in raw_block.get("lines", []) or []
            if isinstance(line, dict) and _line_text(line).strip()
        ]
        for group in _group_lines(lines):
            text = "\n".join(_line_text(line).strip() for line in group).strip()
            if not text:
                continue
            rects = [_as_rect(line["bbox"]) for line in group]
            sizes = sorted({round(_line_size(line), 2) for line in group if _line_size(line) > 0.0})
            bold = any(
                _span_is_bold(span) for line in group for span in line.get("spans", []) or []
            )
            block = TextBlock(
                text=text,
                bbox=_union_bbox(rects),
                page=page_no,
                block_no=len(blocks),
                font_sizes=sizes,
                is_bold=bold,
            )
            names = sorted(
                {
                    str(span.get("font", ""))
                    for line in group
                    for span in line.get("spans", []) or []
                    if str(span.get("font", ""))
                }
            )
            blocks.append(block)
            fonts[block.block_no] = names
    return blocks, fonts


def _block_size(block: TextBlock) -> float:
    """Return the largest font size used inside a block."""
    return max(block.font_sizes) if block.font_sizes else 0.0


def _starts_uppercase(text: str) -> bool:
    """Return ``True`` when *text* starts with an upper case letter."""
    return bool(text) and text[0].isupper()


# --------------------------------------------------------------------------------------
# Headings and sections
# --------------------------------------------------------------------------------------


def _looks_like_heading(text: str) -> bool:
    """Return ``True`` when *text* has the shape of a heading.

    The check is purely lexical — it is used to keep headings out of the
    paragraph flow.
    """
    if "\n" in text:
        return False
    stripped = " ".join(text.split())
    if not stripped or len(stripped) > MAX_HEADING_LENGTH:
        return False
    if stripped.rstrip(". ").lower() in NAMED_HEADINGS:
        return True
    match = NUMBERED_HEADING_RE.match(stripped)
    if match and _starts_uppercase(match.group("title")):
        return True
    match = ROMAN_HEADING_RE.match(stripped)
    return bool(match and _starts_uppercase(match.group("title")))


def _detect_heading(
    text: str, is_bold: bool, font_size: float, median_size: float
) -> tuple[str, str, int] | None:
    """Classify a block as a section heading.

    Args:
        text: the raw text of the block.
        is_bold: whether the block is rendered in a bold font.
        font_size: the largest font size used in the block.
        median_size: the median font size of the document.

    Returns:
        ``(title, number, level)`` of the heading or ``None`` when the block is
        not a heading.
    """
    if "\n" in text:
        return None
    stripped = " ".join(text.split())
    if not stripped or len(stripped) > MAX_HEADING_LENGTH:
        return None
    if stripped.rstrip(". ").lower() in NAMED_HEADINGS:
        return stripped, "", 1
    emphasised = is_bold or stripped.isupper() or font_size >= median_size + HEADING_SIZE_MARGIN
    match = NUMBERED_HEADING_RE.match(stripped)
    if match:
        title = match.group("title")
        if not _starts_uppercase(title):
            return None
        number = match.group("number")
        level = number.count(".") + 1
        if level == 1 and not emphasised:
            return None
        return stripped, number, level
    match = ROMAN_HEADING_RE.match(stripped)
    if match:
        title = match.group("title")
        if not _starts_uppercase(title) or not emphasised:
            return None
        return stripped, match.group("number"), 1
    return None


def detect_sections(blocks: list[TextBlock]) -> list[Section]:
    """Detect the section headings of a paper.

    Args:
        blocks: the text blocks of the paper in reading order.

    Returns:
        The detected sections, in reading order.  ``Section.block_index`` is
        the index of the heading block inside *blocks*.
    """
    sizes = [_block_size(b) for b in blocks if b.font_sizes]
    median_size = statistics.median(sizes) if sizes else 0.0
    sections: list[Section] = []
    for index, block in enumerate(blocks):
        heading = _detect_heading(block.text, block.is_bold, _block_size(block), median_size)
        if heading is None:
            continue
        title, number, level = heading
        sections.append(
            Section(
                title=title,
                number=number,
                level=level,
                page=block.page,
                block_index=index,
            )
        )
    return sections


def group_into_sections(paragraphs: list[Paragraph], sections: list[Section]) -> list[Paragraph]:
    """Assign every paragraph to the section it belongs to.

    A paragraph belongs to the last section that starts before it; paragraphs
    that appear before the first heading keep an empty section.

    Args:
        paragraphs: the paragraphs in reading order.
        sections: the detected sections.

    Returns:
        The same paragraph objects, with :attr:`~paperaudit.models.Paragraph.section`
        filled in.
    """
    ordered = sorted(sections, key=lambda s: (s.page, s.block_index))
    result: list[Paragraph] = []
    for paragraph in paragraphs:
        anchor = (
            paragraph.page,
            paragraph.block_indices[0] if paragraph.block_indices else 0,
        )
        title = ""
        for section in ordered:
            if (section.page, section.block_index) <= anchor:
                title = section.title
            else:
                break
        paragraph.section = title
        result.append(paragraph)
    return result


# --------------------------------------------------------------------------------------
# Paragraphs
# --------------------------------------------------------------------------------------


def _merges(previous: TextBlock, block: TextBlock, previous_text: str) -> bool:
    """Decide whether *block* continues the paragraph of *previous*."""
    if previous.page != block.page:
        return False
    if previous.is_bold or block.is_bold:
        return False
    if _looks_like_heading(previous_text) or _looks_like_heading(block.text):
        return False
    if previous_text.endswith(TERMINAL_PUNCTUATION):
        return False
    size = max(_block_size(previous), _block_size(block), 1.0)
    gap = block.bbox[1] - previous.bbox[3]
    return gap <= PARAGRAPH_GAP_RATIO * size


def split_paragraphs(blocks: list[TextBlock]) -> list[Paragraph]:
    """Split the text blocks of a paper into paragraphs.

    Consecutive blocks are merged into one paragraph when they are visually
    contiguous (no large vertical gap), when the first one does not end with
    sentence punctuation and when neither of them is a heading or a bold
    block.  Paragraph text is whitespace normalised.

    Args:
        blocks: the text blocks of the paper in reading order.

    Returns:
        The paragraphs in reading order.  ``Paragraph.block_indices`` holds
        the indices of the source blocks inside the list that was passed in.
    """
    paragraphs: list[Paragraph] = []
    previous: tuple[Paragraph, TextBlock] | None = None
    for index, block in enumerate(blocks):
        text = " ".join(block.text.split())
        if not text:
            continue
        if previous is not None:
            paragraph, previous_block = previous
            if _merges(previous_block, block, paragraph.text):
                paragraph.text = f"{paragraph.text} {text}".strip()
                paragraph.block_indices.append(index)
                previous = (paragraph, block)
                continue
        paragraph = Paragraph(
            text=text,
            page=block.page,
            index=len(paragraphs),
            block_indices=[index],
        )
        paragraphs.append(paragraph)
        previous = (paragraph, block)
    return paragraphs


# --------------------------------------------------------------------------------------
# Title
# --------------------------------------------------------------------------------------


def extract_title(blocks: list[TextBlock]) -> str:
    """Extract the title of a paper from its first page.

    The title is the block with the largest font size in the upper part of the
    first page.  Vertically adjacent blocks of the same size are joined, so a
    title that is wrapped over two lines is returned as one string.

    Args:
        blocks: the text blocks of the paper in reading order.

    Returns:
        The title, or an empty string when it cannot be determined.
    """
    usable = [b for b in blocks if b.text.strip()]
    if not usable:
        return ""
    first_page = min(b.page for b in usable)
    page_blocks = [b for b in usable if b.page == first_page]
    if not page_blocks:
        return ""
    top = min(b.bbox[1] for b in page_blocks)
    bottom = max(b.bbox[3] for b in page_blocks)
    limit = top + TITLE_TOP_RATIO * max(bottom - top, 1.0)
    candidates = [b for b in page_blocks if b.bbox[1] <= limit] or page_blocks
    sizes = [_block_size(b) for b in candidates if b.font_sizes]
    if not sizes:
        return ""
    largest = max(sizes)
    title_blocks = sorted(
        (b for b in candidates if _block_size(b) >= largest - 0.01),
        key=lambda b: (round(b.bbox[1], 2), round(b.bbox[0], 2)),
    )
    parts: list[str] = []
    previous_bottom: float | None = None
    for block in title_blocks:
        if previous_bottom is not None and block.bbox[1] - previous_bottom > 0.9 * largest:
            break
        parts.append(" ".join(block.text.split()))
        previous_bottom = block.bbox[3]
    return " ".join(parts).strip()


# --------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------


def parse_pdf(path: str | Path) -> ParsedPaper:
    """Parse a paper PDF into a :class:`~paperaudit.models.ParsedPaper`.

    The parse is deterministic: no language model is involved and the same PDF
    always yields the same result.

    Args:
        path: the path of the PDF file.

    Returns:
        The parsed paper.  Pages that could not be processed are reported in
        :attr:`~paperaudit.models.ParsedPaper.warnings` instead of aborting
        the run.

    Raises:
        ValueError: when the file cannot be read or is not a readable PDF.
    """
    file_path = Path(path)
    try:
        data = file_path.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read {file_path}: {exc}") from exc
    digest = hashlib.sha256(data).hexdigest()

    paper = ParsedPaper(path=str(file_path), sha256=digest)
    try:
        document = pymupdf.open(stream=data, filetype="pdf")  # type: ignore[no-untyped-call]
    except Exception as exc:
        raise ValueError(f"cannot open {file_path} as a PDF: {exc}") from exc

    blocks: list[TextBlock] = []
    fonts: dict[int, list[str]] = {}
    tables: list[PaperTable] = []
    formulas: list[FormulaBlock] = []
    two_column_pages = 0

    try:
        for page_index in range(document.page_count):
            page = document[page_index]
            page_no = page_index + 1
            try:
                page_blocks, fonts_by_no = _extract_page_blocks(page, page_no)
                layout = detect_columns(page_blocks, page.rect.width)
                ordered = order_blocks(page_blocks, layout)
                page_tables = reconstruct_tables(page, page_no)
                page_fonts: dict[int, list[str]] = {
                    position: fonts_by_no.get(block.block_no, [])
                    for position, block in enumerate(ordered)
                }
                page_formulas = detect_formulas(ordered, page_fonts)
            except Exception as exc:
                paper.warnings.append(f"page {page_no}: {exc.__class__.__name__}: {exc}")
                continue
            if layout == "two_column":
                two_column_pages += 1
            offset = len(blocks)
            for position, block in enumerate(ordered):
                blocks.append(block)
                fonts[offset + position] = page_fonts.get(position, [])
            tables.extend(page_tables)
            formulas.extend(page_formulas)

        paper.blocks = blocks
        paper.n_pages = document.page_count
        paper.layout = "two_column" if two_column_pages else "single"
        paper.tables = tables
        paper.formulas = formulas
        paper.title = extract_title(blocks)
        sections = detect_sections(blocks)
        paper.sections = sections
        paper.paragraphs = group_into_sections(split_paragraphs(blocks), sections)
    finally:
        document.close()  # type: ignore[no-untyped-call]
    return paper
