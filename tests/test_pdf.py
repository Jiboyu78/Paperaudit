"""Tests for the deterministic PDF parser (Stage 1 of PaperAudit).

Every document used here is generated locally with PyMuPDF — the test suite
never touches the network.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pymupdf
import pytest

from paperaudit.models import PaperTable, TextBlock
from paperaudit.pdf import (
    cluster_1d,
    column_index,
    columns_are_complementary,
    detect_columns,
    detect_formulas,
    detect_sections,
    extract_symbols,
    extract_table_numbers,
    extract_title,
    group_into_sections,
    order_blocks,
    parse_pdf,
    reconstruct_tables,
    split_paragraphs,
)
from pdf_fixtures import build_synthetic_paper_pdf


def make_block(
    text: str,
    bbox: tuple[float, float, float, float],
    *,
    page: int = 1,
    size: float = 10.0,
    bold: bool = False,
) -> TextBlock:
    """Build a :class:`TextBlock` for the unit tests."""
    return TextBlock(
        text=text,
        bbox=bbox,
        page=page,
        block_no=0,
        font_sizes=[size],
        is_bold=bold,
    )


# --------------------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------------------


def test_cluster_1d_splits_on_large_gaps() -> None:
    """Values separated by a gap larger than the threshold form separate clusters."""
    clusters = cluster_1d([0.0, 1.0, 2.0, 10.0, 11.0, 30.0], 3.0)
    assert clusters == [[0.0, 1.0, 2.0], [10.0, 11.0], [30.0]]


def test_cluster_1d_handles_empty_input() -> None:
    """An empty input yields no clusters."""
    assert cluster_1d([], 5.0) == []


def test_detect_columns_single_column() -> None:
    """Blocks that share one horizontal band are a single column."""
    blocks = [
        make_block("first line of the abstract", (72, 100, 500, 112)),
        make_block("second line of the abstract", (72, 118, 500, 130)),
        make_block("third line of the abstract", (72, 136, 500, 148)),
        make_block("fourth line of the abstract", (72, 154, 500, 166)),
    ]
    assert detect_columns(blocks, 595.0) == "single"


def test_detect_columns_two_column() -> None:
    """Two separated bands of blocks are detected as two columns."""
    blocks = [
        make_block("left one", (72, 100, 250, 112)),
        make_block("left two", (72, 130, 250, 142)),
        make_block("left three", (72, 160, 250, 172)),
        make_block("right one", (320, 100, 500, 112)),
        make_block("right two", (320, 130, 500, 142)),
        make_block("right three", (320, 160, 500, 172)),
    ]
    assert detect_columns(blocks, 595.0) == "two_column"


def test_columns_are_complementary_requires_a_gutter() -> None:
    """Two clusters that overlap horizontally are not complementary columns."""
    blocks = [
        make_block("left one", (72, 100, 250, 112)),
        make_block("left two", (72, 130, 250, 142)),
        make_block("right one", (200, 100, 500, 112)),
        make_block("right two", (200, 130, 500, 142)),
    ]
    clusters = cluster_1d([(b.bbox[0] + b.bbox[2]) / 2 for b in blocks], 60.0)
    assert len(clusters) == 2
    assert columns_are_complementary(blocks, clusters) is False


def test_column_index_maps_a_box_to_its_cluster() -> None:
    """A box is assigned to the cluster that contains its centre."""
    clusters = [[100.0, 110.0], [400.0, 410.0]]
    assert column_index((90, 0, 120, 10), clusters) == 0
    assert column_index((390, 0, 420, 10), clusters) == 1
    assert column_index((0, 0, 10, 10), clusters) == 0
    assert column_index((0, 0, 10, 10), []) == 0


def test_order_blocks_single_column_sorts_by_position() -> None:
    """A single-column page is read top to bottom."""
    blocks = [
        make_block("third", (72, 300, 300, 312)),
        make_block("first", (72, 100, 300, 112)),
        make_block("second", (72, 200, 300, 212)),
    ]
    ordered = order_blocks(blocks, "single")
    assert [b.text for b in ordered] == ["first", "second", "third"]
    assert all(b.column == 0 for b in ordered)


def test_order_blocks_two_columns_reads_left_column_first() -> None:
    """In a two-column page the left column is read before the right column."""
    blocks = [
        make_block("right top", (320, 100, 500, 112)),
        make_block("right bottom", (320, 200, 500, 212)),
        make_block("left top", (72, 100, 250, 112)),
        make_block("left bottom", (72, 200, 250, 212)),
    ]
    ordered = order_blocks(blocks, "two_column")
    texts = [b.text for b in ordered]
    assert texts.index("left top") < texts.index("right top")
    assert texts.index("left bottom") < texts.index("right bottom")
    columns = {b.text: b.column for b in ordered}
    assert columns["left top"] == 0
    assert columns["right top"] == 1


# --------------------------------------------------------------------------------------
# Paragraphs, sections and title
# --------------------------------------------------------------------------------------


def test_split_paragraphs_keeps_sentences_apart() -> None:
    """Blocks that end a sentence become separate paragraphs."""
    blocks = [
        make_block("The first paragraph ends here.", (72, 100, 400, 112)),
        make_block("The second paragraph ends here.", (72, 130, 400, 142)),
        make_block("The third paragraph ends here.", (72, 160, 400, 172)),
    ]
    paragraphs = split_paragraphs(blocks)
    assert len(paragraphs) == 3
    assert paragraphs[0].text == "The first paragraph ends here."
    assert paragraphs[0].index == 0
    assert paragraphs[2].block_indices == [2]


def test_split_paragraphs_merges_wrapped_lines() -> None:
    """A block that continues a sentence is merged into the previous paragraph."""
    blocks = [
        make_block("A sentence that is", (72, 100, 200, 112)),
        make_block("continued on the next line.", (72, 113, 260, 125)),
    ]
    paragraphs = split_paragraphs(blocks)
    assert len(paragraphs) == 1
    assert paragraphs[0].text == "A sentence that is continued on the next line."
    assert paragraphs[0].block_indices == [0, 1]


def test_detect_sections_finds_numbered_and_named_headings() -> None:
    """Numbered, roman and named headings are detected."""
    blocks = [
        make_block("Abstract", (72, 100, 200, 112), size=12, bold=True),
        make_block("1. Introduction", (72, 130, 300, 142), size=12, bold=True),
        make_block("2.1 Related Work", (72, 160, 300, 172), size=12, bold=True),
        make_block("IV. Experiments", (72, 190, 320, 202), size=12, bold=True),
        make_block("Some ordinary prose that is not a heading.", (72, 220, 500, 232)),
    ]
    sections = detect_sections(blocks)
    titles = [s.title for s in sections]
    assert titles == ["Abstract", "1. Introduction", "2.1 Related Work", "IV. Experiments"]
    assert sections[2].number == "2.1"
    assert sections[2].level == 2
    assert sections[3].number == "IV"


def test_group_into_sections_assigns_the_closest_heading() -> None:
    """Every paragraph is assigned to the section that precedes it."""
    blocks = [
        make_block("1. Introduction", (72, 100, 300, 112), size=12, bold=True),
        make_block("Body of the introduction.", (72, 130, 400, 142)),
        make_block("2. Method", (72, 160, 300, 172), size=12, bold=True),
        make_block("Body of the method.", (72, 190, 400, 202)),
    ]
    sections = detect_sections(blocks)
    paragraphs = group_into_sections(split_paragraphs(blocks), sections)
    assert [p.section for p in paragraphs] == [
        "1. Introduction",
        "1. Introduction",
        "2. Method",
        "2. Method",
    ]


def test_extract_title_picks_the_largest_font() -> None:
    """The title is the largest text near the top of the first page."""
    blocks = [
        make_block("A Paper Title In Large Type", (72, 80, 500, 104), size=18, bold=True),
        make_block("Jane Auditor and John Verifier", (72, 112, 400, 124), size=10),
        make_block("Abstract", (72, 140, 200, 152), size=12, bold=True),
    ]
    assert extract_title(blocks) == "A Paper Title In Large Type"


# --------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------


def build_table_pdf(path: Path, *, with_text: bool = True) -> Path:
    """Write a PDF that contains a single three-line table."""
    document = pymupdf.open()
    page = document.new_page(width=595, height=842)
    page.insert_text((72, 396), "Table 1: Synthetic results.", fontsize=9, fontname="helv")
    for y in (408.0, 428.0, 468.0):
        page.draw_line(pymupdf.Point(72, y), pymupdf.Point(300, y), width=0.8)
    if with_text:
        page.insert_text((76, 420), "Model", fontsize=9, fontname="helv")
        page.insert_text((194, 420), "Acc", fontsize=9, fontname="helv")
        page.insert_text((76, 440), "Ours", fontsize=9, fontname="helv")
        page.insert_text((194, 440), "95.3", fontsize=9, fontname="helv")
    document.save(str(path))
    document.close()
    return path


def test_reconstruct_tables_from_drawn_lines(tmp_path: Path) -> None:
    """A drawn three-line table is reconstructed into rows and cells."""
    path = build_table_pdf(tmp_path / "table.pdf")
    document = pymupdf.open(str(path))
    try:
        tables = reconstruct_tables(document[0], 1)
    finally:
        document.close()
    assert len(tables) == 1
    table = tables[0]
    assert table.parsed is True
    assert table.page == 1
    assert table.rows == [["Model", "Acc"], ["Ours", "95.3"]]
    assert "Table 1" in table.caption


def test_reconstruct_tables_falls_back_to_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the table finder fails the geometric fallback still reconstructs it."""

    def boom(self: pymupdf.Page) -> object:
        raise RuntimeError("table finder is unavailable")

    monkeypatch.setattr(pymupdf.Page, "find_tables", boom)
    path = build_table_pdf(tmp_path / "table.pdf")
    document = pymupdf.open(str(path))
    try:
        tables = reconstruct_tables(document[0], 1)
    finally:
        document.close()
    assert len(tables) == 1
    assert tables[0].parsed is True
    assert tables[0].rows == [["Model", "Acc"], ["Ours", "95.3"]]


def test_unparsable_table_is_reported_explicitly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A table that cannot be reconstructed is reported with ``parsed=False``."""

    def boom(self: pymupdf.Page) -> object:
        raise RuntimeError("table finder is unavailable")

    monkeypatch.setattr(pymupdf.Page, "find_tables", boom)
    path = build_table_pdf(tmp_path / "empty_table.pdf", with_text=False)
    document = pymupdf.open(str(path))
    try:
        tables = reconstruct_tables(document[0], 1)
    finally:
        document.close()
    assert len(tables) == 1
    assert tables[0].parsed is False
    assert tables[0].bbox is not None


def test_extract_table_numbers_returns_every_number() -> None:
    """All numeric cells are returned as floats."""
    table = PaperTable(
        page=1,
        rows=[["Model", "Acc"], ["Ours", "95.3"], ["Baseline", "1,024"]],
    )
    numbers = extract_table_numbers(table)
    assert 95.3 in numbers
    assert 1024.0 in numbers
    assert all(isinstance(value, float) for value in numbers)


# --------------------------------------------------------------------------------------
# Formulas
# --------------------------------------------------------------------------------------


def test_extract_symbols_finds_single_letters_and_greeks() -> None:
    """Single latin letters and greek letters are extracted, words are not."""
    symbols = extract_symbols("x = y + α")
    assert symbols == ["x", "y", "α"]
    assert "model" not in extract_symbols("the model is evaluated")


def test_detect_formulas_uses_symbol_density() -> None:
    """A short, symbol dense block is detected as a formula."""
    blocks = [
        make_block("E = mc^2", (72, 100, 200, 112)),
        make_block("We evaluate the model on the benchmark dataset.", (72, 130, 500, 142)),
    ]
    formulas = detect_formulas(blocks, ["Helvetica"])
    assert len(formulas) == 1
    assert formulas[0].text == "E = mc^2"
    assert formulas[0].symbols == ["E"]


def test_detect_formulas_uses_math_fonts() -> None:
    """A block set in a math font is a formula even without operators."""
    blocks = [make_block("α β γ", (72, 100, 200, 112))]
    formulas = detect_formulas(blocks, {0: ["CMMI10"]})
    assert len(formulas) == 1
    assert formulas[0].symbols == ["α", "β", "γ"]


# --------------------------------------------------------------------------------------
# End to end
# --------------------------------------------------------------------------------------


def test_parse_pdf_end_to_end(tmp_path: Path) -> None:
    """The complete parse of a synthetic paper yields the expected structure."""
    path = build_synthetic_paper_pdf(tmp_path / "paper.pdf")
    paper = parse_pdf(path)

    assert paper.sha256
    assert len(paper.sha256) == 64
    assert paper.n_pages == 2
    assert paper.paragraphs
    assert paper.blocks
    assert paper.warnings == []

    assert paper.title == "Deterministic Paper Parsing for Reproducibility Audits"
    assert paper.layout == "single"

    titles = [section.title for section in paper.sections]
    assert "1. Introduction" in titles
    assert "2. Method" in titles
    assert "3. Experiments" in titles
    assert "4. Conclusion" in titles

    assert any(
        "Reproducibility audits compare the claims" in paragraph.text
        for paragraph in paper.paragraphs
    )

    assert len(paper.tables) == 1
    assert paper.tables[0].rows == [["Model", "Acc"], ["Ours", "95.3"]]

    assert any(formula.text == "E = mc^2" for formula in paper.formulas)

    # every paragraph knows the section it belongs to
    method_paragraphs = [
        paragraph for paragraph in paper.paragraphs if paragraph.section == "2. Method"
    ]
    assert method_paragraphs


def test_parse_pdf_two_column_reading_order(tmp_path: Path) -> None:
    """A two-column paper is detected and read column by column."""
    path = build_synthetic_paper_pdf(tmp_path / "two_column.pdf", two_column=True)
    paper = parse_pdf(path)

    assert paper.layout == "two_column"
    texts = [paragraph.text for paragraph in paper.paragraphs]
    left = texts.index("Left column alpha line.")
    right = texts.index("Right column alpha line.")
    assert left < right, "the left column has to be read before the right column"


def build_realistic_two_column_pdf(path: Path) -> Path:
    """Write a two-column page with wrapped paragraphs and narrow headings."""
    document = pymupdf.open()
    page = document.new_page(width=595, height=842)
    page.insert_text((72, 80), "A Realistic Two Column Paper", fontsize=16, fontname="hebo")
    page.insert_text((72, 100), "A. Author and B. Author", fontsize=10, fontname="helv")

    def column(x: float, y: float, heading: str, paragraphs: list[str]) -> None:
        page.insert_text((x, y), heading, fontsize=11, fontname="hebo")
        offset = y + 16.0
        for text in paragraphs:
            for line in textwrap.wrap(text, 42):
                page.insert_text((x, offset), line, fontsize=9, fontname="helv")
                offset += 13.0
            offset += 8.0

    column(
        72,
        130,
        "1. Introduction",
        [
            "The left column of a two column paper contains the first half of the text.",
            "Reading order has to follow the columns and not the vertical position.",
        ],
    )
    column(
        320,
        130,
        "2. Method",
        [
            "The right column holds the remainder of the paper and the experiments.",
            "Because both columns start at the same height a naive sort would interleave them.",
        ],
    )
    document.save(str(path))
    document.close()
    return path


def test_parse_pdf_realistic_two_column_order(tmp_path: Path) -> None:
    """Wrapped paragraphs and narrow headings do not break the reading order."""
    path = build_realistic_two_column_pdf(tmp_path / "realistic.pdf")
    paper = parse_pdf(path)

    assert paper.layout == "two_column"
    texts = [paragraph.text for paragraph in paper.paragraphs]
    first_left = texts.index(
        "The left column of a two column paper contains the first half of the text."
    )
    first_right = texts.index(
        "The right column holds the remainder of the paper and the experiments."
    )
    assert first_left < first_right

    sections = [paragraph.section for paragraph in paper.paragraphs]
    assert sections[first_left] == "1. Introduction"
    assert sections[first_right] == "2. Method"


def test_parse_pdf_reports_broken_pages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A page that cannot be processed is reported as a warning."""

    def boom(page: pymupdf.Page, page_no: int) -> list[PaperTable]:
        raise RuntimeError("table reconstruction is broken")

    monkeypatch.setattr("paperaudit.pdf.parse.reconstruct_tables", boom)
    path = build_synthetic_paper_pdf(tmp_path / "paper.pdf")
    paper = parse_pdf(path)

    assert len(paper.warnings) == 2
    assert "page 1" in paper.warnings[0]
    assert "table reconstruction is broken" in paper.warnings[0]
    # the pages that failed do not contribute content, the run does not crash
    assert paper.paragraphs == []


def test_parse_pdf_rejects_non_pdf_files(tmp_path: Path) -> None:
    """A file that is not a PDF raises a helpful error."""
    path = tmp_path / "not_a_paper.pdf"
    path.write_text("this is not a pdf", encoding="utf-8")
    with pytest.raises(ValueError):
        parse_pdf(path)
