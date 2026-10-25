"""Stage 1 of PaperAudit: deterministic parsing of paper PDFs.

The public API of the package is re-exported here so that callers can simply
``from paperaudit.pdf import parse_pdf``.
"""

from __future__ import annotations

from paperaudit.pdf.formulas import (
    MATH_FONT_PATTERN,
    SYMBOL_PATTERN,
    detect_formulas,
    extract_symbols,
)
from paperaudit.pdf.layout import (
    cluster_1d,
    column_index,
    columns_are_complementary,
    detect_columns,
    order_blocks,
)
from paperaudit.pdf.parse import (
    detect_sections,
    extract_title,
    group_into_sections,
    parse_pdf,
    split_paragraphs,
)
from paperaudit.pdf.tables import extract_table_numbers, reconstruct_tables

__all__ = [
    "MATH_FONT_PATTERN",
    "SYMBOL_PATTERN",
    "cluster_1d",
    "column_index",
    "columns_are_complementary",
    "detect_columns",
    "detect_formulas",
    "detect_sections",
    "extract_symbols",
    "extract_table_numbers",
    "extract_title",
    "group_into_sections",
    "order_blocks",
    "parse_pdf",
    "reconstruct_tables",
    "split_paragraphs",
]
