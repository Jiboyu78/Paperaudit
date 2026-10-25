"""Column detection and reading-order reconstruction for PDF pages.

Everything in this module is derived from page geometry only.  No language
model is involved, so the reading order of a given PDF is reproducible.

The central idea is a two step approach:

1. *Cluster* the horizontal centre of every text block on a page
   (:func:`cluster_1d`).  Two-column papers produce two groups of blocks that
   are separated horizontally, single-column papers produce one.
2. *Verify* that the page really has two columns by looking for the vertical
   *gutter* — the band of whitespace between them (:func:`_find_gutter`).
   A single-column page with a centred title has no such gutter, and neither
   has a page whose blocks merely differ in width.

The gutter is also used to split a two-column page into its left column, its
right column and the blocks that span both of them (title, abstract,
full-width figures).  Those spanning blocks cut the page into horizontal
*bands*; inside a band the left column is read completely before the right
column, which is the conventional reading order of two-column papers.
"""

from __future__ import annotations

import math
from typing import Literal

from paperaudit.models import TextBlock

__all__ = [
    "cluster_1d",
    "column_index",
    "columns_are_complementary",
    "detect_columns",
    "order_blocks",
]

Layout = Literal["single", "two_column"]
"""The two page layouts PaperAudit understands."""

COLUMN_GAP_RATIO = 0.10
"""Minimum centre-to-centre distance (as a fraction of the page width) that
separates two text columns."""

MIN_BLOCKS_FOR_COLUMNS = 4
"""A page must contain at least this many text blocks before a two-column
layout is considered."""

MIN_GUTTER_WIDTH = 20.0
"""The whitespace band between two columns has to be at least this wide (in
points)."""

MAX_GUTTER_COVERAGE = 0.25
"""Fraction of the blocks that may reach into the gutter; everything above
that value is treated as content, not as whitespace."""

WIDE_OVERLAP_RATIO = 0.25
"""A block that reaches this far into the gutter is considered to span both
columns."""


def cluster_1d(values: list[float], gap_threshold: float) -> list[list[float]]:
    """Group one-dimensional values into clusters separated by large gaps.

    Args:
        values: the values to cluster; the input order is irrelevant.
        gap_threshold: the smallest gap that is allowed to separate two
            clusters.  A non-positive threshold degenerates to "only exactly
            equal values are grouped".

    Returns:
        A list of clusters, each holding the values that belong together.
        Both the clusters and the values inside them are sorted in ascending
        order.  An empty input yields an empty list.
    """
    if not values:
        return []
    threshold = max(float(gap_threshold), 0.0)
    ordered = sorted(values)
    clusters: list[list[float]] = [[ordered[0]]]
    for value in ordered[1:]:
        if value - clusters[-1][-1] > threshold:
            clusters.append([value])
        else:
            clusters[-1].append(value)
    return clusters


def _center_x(block: TextBlock) -> float:
    """Horizontal centre of a text block."""
    x0, _, x1, _ = block.bbox
    return (x0 + x1) / 2.0


def _cluster_blocks(blocks: list[TextBlock], page_width: float) -> list[list[float]]:
    """Cluster the horizontal centres of *blocks* into column candidates."""
    centres = [_center_x(b) for b in blocks]
    threshold = max(page_width, 1.0) * COLUMN_GAP_RATIO
    return cluster_1d(centres, threshold)


def _find_gutter(blocks: list[TextBlock]) -> tuple[float, float] | None:
    """Find the vertical whitespace band that separates two text columns.

    The horizontal projection of the page is rasterised into one point wide
    bins and every block is added to the bins it covers.  A gutter is the
    widest run of bins that is reached by only a few blocks — in a two-column
    paper that is the empty band between the columns, which only a spanning
    element such as the title may cross.

    Args:
        blocks: the text blocks of a page.

    Returns:
        The left and right edge of the gutter or ``None`` when the page does
        not contain one.
    """
    if len(blocks) < 2:
        return None
    left = min(b.bbox[0] for b in blocks)
    right = max(b.bbox[2] for b in blocks)
    if right - left < MIN_GUTTER_WIDTH:
        return None

    bins = math.ceil(right - left) + 1
    coverage = [0] * bins
    for block in blocks:
        start = max(0, min(math.floor(block.bbox[0] - left), bins - 1))
        end = max(start, min(math.ceil(block.bbox[2] - left), bins - 1))
        for index in range(start, end + 1):
            coverage[index] += 1

    threshold = max(1, int(len(blocks) * MAX_GUTTER_COVERAGE))
    best: tuple[int, int] | None = None
    best_length = 0
    index = 0
    while index < bins:
        if coverage[index] <= threshold:
            end = index
            while end + 1 < bins and coverage[end + 1] <= threshold:
                end += 1
            length = end - index + 1
            # A band at the edge of the text is a margin, not a gutter.
            if length > best_length and index > 0 and end < bins - 1:
                best_length = length
                best = (index, end)
            index = end + 1
        else:
            index += 1

    if best is None or best_length < MIN_GUTTER_WIDTH:
        return None
    start, end = best
    return (left + start, left + end + 1)


def _column_of(block: TextBlock, gutter: tuple[float, float]) -> int:
    """Classify a block against a gutter.

    Args:
        block: the block to classify.
        gutter: the left and right edge of the gutter.

    Returns:
        ``0`` for the left column, ``1`` for the right column and ``-1`` for a
        block that spans both columns.
    """
    gutter_left, gutter_right = gutter
    width = max(gutter_right - gutter_left, 1.0)
    overlap = min(block.bbox[2], gutter_right) - max(block.bbox[0], gutter_left)
    if overlap > WIDE_OVERLAP_RATIO * width:
        return -1
    if _center_x(block) < (gutter_left + gutter_right) / 2.0:
        return 0
    return 1


def columns_are_complementary(blocks: list[TextBlock], clusters: list[list[float]]) -> bool:
    """Check whether two column clusters really behave like two text columns.

    A genuine two-column layout satisfies all of the following:

    * at least two clusters of block centres exist;
    * a vertical gutter of whitespace separates the two columns;
    * both sides of the gutter carry a comparable number of blocks.

    The gutter check is what separates a real two-column page from a
    single-column page that merely happens to contain a centred title.

    Args:
        blocks: the text blocks the clusters were computed from.
        clusters: the clusters produced by :func:`cluster_1d`; the first and
            the last cluster are used as the left and the right column.

    Returns:
        ``True`` when the clusters look like two complementary columns.
    """
    if len(clusters) < 2:
        return False
    gutter = _find_gutter(blocks)
    if gutter is None:
        return False

    left_blocks = [b for b in blocks if _column_of(b, gutter) == 0]
    right_blocks = [b for b in blocks if _column_of(b, gutter) == 1]
    if len(left_blocks) < 2 or len(right_blocks) < 2:
        return False
    smaller = min(len(left_blocks), len(right_blocks))
    larger = max(len(left_blocks), len(right_blocks))
    if smaller / larger < 0.25:
        return False

    # The outermost clusters have to sit on the matching side of the gutter.
    left_matches = any(min(clusters[0]) <= _center_x(b) <= max(clusters[0]) for b in left_blocks)
    right_matches = any(
        min(clusters[-1]) <= _center_x(b) <= max(clusters[-1]) for b in right_blocks
    )
    return left_matches and right_matches


def detect_columns(blocks: list[TextBlock], page_width: float) -> Literal["single", "two_column"]:
    """Detect the column layout of a page.

    Args:
        blocks: the text blocks of the page (positioned, not necessarily
            ordered).
        page_width: the width of the page in points.

    Returns:
        ``"two_column"`` when the blocks form two complementary columns,
        ``"single"`` otherwise.
    """
    usable = [b for b in blocks if b.text.strip()]
    if len(usable) < MIN_BLOCKS_FOR_COLUMNS or page_width <= 0:
        return "single"
    clusters = _cluster_blocks(usable, page_width)
    if len(clusters) < 2:
        return "single"
    return "two_column" if columns_are_complementary(usable, clusters) else "single"


def column_index(bbox: tuple[float, float, float, float], clusters: list[list[float]]) -> int:
    """Return the index of the column a bounding box belongs to.

    Args:
        bbox: the bounding box to classify, in page coordinates.
        clusters: the clusters produced by :func:`cluster_1d`.

    Returns:
        The index of the cluster whose horizontal range contains the centre of
        *bbox*.  When the centre falls between clusters, the index of the
        nearest cluster is returned.  An empty *clusters* list yields ``0``.
    """
    if not clusters:
        return 0
    x0, _, x1, _ = bbox
    centre = (x0 + x1) / 2.0
    best_index = 0
    best_distance = float("inf")
    for index, cluster in enumerate(clusters):
        if not cluster:
            continue
        low, high = min(cluster), max(cluster)
        if low <= centre <= high:
            return index
        distance = low - centre if centre < low else centre - high
        if distance < best_distance:
            best_distance = distance
            best_index = index
    return best_index


def _order_single(blocks: list[TextBlock]) -> list[TextBlock]:
    """Sort blocks top-to-bottom, then left-to-right (single column)."""
    ordered = sorted(blocks, key=lambda b: (round(b.bbox[1], 2), round(b.bbox[0], 2)))
    for block in ordered:
        block.column = 0
    return ordered


def _sort_column(blocks: list[TextBlock]) -> list[TextBlock]:
    """Sort blocks inside a single column by vertical then horizontal position."""
    return sorted(blocks, key=lambda b: (round(b.bbox[1], 2), round(b.bbox[0], 2)))


def _emit_band(
    band: list[TextBlock],
    left_blocks: list[TextBlock],
    right_blocks: list[TextBlock],
) -> list[TextBlock]:
    """Order the blocks of one horizontal band: left column, then right column."""
    band_ids = {id(b) for b in band}
    left = [b for b in left_blocks if id(b) in band_ids]
    right = [b for b in right_blocks if id(b) in band_ids]
    return _sort_column(left) + _sort_column(right)


def order_blocks(blocks: list[TextBlock], layout: str) -> list[TextBlock]:
    """Reorder the blocks of a page into human reading order.

    For a single-column page the blocks are sorted by their vertical position
    and, for blocks on the same line, by their horizontal position.

    For a two-column page the page is first split into horizontal *bands* by
    the blocks that span the gutter between the columns (a title or a
    full-width figure).  Inside every band the left column is read completely
    before the right column, which is the conventional reading order of
    two-column papers.

    Args:
        blocks: the blocks of a single page.
        layout: ``"single"`` or ``"two_column"`` (as returned by
            :func:`detect_columns`).

    Returns:
        A new list with the blocks in reading order.  The returned objects are
        the same objects that were passed in; their ``column`` attribute is set
        to the index of the column they belong to (``0`` = left, ``1`` = right).
        Blocks that span both columns keep the column ``0``.
    """
    if not blocks:
        return []
    if layout != "two_column":
        return _order_single(blocks)

    gutter = _find_gutter(blocks)
    if gutter is None:
        return _order_single(blocks)

    left_blocks = [b for b in blocks if _column_of(b, gutter) == 0]
    right_blocks = [b for b in blocks if _column_of(b, gutter) == 1]
    wide = [b for b in blocks if _column_of(b, gutter) == -1]
    if len(left_blocks) < 2 or len(right_blocks) < 2:
        return _order_single(blocks)

    if not wide:
        ordered = _sort_column(left_blocks) + _sort_column(right_blocks)
    else:
        wide_sorted = sorted(wide, key=lambda b: (round(b.bbox[1], 2), round(b.bbox[0], 2)))
        bands: list[list[TextBlock]] = [[] for _ in range(len(wide_sorted) + 1)]
        for block in left_blocks + right_blocks:
            index = 0
            for position, wide_block in enumerate(wide_sorted):
                if block.bbox[1] >= wide_block.bbox[3]:
                    index = position + 1
                else:
                    break
            bands[index].append(block)
        ordered = []
        for position, wide_block in enumerate(wide_sorted):
            ordered.extend(_emit_band(bands[position], left_blocks, right_blocks))
            ordered.append(wide_block)
        ordered.extend(_emit_band(bands[-1], left_blocks, right_blocks))

    right_ids = {id(b) for b in right_blocks}
    for block in ordered:
        block.column = 1 if id(block) in right_ids else 0
    return ordered
