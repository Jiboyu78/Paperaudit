"""Notebook indexing — navigation only.

Notebooks are where a lot of the paper's *actual* numbers live, but they are
also full of noise: base64 images, plot output, long data dumps.  This module
therefore indexes a notebook **for navigation only**:

* the markdown headings (so a reader can find the section that matters),
* the function and class definitions of the code cells,
* the labels the notebook prints (which usually name the reported metric).

Cell *outputs* are never read into the returned data.  ``has_outputs`` is a
boolean flag, nothing more.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from paperaudit.models import CodeSymbol, FileCategory

__all__ = ["NotebookIndex", "index_notebook", "index_notebooks"]

MAX_NOTEBOOK_BYTES = 20_000_000
"""Notebooks larger than this are not indexed."""

MAX_CELL_CHARS = 200_000
"""Longest code cell that is analysed."""

_HEADING_PATTERN = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_PRINT_PATTERN = re.compile(r"""print\(\s*(?:f|r|b)?(['"])(.*?)\1""")
_LONG_STRING_PATTERN = re.compile(r"""(['"])(?:\\.|(?!\1).){200,}?\1""", re.DOTALL)


@dataclass(slots=True)
class NotebookIndex:
    """A navigation index of one notebook.

    Attributes:
        path: Repository-relative path of the notebook.
        symbols: The symbols found in the notebook.
        cell_count: Total number of cells.
        code_cell_count: Number of code cells.
        has_outputs: ``True`` when at least one cell carries outputs.  The
            outputs themselves are never read into this structure.
        headings: The markdown headings of the notebook, in order.
    """

    path: str
    symbols: list[CodeSymbol] = field(default_factory=list)
    cell_count: int = 0
    code_cell_count: int = 0
    has_outputs: bool = False
    headings: list[str] = field(default_factory=list)


def _strip_long_strings(source: str) -> str:
    """Replace very long string literals so embedded base64 payloads stay out."""
    return _LONG_STRING_PATTERN.sub('""', source)


def _cell_source(cell: dict[str, Any]) -> str:
    """Return the source of a notebook cell as text."""
    source = cell.get("source", "")
    if isinstance(source, list):
        return "".join(str(part) for part in source)
    return str(source)


def _cell_outputs(cell: dict[str, Any]) -> bool:
    """Return ``True`` when the cell carries outputs (without reading them)."""
    outputs = cell.get("outputs")
    return bool(outputs)


def _heading_symbols(source: str, path: str) -> list[CodeSymbol]:
    """Return one symbol per markdown heading."""
    symbols: list[CodeSymbol] = []
    for number, line in enumerate(source.splitlines(), start=1):
        match = _HEADING_PATTERN.match(line)
        if match is None:
            continue
        title = match.group(2).strip()
        if not title:
            continue
        symbols.append(
            CodeSymbol(
                name=title,
                kind="variable",
                path=path,
                line=number,
                end_line=number,
                parent=None,
                docstring="",
                signature=match.group(1),
            )
        )
    return symbols


def _print_symbols(source: str, path: str) -> list[CodeSymbol]:
    """Return one symbol per printed label."""
    symbols: list[CodeSymbol] = []
    for number, line in enumerate(source.splitlines(), start=1):
        for match in _PRINT_PATTERN.finditer(line):
            label = match.group(2).strip()
            if not label or len(label) > 200:
                continue
            symbols.append(
                CodeSymbol(
                    name=label,
                    kind="variable",
                    path=path,
                    line=number,
                    end_line=number,
                    parent=None,
                    docstring="",
                    signature="",
                )
            )
    return symbols


def _notebook_cells(raw: Any) -> list[dict[str, Any]]:
    """Return the cell dictionaries of a notebook, dropping the outputs."""
    if not isinstance(raw, dict):
        return []
    cells = raw.get("cells")
    if not isinstance(cells, list):
        return []
    cleaned: list[dict[str, Any]] = []
    for cell in cells:
        if not isinstance(cell, dict):
            continue
        # The outputs are dropped immediately: they may contain large base64
        # images and are irrelevant for navigation.
        cleaned.append(
            {
                "cell_type": cell.get("cell_type", ""),
                "source": cell.get("source", ""),
            }
        )
    return cleaned


def index_notebook(path: str | Path) -> list[CodeSymbol]:
    """Index one notebook and return its symbols.

    The returned symbols cover the markdown headings, the function and class
    definitions of the code cells, and the labels the notebook prints.  Cell
    outputs — including embedded base64 images — are never included.

    Args:
        path: The notebook file.

    Returns:
        The symbols found, ordered by cell and then by line.  An unreadable or
        malformed notebook yields an empty list.
    """
    file_path = Path(path)
    try:
        if file_path.stat().st_size > MAX_NOTEBOOK_BYTES:
            return []
        raw = json.loads(file_path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return []

    from paperaudit.repo.symbols import extract_symbols_from_source

    symbols: list[CodeSymbol] = []
    for cell in _notebook_cells(raw):
        source = _cell_source(cell)
        if not source:
            continue
        cell_type = str(cell.get("cell_type", ""))
        if cell_type == "markdown":
            symbols.extend(_heading_symbols(source, str(file_path)))
        elif cell_type == "code":
            symbols.extend(_print_symbols(source, str(file_path)))
            code = _strip_long_strings(source)[:MAX_CELL_CHARS]
            symbols.extend(extract_symbols_from_source(code, "python", str(file_path)))
    return symbols


def index_notebooks(
    repo_path: str | Path,
    files: dict[str, FileCategory] | list[str],
    *,
    notes: list[str] | None = None,
) -> list[NotebookIndex]:
    """Index every notebook of a repository.

    Args:
        repo_path: Root of the checkout.
        files: Either a mapping of path -> category or a plain list of paths.
        notes: Optional list that receives non-fatal problems.

    Returns:
        One :class:`NotebookIndex` per notebook, sorted by path.
    """
    root = Path(repo_path).expanduser()
    problems = notes if notes is not None else []
    indexes: list[NotebookIndex] = []

    paths = sorted(files)
    for rel in paths:
        if Path(rel).suffix.lower() != ".ipynb":
            continue
        full = root / rel
        try:
            raw = json.loads(full.read_text(encoding="utf-8", errors="replace"))
        except OSError as exc:
            problems.append(f"could not read notebook {rel}: {exc}")
            continue
        except ValueError as exc:
            problems.append(f"could not parse notebook {rel}: {exc}")
            continue
        cells = _notebook_cells(raw)
        code_cells = [cell for cell in cells if str(cell.get("cell_type", "")) == "code"]
        headings = [
            symbol.name
            for cell in cells
            if str(cell.get("cell_type", "")) == "markdown"
            for symbol in _heading_symbols(_cell_source(cell), rel)
        ]
        has_outputs = any(
            _cell_outputs(cell)
            for cell in (raw.get("cells") if isinstance(raw, dict) else []) or []
            if isinstance(cell, dict)
        )
        indexes.append(
            NotebookIndex(
                path=rel,
                symbols=index_notebook(full),
                cell_count=len(cells),
                code_cell_count=len(code_cells),
                has_outputs=has_outputs,
                headings=headings,
            )
        )
    return indexes
