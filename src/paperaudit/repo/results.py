"""Numeric values found in results, logs, configs and source code.

A paper claims "we achieve 94.2% accuracy".  Stage 2 has to be able to say
whether that number appears anywhere in the repository, and if so *where*.  This
module scans the artefacts that can contain numbers and reports them as
:class:`~paperaudit.models.NumericCandidate` objects.

Two different origins matter and are kept distinct:

``result_file``
    A number that was *produced* by a run (CSV cell, JSON field, text file).
``log``
    A number that was *logged* while running (``*.log``, ``*.out``).
``code_default``
    A number that was *chosen* by the author in the source code.
``config``
    A number that was *chosen* in a configuration file.
"""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path
from typing import Literal

from paperaudit.models import NumericCandidate

__all__ = [
    "NUMBER_PATTERN",
    "RESULT_EXTENSIONS",
    "extract_config_numbers",
    "extract_numbers",
    "find_result_files",
]

#: The provenance labels a numeric candidate can carry.
Origin = Literal["result_file", "log", "code_default", "config"]

#: Extensions that are scanned for numbers.
RESULT_EXTENSIONS: tuple[str, ...] = (".csv", ".log", ".json", ".jsonl", ".txt", ".out")

#: Extensions whose numbers are reported with the ``"log"`` origin.
LOG_EXTENSIONS: frozenset[str] = frozenset({".log", ".out"})

#: Regex matching integers, floats, percentages and scientific notation.
NUMBER_PATTERN = re.compile(r"(?<![\w.])[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?%?")

#: Extension -> language, used to classify the source files we scan.
_SOURCE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".js",
        ".ts",
        ".tsx",
        ".jsx",
        ".java",
        ".go",
        ".c",
        ".h",
        ".cpp",
        ".cc",
        ".hpp",
        ".rs",
        ".rb",
        ".sh",
        ".lua",
        ".scala",
        ".kt",
        ".swift",
        ".cs",
    }
)

#: Assignments of a numeric literal to a name (``BATCH_SIZE = 32``).
_ASSIGNMENT_PATTERN = re.compile(
    r"^\s*(?:export\s+)?(?:const|let|var|final|static|public|private)?\s*"
    r"([A-Za-z_][A-Za-z0-9_]*)\s*(?::\s*[\w<>\[\], .|]*)?=\s*"
    r"([-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?)\s*;?\s*$"
)

#: Python keyword arguments carrying a numeric default (``batch_size=32``).
_KEYWORD_DEFAULT_PATTERN = re.compile(
    r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?)"
)


def _origin_for(path: str) -> Origin:
    """Return the ``origin`` label for a scanned file."""
    extension = Path(path).suffix.lower()
    return "log" if extension in LOG_EXTENSIONS else "result_file"


def find_result_files(repo_path: str | Path) -> list[str]:
    """Return the repository-relative paths of every result-like file.

    Args:
        repo_path: Root of the checkout.

    Returns:
        The sorted paths of the files whose extension is in
        :data:`RESULT_EXTENSIONS`.
    """
    root = Path(repo_path).expanduser()
    found: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() in RESULT_EXTENSIONS:
            found.append(path.relative_to(root).as_posix())
    return sorted(found)


def _read_capped(path: Path, max_bytes: int) -> str:
    """Read at most *max_bytes* of *path* as text."""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            return handle.read(max_bytes)
    except OSError:
        return ""


def _numbers_in_text(text: str) -> list[tuple[float, int, str]]:
    """Return ``(value, line, token)`` for every number in *text*."""
    found: list[tuple[float, int, str]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        for match in NUMBER_PATTERN.finditer(line):
            token = match.group(0)
            try:
                value = float(token.rstrip("%"))
            except ValueError:
                continue
            found.append((value, number, token))
    return found


def _numbers_in_csv(text: str) -> list[tuple[float, int, str]]:
    """Return ``(value, line, context)`` for every numeric CSV cell."""
    found: list[tuple[float, int, str]] = []
    try:
        reader = csv.reader(io.StringIO(text))
        rows = list(reader)
    except csv.Error:
        return _numbers_in_text(text)
    if not rows:
        return []
    header = [cell.strip() for cell in rows[0]]
    for row_index, row in enumerate(rows[1:], start=2):
        for column_index, cell in enumerate(row):
            cell = cell.strip()
            if not cell:
                continue
            try:
                value = float(cell.rstrip("%"))
            except ValueError:
                continue
            label = header[column_index] if column_index < len(header) else f"column{column_index}"
            found.append((value, row_index, f"{label}={cell}"))
    return found


def _numbers_in_json(text: str, *, start_line: int = 1) -> list[tuple[float, int, str]]:
    """Return ``(value, line, json_path)`` for every numeric JSON leaf."""
    from paperaudit.repo._jsonpos import scan_json_leaves

    try:
        leaves = scan_json_leaves(text, start_line=start_line)
    except ValueError:
        return []
    found: list[tuple[float, int, str]] = []
    for leaf in leaves:
        if not leaf.is_number:
            continue
        try:
            value = float(leaf.value)
        except ValueError:
            continue
        found.append((value, leaf.line, leaf.path or "<root>"))
    return found


def extract_numbers(path: str | Path, max_bytes: int = 4_000_000) -> list[NumericCandidate]:
    """Extract every numeric value from a result-like file.

    Args:
        path: The file to scan.
        max_bytes: Maximum number of bytes to read.

    Returns:
        The numbers found.  The ``origin`` is ``"result_file"`` for result
        artefacts and ``"log"`` for ``*.log`` / ``*.out`` files.  The
        ``context`` holds the CSV column header or the JSON path.
    """
    file_path = Path(path)
    extension = file_path.suffix.lower()
    origin = _origin_for(str(file_path))
    text = _read_capped(file_path, max_bytes)
    if not text:
        return []

    candidates: list[NumericCandidate] = []
    if extension == ".csv":
        found = _numbers_in_csv(text)
    elif extension == ".json":
        found = _numbers_in_json(text)
    elif extension == ".jsonl":
        found = []
        for number, text_line in enumerate(text.splitlines(), start=1):
            found.extend(_numbers_in_json(text_line, start_line=number))
    else:
        found = _numbers_in_text(text)

    for value, line, context in found:
        candidates.append(
            NumericCandidate(
                value=value,
                path=str(file_path),
                line=line,
                context=context[:200],
                origin=origin,
            )
        )
    return candidates


def _numbers_in_yaml(text: str) -> list[tuple[float, int, str]]:
    """Return ``(value, line, key_path)`` for every numeric YAML leaf."""
    from paperaudit.repo.symbols import _yaml_keys

    found: list[tuple[float, int, str]] = []
    for key in _yaml_keys(text):
        try:
            value = float(key.value)
        except ValueError:
            continue
        context = f"{key.parent}.{key.name}" if key.parent else key.name
        found.append((value, key.line, context))
    return found


def _numbers_in_toml(text: str) -> list[tuple[float, int, str]]:
    """Return ``(value, line, key_path)`` for every numeric TOML leaf."""
    from paperaudit.repo.symbols import _toml_keys

    found: list[tuple[float, int, str]] = []
    for key in _toml_keys(text):
        try:
            value = float(key.value)
        except ValueError:
            continue
        context = f"{key.parent}.{key.name}" if key.parent else key.name
        found.append((value, key.line, context))
    return found


def _numbers_in_json_config(text: str) -> list[tuple[float, int, str]]:
    """Return ``(value, line, json_path)`` for every numeric JSON leaf."""
    return _numbers_in_json(text)


def extract_config_numbers(path: str | Path, max_bytes: int = 4_000_000) -> list[NumericCandidate]:
    """Extract the numeric values *chosen* by the author.

    Configuration files (YAML / TOML / JSON) yield numbers with the
    ``"config"`` origin; source files yield the numeric literals assigned to a
    name (a hyper-parameter default) with the ``"code_default"`` origin.

    Args:
        path: The file to scan.
        max_bytes: Maximum number of bytes to read.

    Returns:
        The numbers found, ordered by line number.
    """
    file_path = Path(path)
    extension = file_path.suffix.lower()
    text = _read_capped(file_path, max_bytes)
    if not text:
        return []

    candidates: list[NumericCandidate] = []
    origin: Origin
    if extension in (".yaml", ".yml"):
        found = _numbers_in_yaml(text)
        origin = "config"
    elif extension == ".toml":
        found = _numbers_in_toml(text)
        origin = "config"
    elif extension == ".json":
        found = _numbers_in_json_config(text)
        origin = "config"
    elif extension in _SOURCE_EXTENSIONS:
        found = []
        for number, source_line in enumerate(text.splitlines(), start=1):
            match = _ASSIGNMENT_PATTERN.match(source_line)
            if match is not None:
                found.append((float(match.group(2)), number, match.group(1)))
                continue
            for keyword in _KEYWORD_DEFAULT_PATTERN.finditer(source_line):
                found.append((float(keyword.group(2)), number, keyword.group(1)))
        origin = "code_default"
    else:
        return []

    for value, line, context in found:
        candidates.append(
            NumericCandidate(
                value=value,
                path=str(file_path),
                line=line,
                context=context[:200],
                origin=origin,
            )
        )
    return candidates
