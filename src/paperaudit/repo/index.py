"""Inverted symbol index, caller search and dynamic-usage detection.

Stage 2 turns a paper's search keys into repository facts.  The three
questions answered here are:

* *Is there a symbol with this name?*  — :class:`SymbolIndex`, which also
  resolves spelling variants (``batch_size`` / ``batchSize`` / ``BATCH_SIZE``).
* *Who calls it?*  — :func:`find_callers`, a word-boundary scan over the
  source of every other symbol.
* *Can we be sure it is used statically?*  — :func:`has_dynamic_usage`, which
  looks for reflection and plugin registration.

:class:`TextIndex` is a lightweight inverted index over source *lines*; it is
used to retrieve the neighbourhood of a claim quickly.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from paperaudit.models import CodeSymbol, FileCategory

__all__ = [
    "SymbolIndex",
    "TextHit",
    "TextIndex",
    "build_alias_index",
    "build_text_index",
    "find_callers",
    "has_dynamic_usage",
    "normalize",
]

#: Markers that indicate the symbol may be reached through reflection.
DYNAMIC_MARKERS: tuple[str, ...] = (
    "getattr(",
    "importlib",
    "__import__",
    "globals()[",
    "eval(",
    "entry_points",
)

#: Decorator names that indicate a plugin / registry style registration.
REGISTRATION_DECORATORS: tuple[str, ...] = (
    "register",
    "plugin",
    "entry_point",
    "command",
    "hookimpl",
)

#: How far (in lines) a dynamic marker may be from a symbol and still count.
DYNAMIC_PROXIMITY_LINES = 1

_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+")

#: Extensions that are never indexed (binary payloads and notebooks).
NON_TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".ipynb",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".bmp",
        ".pdf",
        ".pt",
        ".pth",
        ".ckpt",
        ".bin",
        ".npy",
        ".npz",
        ".pkl",
        ".pickle",
        ".h5",
        ".hdf5",
        ".onnx",
        ".pb",
        ".safetensors",
        ".zip",
        ".tar",
        ".gz",
        ".whl",
        ".so",
        ".dylib",
        ".dll",
        ".exe",
        ".class",
        ".pyc",
    }
)


def normalize(name: str) -> str:
    """Normalise a symbol name for alias resolution.

    The name is lower-cased and every non-alphanumeric character is removed,
    so ``batch_size``, ``batchSize`` and ``BATCH SIZE`` all normalise to
    ``"batchsize"``.
    """
    return "".join(char for char in name.lower() if char.isalnum())


def build_alias_index(symbols: Iterable[CodeSymbol]) -> dict[str, list[CodeSymbol]]:
    """Build the normalised-name -> symbols index.

    Args:
        symbols: The symbols to index.

    Returns:
        A mapping from the normalised name to every symbol carrying it, in
        input order.  Insertion order is preserved so the result is stable.
    """
    index: dict[str, list[CodeSymbol]] = defaultdict(list)
    for symbol in symbols:
        key = normalize(symbol.name)
        if not key:
            continue
        index[key].append(symbol)
    return dict(index)


@dataclass(slots=True)
class SymbolIndex:
    """An inverted index over the symbols of a repository.

    Attributes:
        by_name: Exact symbol name -> symbols.
        by_path: File path -> symbols.
        aliases: Normalised name -> symbols (see :func:`normalize`).
    """

    by_name: dict[str, list[CodeSymbol]] = field(default_factory=dict)
    by_path: dict[str, list[CodeSymbol]] = field(default_factory=dict)
    aliases: dict[str, list[CodeSymbol]] = field(default_factory=dict)

    @classmethod
    def from_symbols(cls, symbols: Iterable[CodeSymbol]) -> SymbolIndex:
        """Build an index from *symbols*."""
        by_name: dict[str, list[CodeSymbol]] = defaultdict(list)
        by_path: dict[str, list[CodeSymbol]] = defaultdict(list)
        collected: list[CodeSymbol] = []
        for symbol in symbols:
            collected.append(symbol)
            by_name[symbol.name].append(symbol)
            by_path[symbol.path].append(symbol)
        return cls(
            by_name=dict(by_name),
            by_path=dict(by_path),
            aliases=build_alias_index(collected),
        )

    def lookup(self, key: str) -> list[CodeSymbol]:
        """Return the symbols matching *key*.

        The exact name match (if any) comes first, followed by every symbol
        that shares the *normalised* name, so ``batch_size`` also finds
        ``batchSize`` and ``BATCH_SIZE``.
        """
        exact = list(self.by_name.get(key, []))
        normalized = normalize(key)
        if not normalized:
            return exact
        aliased = list(self.aliases.get(normalized, []))
        seen: set[tuple[str, int, str]] = set()
        result: list[CodeSymbol] = []
        for symbol in [*exact, *aliased]:
            identity = (symbol.path, symbol.line, symbol.name)
            if identity in seen:
                continue
            seen.add(identity)
            result.append(symbol)
        return result

    def lookup_all(self, keys: Iterable[str]) -> list[CodeSymbol]:
        """Return every symbol matching any of *keys*, without duplicates.

        The result is sorted by ``(path, line, name)`` so that repeated calls
        return the same order.
        """
        found: dict[tuple[str, int, str], CodeSymbol] = {}
        for key in keys:
            for symbol in self.lookup(key):
                found[(symbol.path, symbol.line, symbol.name)] = symbol
        return [found[key] for key in sorted(found)]

    def in_file(self, path: str) -> list[CodeSymbol]:
        """Return the symbols defined in *path*."""
        return list(self.by_path.get(path, []))


@lru_cache(maxsize=512)
def _read_text_cached(repo_root: str, rel_path: str) -> str:
    """Read the file at *rel_path* below *repo_root* ("" when unreadable).

    The result is cached: an audit walks the same files again and again
    (once per candidate symbol), and the checkout does not change while the
    audit runs.
    """
    try:
        return (Path(repo_root) / rel_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _read_text(repo_root: str | Path, rel_path: str) -> str:
    """Read the file at *rel_path* below *repo_root* ("" when unreadable)."""
    return _read_text_cached(str(repo_root), rel_path)


def find_callers(symbol: CodeSymbol, index: SymbolIndex, repo_root: str) -> list[CodeSymbol]:
    """Return the symbols whose source mentions *symbol*'s name.

    The search is a word-boundary regular expression over the text spanned by
    every other symbol of the index.  The definition itself is excluded, so
    the result contains genuine call sites rather than the declaration.

    Args:
        symbol: The symbol that may be called.
        index: The index of the repository.
        repo_root: Root of the checkout (used to read the files).

    Returns:
        The calling symbols, sorted by ``(path, line, name)``.
    """
    if not symbol.name:
        return []
    pattern = re.compile(rf"(?<![\w$]){re.escape(symbol.name)}(?![\w$])")
    callers: list[tuple[str, int, str, CodeSymbol]] = []
    for path, symbols in index.by_path.items():
        text = _read_text(repo_root, path)
        if not text:
            continue
        lines = text.splitlines()
        hits: dict[int, list[str]] = {}
        for offset, line in enumerate(lines):
            matched = [match.group(0) for match in pattern.finditer(line)]
            if matched:
                hits[offset] = matched
        if not hits:
            continue
        for candidate in symbols:
            if candidate.path == symbol.path and candidate.line == symbol.line:
                continue
            if candidate.name == symbol.name:
                continue
            start = max(candidate.line - 1, 0)
            end = min(candidate.end_line or candidate.line, len(lines))
            found = False
            for offset in range(start, end):
                tokens = hits.get(offset)
                if tokens is None:
                    continue
                if offset == candidate.line - 1 and all(
                    token == candidate.name for token in tokens
                ):
                    # Only the candidate's own declaration, not a call.
                    continue
                found = True
                break
            if found:
                callers.append((candidate.path, candidate.line, candidate.name, candidate))
    callers.sort(key=lambda item: (item[0], item[1], item[2]))
    return [item[3] for item in callers]


def has_dynamic_usage(symbol: CodeSymbol, repo_root: str) -> bool:
    """Return ``True`` when *symbol* may be used through dynamic dispatch.

    The following are taken as evidence that a static call graph is
    incomplete:

    * a dynamic marker (``getattr(``, ``importlib``, ``__import__``,
      ``globals()[``, ``eval(``, ``entry_points``) inside the symbol's own
      span;
    * such a marker on the line immediately before or after the symbol
      (within :data:`DYNAMIC_PROXIMITY_LINES` lines) — the window is kept
      tight on purpose, a marker far away does not implicate this symbol;
    * a plugin/registry style decorator directly above the symbol.
    """
    text = _read_text(repo_root, symbol.path)
    if not text:
        return False
    lines = text.splitlines()
    start = max(symbol.line - 1, 0)
    end = min(symbol.end_line or symbol.line, len(lines))

    window_start = max(start - DYNAMIC_PROXIMITY_LINES, 0)
    window_end = min(end + DYNAMIC_PROXIMITY_LINES, len(lines))

    for offset in range(window_start, window_end):
        if any(marker in lines[offset] for marker in DYNAMIC_MARKERS):
            return True

    for offset in range(max(start - 10, 0), start):
        stripped = lines[offset].strip()
        if not stripped.startswith("@"):
            continue
        decorator = stripped.lstrip("@").split("(", 1)[0].strip()
        if any(token in decorator.lower() for token in REGISTRATION_DECORATORS):
            return True
    return False


@dataclass(frozen=True, slots=True)
class TextHit:
    """One line of source matching a keyword search.

    Attributes:
        path: Repository-relative path of the file.
        line: 1-based line number.
        text: The matching line.
        score: The score of the hit (higher is better).
    """

    path: str
    line: int
    text: str
    score: float


@dataclass(slots=True)
class TextIndex:
    """An inverted index over the lines of the source files.

    Attributes:
        postings: Token -> ``(path, line, text)`` triples.
        files: The files that were indexed, sorted.
    """

    postings: dict[str, list[tuple[str, int, str]]] = field(default_factory=dict)
    files: list[str] = field(default_factory=list)

    def search(self, keywords: str | Iterable[str], limit: int = 50) -> list[TextHit]:
        """Return the lines matching *keywords*, best match first.

        Args:
            keywords: One keyword or several.  Keywords are normalised with
                :func:`normalize`, so ``batch_size`` also matches ``batchSize``.
            limit: Maximum number of hits to return.

        Returns:
            The hits, sorted by descending score and then by ``(path, line)``.
        """
        if isinstance(keywords, str):
            terms = [keywords]
        else:
            terms = list(keywords)
        normalized = [normalize(term) for term in terms]
        normalized = [term for term in normalized if term]
        if not normalized:
            return []

        counts: dict[tuple[str, int], tuple[str, float]] = {}
        for term in normalized:
            for path, line, text in self.postings.get(term, []):
                key = (path, line)
                current = counts.get(key)
                score = current[1] + 1.0 if current is not None else 1.0
                counts[key] = (text, score)
        hits = [
            TextHit(path=path, line=line, text=text, score=score)
            for (path, line), (text, score) in counts.items()
        ]
        hits.sort(key=lambda hit: (-hit.score, hit.path, hit.line))
        return hits[:limit]


def build_text_index(
    repo_path: str | Path,
    files: dict[str, FileCategory] | list[str],
    *,
    max_file_bytes: int = 4_000_000,
    notes: list[str] | None = None,
) -> TextIndex:
    """Build an inverted index over the source lines of a repository.

    Args:
        repo_path: Root of the checkout.
        files: Either a mapping of path -> category or a plain list of paths.
        max_file_bytes: Files larger than this are skipped.
        notes: Optional list that receives non-fatal problems.

    Returns:
        The populated :class:`TextIndex`.
    """
    root = Path(repo_path).expanduser()
    problems = notes if notes is not None else []
    postings: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    indexed: list[str] = []

    paths = sorted(files)
    for rel in paths:
        if Path(rel).suffix.lower() in NON_TEXT_EXTENSIONS:
            continue
        full = root / rel
        try:
            size = full.stat().st_size
        except OSError as exc:
            problems.append(f"could not stat {rel}: {exc}")
            continue
        if size > max_file_bytes:
            problems.append(f"oversized file skipped for text index: {rel} ({size} bytes)")
            continue
        try:
            text = full.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            problems.append(f"could not read {rel}: {exc}")
            continue
        indexed.append(rel)
        for number, line in enumerate(text.splitlines(), start=1):
            tokens = {normalize(token) for token in _TOKEN_PATTERN.findall(line)}
            for token in tokens:
                if token:
                    postings[token].append((rel, number, line.strip()))

    return TextIndex(postings=dict(postings), files=indexed)
