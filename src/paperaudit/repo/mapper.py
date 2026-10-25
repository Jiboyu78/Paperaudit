"""Repository inventory — classification and map building.

The mapper answers two questions deterministically:

1. *What kind of file is this?*  :func:`classify_file` implements a fixed rule
   table (no heuristics, no model).
2. *What is in this repository?*  :func:`build_repo_map` walks the tree once
   and produces a :class:`~paperaudit.models.RepoMap` containing the file
   inventory, the extracted symbols, and enough statistics to reason about
   coverage.

Anything that cannot be handled — an unreadable file, a file that is too
large, a directory that cannot be listed — is recorded in
``RepoMap.notes`` instead of raising.  A partial map with honest notes is
more useful than a crash.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path

from paperaudit.models import FileCategory, RepoMap
from paperaudit.repo import symbols as _symbols
from paperaudit.repo.cloner import current_commit, git_remote

__all__ = [
    "FILE_CATEGORY_RULES",
    "LANGUAGE_BY_EXTENSION",
    "SKIP_DIRECTORIES",
    "build_repo_map",
    "classify_file",
    "detect_language",
    "is_source_file",
]


@dataclass(frozen=True, slots=True)
class FileRule:
    """One clause of the file-classification rule table.

    Attributes:
        category: The category the rule assigns.
        dir_names: Match when *any* path segment equals one of these names.
        filenames: Match when the file name equals one of these names.
        glob_patterns: Match when the file name matches one of these globs.
        extensions: Match when the file extension equals one of these.
    """

    category: FileCategory
    dir_names: tuple[str, ...] = ()
    filenames: tuple[str, ...] = ()
    glob_patterns: tuple[str, ...] = ()
    extensions: tuple[str, ...] = ()


#: Extension -> programming language, for files that hold *code*.
LANGUAGE_BY_EXTENSION: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".pyw": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".tsx": "tsx",
    ".java": "java",
    ".go": "go",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".hxx": "cpp",
    ".rs": "rust",
    ".rb": "ruby",
    ".php": "php",
    ".pl": "perl",
    ".lua": "lua",
    ".scala": "scala",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".swift": "swift",
    ".cs": "csharp",
    ".m": "objc",
    ".mm": "objc",
    ".jl": "julia",
    ".r": "r",
    ".f": "fortran",
    ".f90": "fortran",
    ".sql": "sql",
    ".sh": "bash",
    ".bash": "bash",
    ".zig": "zig",
    ".dart": "dart",
    ".ex": "elixir",
    ".exs": "elixir",
    ".hs": "haskell",
    ".ml": "ocaml",
    ".vim": "vim",
    ".tex": "latex",
}

#: Extension -> language name, for non-code artefacts (documentation, data).
DATA_LANGUAGE_BY_EXTENSION: dict[str, str] = {
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".json": "json",
    ".jsonl": "jsonl",
    ".md": "markdown",
    ".markdown": "markdown",
    ".rst": "rst",
    ".txt": "text",
    ".csv": "csv",
    ".tsv": "tsv",
    ".ipynb": "jupyter",
    ".html": "html",
    ".htm": "html",
    ".css": "css",
    ".xml": "xml",
    ".ini": "ini",
    ".cfg": "ini",
    ".log": "log",
    ".out": "text",
    ".png": "binary",
    ".jpg": "binary",
    ".jpeg": "binary",
    ".gif": "binary",
    ".pdf": "binary",
    ".pt": "binary",
    ".pth": "binary",
    ".ckpt": "binary",
    ".bin": "binary",
    ".npy": "binary",
    ".npz": "binary",
    ".pkl": "binary",
}

#: Directory-name rules, evaluated **before** file-name and extension rules.
DIRECTORY_RULES: tuple[FileRule, ...] = (
    FileRule(category=FileCategory.TEST, dir_names=("tests", "test", "testing")),
    FileRule(category=FileCategory.DATASET, dir_names=("data", "datasets", "dataset")),
    FileRule(category=FileCategory.CONFIG, dir_names=("config", "configs")),
    FileRule(category=FileCategory.RESULT, dir_names=("results", "result", "logs", "outputs")),
    FileRule(category=FileCategory.DOC, dir_names=("docs", "doc", "documentation")),
)

#: File-name rules, evaluated after directory rules.
NAME_RULES: tuple[FileRule, ...] = (
    FileRule(
        category=FileCategory.ENTRYPOINT,
        filenames=("main.py", "train.py", "Makefile", "makefile", "GNUmakefile"),
        glob_patterns=("run_*.py",),
    ),
    FileRule(
        category=FileCategory.TEST,
        glob_patterns=("test_*.py", "*_test.py", "test_*.js", "test_*.ts", "conftest.py"),
    ),
    FileRule(category=FileCategory.DATASET, glob_patterns=("*_dataset.py", "*_datasets.py")),
    FileRule(category=FileCategory.DOC, glob_patterns=("README*", "readme*", "CHANGELOG*")),
)

#: Extension rules, evaluated last.
EXTENSION_RULES: tuple[FileRule, ...] = (
    FileRule(category=FileCategory.ENTRYPOINT, extensions=(".sh", ".bash", ".zsh")),
    FileRule(category=FileCategory.CONFIG, extensions=(".yaml", ".yml", ".toml", ".json")),
    FileRule(category=FileCategory.RESULT, extensions=(".log", ".csv", ".jsonl")),
    FileRule(category=FileCategory.NOTEBOOK, extensions=(".ipynb",)),
    FileRule(category=FileCategory.DOC, extensions=(".md", ".markdown", ".rst")),
    FileRule(category=FileCategory.SOURCE, extensions=tuple(sorted(LANGUAGE_BY_EXTENSION))),
)

#: The complete, ordered rule table used by :func:`classify_file`.
FILE_CATEGORY_RULES: tuple[FileRule, ...] = DIRECTORY_RULES + NAME_RULES + EXTENSION_RULES


#: Directories that are never worth walking into.
SKIP_DIRECTORIES: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".idea",
        ".vscode",
        ".tox",
        ".nox",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".ipynb_checkpoints",
        "__pycache__",
        "node_modules",
        "bower_components",
        "vendor",
        "venv",
        ".venv",
        "env",
        ".env.d",
        "site-packages",
        "dist-info",
        "egg-info",
        ".eggs",
        "build",
        "dist",
        ".cache",
        ".DS_Store",
    }
)


def _extension(rel_path: str) -> str:
    """Return the lower-cased extension of *rel_path* (``""`` when absent)."""
    name = rel_path.rsplit("/", 1)[-1]
    dot = name.rfind(".")
    if dot <= 0:
        return ""
    return name[dot:].lower()


def _segments(rel_path: str) -> tuple[str, ...]:
    """Return the path segments of *rel_path* (the file name excluded)."""
    parts = rel_path.split("/")
    return tuple(parts[:-1])


def detect_language(rel_path: str) -> str:
    """Return the language of *rel_path*.

    Returns the programming language for source files (``"python"``,
    ``"java"``, ...) and the artefact language for data files (``"yaml"``,
    ``"csv"``, ...).  Unknown extensions yield ``"unknown"``.
    """
    ext = _extension(rel_path)
    if ext in LANGUAGE_BY_EXTENSION:
        return LANGUAGE_BY_EXTENSION[ext]
    if ext in DATA_LANGUAGE_BY_EXTENSION:
        return DATA_LANGUAGE_BY_EXTENSION[ext]
    return "unknown"


def is_source_file(rel_path: str) -> bool:
    """Return ``True`` when *rel_path* is a source-code file."""
    return _extension(rel_path) in LANGUAGE_BY_EXTENSION


def _matches(rule: FileRule, rel_path: str) -> bool:
    """Return ``True`` when *rule* matches *rel_path*."""
    name = rel_path.rsplit("/", 1)[-1]
    segments = _segments(rel_path)
    if rule.dir_names and any(seg in rule.dir_names for seg in segments):
        return True
    if rule.filenames and name in rule.filenames:
        return True
    if rule.glob_patterns and any(fnmatch(name, pattern) for pattern in rule.glob_patterns):
        return True
    return bool(rule.extensions) and _extension(rel_path) in rule.extensions


def classify_file(rel_path: str) -> FileCategory:
    """Classify *rel_path* (a POSIX-style path relative to the repo root).

    The rule table is applied in a fixed order: directory rules first (a file
    inside ``tests/`` is a test even when it is called ``main.py``), then
    file-name rules (``train.py``, ``run_*.py``, ``README*``), then extension
    rules.  The first match wins; anything unmatched is
    :attr:`~paperaudit.models.FileCategory.OTHER`.
    """
    normalized = rel_path.replace("\\", "/").strip("/")
    if not normalized:
        return FileCategory.OTHER
    for rule in FILE_CATEGORY_RULES:
        if _matches(rule, normalized):
            return rule.category
    return FileCategory.OTHER


@dataclass(slots=True)
class _WalkResult:
    """Internal accumulator for the repository walk."""

    files: dict[str, FileCategory] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    truncated: bool = False


def _walk(root: Path, *, max_files: int, max_file_bytes: int) -> _WalkResult:
    """Walk *root* and classify every file, recording problems in ``notes``."""
    result = _WalkResult()

    def on_error(exc: OSError) -> None:
        result.notes.append(f"could not list directory {exc.filename}: {exc}")

    for dirpath, dirnames, filenames in os.walk(root, topdown=True, onerror=on_error):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRECTORIES)
        for filename in sorted(filenames):
            full = Path(dirpath) / filename
            try:
                rel = full.relative_to(root).as_posix()
            except ValueError:  # pragma: no cover - defensive
                continue
            try:
                size = full.stat().st_size
            except OSError as exc:
                result.notes.append(f"unreadable file skipped: {rel} ({exc})")
                continue
            if size > max_file_bytes:
                result.notes.append(
                    f"oversized file skipped: {rel} ({size} bytes > {max_file_bytes} limit)"
                )
                continue
            if len(result.files) >= max_files:
                if not result.truncated:
                    result.truncated = True
                    result.notes.append(
                        f"file limit reached: only the first {max_files} files mapped"
                    )
                break
            result.files[rel] = classify_file(rel)
        if result.truncated:
            break
    return result


def _count_lines(root: Path, rel_paths: list[str], notes: list[str]) -> int:
    """Count the total number of lines in *rel_paths* (best effort)."""
    total = 0
    for rel in rel_paths:
        try:
            with (root / rel).open("r", encoding="utf-8", errors="replace") as handle:
                total += sum(1 for _ in handle)
        except OSError as exc:
            notes.append(f"could not count lines in {rel}: {exc}")
    return total


def build_repo_map(
    repo_path: str | Path,
    *,
    max_files: int = 20_000,
    max_file_bytes: int = 4_000_000,
) -> RepoMap:
    """Build a deterministic inventory of the repository at *repo_path*.

    Args:
        repo_path: Root of the checkout.
        max_files: Maximum number of files to record.
        max_file_bytes: Files larger than this are skipped (and noted).

    Returns:
        A :class:`~paperaudit.models.RepoMap`.  ``RepoMap.symbols`` holds the
        code symbols *and* the configuration keys, so that a paper's
        hyper-parameter is found even when it only appears in a YAML file.
        Unreadable or oversized files are listed in ``RepoMap.notes``; nothing
        raises.
    """
    root = Path(repo_path).expanduser()
    notes: list[str] = []
    if not root.is_dir():
        notes.append(f"repository path is not a directory: {root}")
        return RepoMap(notes=notes)

    walked = _walk(root, max_files=max_files, max_file_bytes=max_file_bytes)
    notes.extend(walked.notes)

    files = walked.files
    configs = sorted(p for p, c in files.items() if c is FileCategory.CONFIG)
    result_files = sorted(p for p, c in files.items() if c is FileCategory.RESULT)
    notebooks = sorted(p for p, c in files.items() if c is FileCategory.NOTEBOOK)
    datasets = sorted(p for p, c in files.items() if c is FileCategory.DATASET)
    entrypoints = sorted(p for p, c in files.items() if c is FileCategory.ENTRYPOINT)
    source_files = sorted(p for p in files if is_source_file(p))

    languages: dict[str, int] = {}
    for rel in source_files:
        language = detect_language(rel)
        languages[language] = languages.get(language, 0) + 1

    code_lines = _count_lines(root, source_files, notes)

    source_map = {rel: files[rel] for rel in source_files}
    found_symbols = _symbols.extract_symbols(root, source_map, notes=notes)
    found_symbols.extend(_symbols.extract_config_keys(root, configs, notes=notes))
    found_symbols.sort(key=lambda item: (item.path, item.line, item.name, item.kind))

    stats = {
        "file_count": len(files),
        "code_lines": code_lines,
        "config_count": len(configs),
        "result_file_count": len(result_files),
        "symbol_count": len(found_symbols),
    }

    return RepoMap(
        repo_url=_git_remote(root),
        commit=current_commit(root),
        files=files,
        symbols=found_symbols,
        configs=configs,
        result_files=result_files,
        notebooks=notebooks,
        datasets=datasets,
        entrypoints=entrypoints,
        languages=dict(sorted(languages.items())),
        stats=stats,
        notes=notes,
    )


def _git_remote(root: Path) -> str:
    """Return the ``origin`` remote URL of *root*, or ``""`` when unknown."""
    return git_remote(root)
