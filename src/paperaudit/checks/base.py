"""Shared helpers for the reproducibility health checks.

Every check follows the same contract:

* it is **deterministic** (no LLM);
* it reports ``unknown`` when the available material does not settle the
  question, rather than guessing;
* a failing check always carries the evidence that proves it;
* findings describe the *state of the public materials*, never the intent of
  the authors.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from pathlib import Path

from paperaudit.models import CheckFinding, Evidence, RepoMap, Severity

SOURCE_SUFFIXES = (".py", ".ipynb", ".sh", ".yaml", ".yml", ".toml", ".json", ".cfg", ".ini")


def read_text(repo_root: str, rel_path: str, *, max_bytes: int = 2_000_000) -> str:
    """Read a repository file, tolerating encoding problems and size limits."""
    path = Path(repo_root) / rel_path
    try:
        if path.stat().st_size > max_bytes:
            return ""
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def iter_source_files(repo: RepoMap, repo_root: str) -> Iterator[tuple[str, str]]:
    """Yield ``(relative_path, text)`` for every source-like file in the repo."""
    for rel_path in sorted(repo.files):
        if not rel_path.endswith(SOURCE_SUFFIXES):
            continue
        text = read_text(repo_root, rel_path)
        if text:
            yield rel_path, text


def iter_lines(repo: RepoMap, repo_root: str) -> Iterator[tuple[str, int, str]]:
    """Yield ``(relative_path, line_number, line)`` for every source line."""
    for rel_path, text in iter_source_files(repo, repo_root):
        for number, line in enumerate(text.splitlines(), start=1):
            yield rel_path, number, line


def code_evidence(rel_path: str, line: int, snippet: str, note: str = "") -> Evidence:
    """Build a ``code``-kind evidence record."""
    return Evidence(
        kind="code",
        path=rel_path,
        line_start=line,
        snippet=snippet.strip()[:500],
        via="health-check",
        note=note,
    )


def finding(
    check: str,
    status: str,
    severity: Severity,
    title: str,
    detail: str = "",
    evidence: list[Evidence] | None = None,
) -> CheckFinding:
    """Build a check finding."""
    return CheckFinding(
        check=check,
        severity=severity,
        status=status,
        title=title,
        detail=detail,
        evidence=evidence or [],
    )


def any_pattern(
    lines: Iterable[tuple[str, int, str]],
    pattern: re.Pattern[str],
) -> tuple[str, int, str] | None:
    """First line matching ``pattern``, or ``None``."""
    for rel_path, number, line in lines:
        if pattern.search(line):
            return rel_path, number, line
    return None


def count_pattern(lines: Iterable[tuple[str, int, str]], pattern: re.Pattern[str]) -> int:
    """How many lines match ``pattern``."""
    return sum(1 for _, _, line in lines if pattern.search(line))


def collect_pattern(
    lines: Iterable[tuple[str, int, str]],
    pattern: re.Pattern[str],
    *,
    limit: int = 10,
) -> list[Evidence]:
    """Evidence records for up to ``limit`` matching lines."""
    out: list[Evidence] = []
    for rel_path, number, line in lines:
        if pattern.search(line):
            out.append(code_evidence(rel_path, number, line))
            if len(out) >= limit:
                break
    return out
