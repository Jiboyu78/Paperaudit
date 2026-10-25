"""Reachability verification — "is it defined, or is it actually used?".

This is the check that separates PaperAudit from tools that treat *any*
definition as evidence of implementation. A config key that exists in a YAML
file but is never read by the training script does not implement the paper's
claim.

Three outcomes are possible:

``reachable``
    A call chain from an entrypoint reaches the symbol.
``defined_only``
    The symbol is defined but nothing calls it, and no dynamic usage was found.
``unverifiable``
    The symbol may be used through a mechanism static analysis cannot follow
    (reflection, plugin registration, a registry populated at runtime).
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

from paperaudit.models import CodeSymbol, Reachability, RepoMap
from paperaudit.repo.index import SymbolIndex, find_callers

# Signals that a symbol may be dispatched dynamically.
_DYNAMIC_MARKERS = (
    "getattr(",
    "setattr(",
    "__import__(",
    "importlib",
    "globals()[",
    "locals()[",
    "eval(",
    "exec(",
    "entry_points",
    "importlib.metadata",
    "plugin",
    "registry",
    "register(",
    "__subclasses__",
    "yaml.load(",
)


def verify_reachability(
    symbol: CodeSymbol,
    repo: RepoMap,
    index: SymbolIndex,
    repo_root: str,
) -> Reachability:
    """Classify how the symbol is used."""
    callers = _find_callers(symbol, index, repo_root)

    if not callers:
        if _has_dynamic_usage(symbol, repo_root):
            return Reachability.UNVERIFIABLE
        return Reachability.DEFINED_ONLY

    for caller in callers:
        if reaches_entrypoint(caller, repo, index, repo_root):
            return Reachability.REACHABLE

    return Reachability.DEFINED_ONLY


def reaches_entrypoint(
    symbol: CodeSymbol,
    repo: RepoMap,
    index: SymbolIndex,
    repo_root: str,
    *,
    max_depth: int = 12,
) -> bool:
    """Whether a call chain from ``symbol`` reaches a repository entrypoint."""
    entrypoints = set(repo.entrypoints)
    if symbol.path in entrypoints:
        return True

    seen: set[tuple[str, str]] = set()
    queue: deque[tuple[CodeSymbol, int]] = deque([(symbol, 0)])

    while queue:
        current, depth = queue.popleft()
        if depth > max_depth:
            continue
        key = (current.path, current.name)
        if key in seen:
            continue
        seen.add(key)

        if current.path in entrypoints:
            return True

        for caller in _find_callers(current, index, repo_root):
            if caller.path in entrypoints:
                return True
            queue.append((caller, depth + 1))

    return False


def _find_callers(symbol: CodeSymbol, index: SymbolIndex, repo_root: str) -> list[CodeSymbol]:
    """Locate symbols that reference ``symbol``."""
    try:
        return list(find_callers(symbol, index, repo_root))
    except Exception:
        return []


def _has_dynamic_usage(symbol: CodeSymbol, repo_root: str) -> bool:
    """Look for dynamic-dispatch signals near the symbol."""
    path = Path(repo_root) / symbol.path
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    except OSError:
        return False

    start = max(0, symbol.line - 1)
    end = min(len(lines), symbol.line + 20)
    window = "".join(lines[start:end]).lower()
    return any(marker in window for marker in _DYNAMIC_MARKERS)


def apply_reachability_to_status(
    status: str,
    reachability: Reachability | None,
) -> tuple[str, str]:
    """Downgrade a status when the implementation turns out to be unused.

    Returns ``(status, note)``. A definition that is never called is not
    evidence that the paper's claim is implemented, so ``verified`` becomes
    ``partial``. A dynamic call site cannot be judged, so the status becomes
    ``unverifiable`` rather than being trusted.

    ``reachability`` is ``None`` when the evidence does not point at a code
    symbol at all — a number found in a results file, for instance. In that
    case the question "is it called?" does not arise, and the status must not
    be downgraded.
    """
    if reachability is None:
        return status, ""
    if reachability is Reachability.DEFINED_ONLY and status == "verified":
        return (
            "partial",
            "找到定义但未发现调用路径 / definition found but no call path was detected",
        )
    if reachability is Reachability.UNVERIFIABLE and status in {"verified", "partial"}:
        return (
            "unverifiable",
            "动态调用，无法静态验证可达性 / dynamic dispatch, reachability not decidable",
        )
    return status, ""
