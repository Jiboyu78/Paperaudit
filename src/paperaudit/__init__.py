"""PaperAudit — audit the alignment between a paper's claims and its code.

The public surface is intentionally small::

    from paperaudit import AuditConfig, LLMClient, run_audit

See :mod:`paperaudit.pipeline` for the four-stage flow and
:mod:`paperaudit.models` for the data contract.
"""

from __future__ import annotations

__version__ = "0.2.0"

from paperaudit.config import AuditConfig, LLMConfig, load_config
from paperaudit.llm.client import LLMClient, LLMError, LLMUnavailable
from paperaudit.models import (
    AuditReport,
    CheckFinding,
    Claim,
    ClaimKind,
    CodeSymbol,
    Evidence,
    FileCategory,
    FrozenClaims,
    MatchStatus,
    NumericMatch,
    Reachability,
    RepoMap,
    ReproGrade,
    Severity,
)
from paperaudit.report import (
    build_report,
    grade_report,
    lint_report_text,
    render_html,
    render_json,
    render_markdown,
)

__all__ = [
    "AuditConfig",
    "AuditReport",
    "CheckFinding",
    "Claim",
    "ClaimKind",
    "CodeSymbol",
    "Evidence",
    "FileCategory",
    "FrozenClaims",
    "LLMClient",
    "LLMConfig",
    "LLMError",
    "LLMUnavailable",
    "MatchStatus",
    "NumericMatch",
    "Reachability",
    "RepoMap",
    "ReproGrade",
    "Severity",
    "__version__",
    "build_report",
    "grade_report",
    "lint_report_text",
    "load_config",
    "render_html",
    "render_json",
    "render_markdown",
]


def __getattr__(name: str) -> object:
    """Lazy imports for the heavy pipeline entry points."""
    if name == "run_audit":
        from paperaudit.pipeline import run_audit

        return run_audit
    if name in {"run_stage1", "run_stage2", "run_stage3", "run_stage4"}:
        from paperaudit import pipeline

        return getattr(pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
