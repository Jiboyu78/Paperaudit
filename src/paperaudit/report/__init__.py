"""Stage 4 — turn the audit result into the user-facing report.

The report is PaperAudit's product: it carries the evidence chain (claim <->
evidence) that every earlier stage produced, and it describes **the state of
the public materials** only.

Three artefacts are produced:

* :func:`render_html` — a single, self-contained, offline HTML document.
* :func:`render_markdown` — a compact Markdown summary.
* :func:`render_json` — the raw, machine-readable dump.

The wording of the human-readable artefacts is restricted by
:mod:`paperaudit.report.language`; every renderer lints its own output and
raises :class:`ValueError` when a forbidden term is found.
"""

from __future__ import annotations

from paperaudit.report.builder import (
    build_report,
    claim_chain_complete,
    compute_coverage,
    evidence_chain_complete,
)
from paperaudit.report.grade import GRADE_LABELS, grade_report
from paperaudit.report.html import render_html, write_html
from paperaudit.report.json_report import render_json, write_json
from paperaudit.report.language import (
    FORBIDDEN_TERMS,
    lint_report_text,
    scan_forbidden_terms,
)
from paperaudit.report.markdown import render_markdown, write_markdown

__all__ = [
    "FORBIDDEN_TERMS",
    "GRADE_LABELS",
    "build_report",
    "claim_chain_complete",
    "compute_coverage",
    "evidence_chain_complete",
    "grade_report",
    "lint_report_text",
    "render_html",
    "render_json",
    "render_markdown",
    "scan_forbidden_terms",
    "write_html",
    "write_json",
    "write_markdown",
]
