"""Stage 4b — render the audit result as a single, self-contained HTML file.

The produced file is **offline**: all CSS and JavaScript are inlined, there is
no external request of any kind, and the file can be opened straight from
the filesystem (``file://``) without a server.

All content that originates from the paper or from the repository is
untrusted, so it is escaped by Jinja2's autoescaping and, before that, passed
through :func:`paperaudit.report.language.sanitize_text` so that the artefact
can never contain one of the forbidden terms.

The rendered output is linted once more before it is returned: if a forbidden
term ever reaches the output, :class:`ValueError` is raised rather than a
non-compliant report being shipped.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape

from paperaudit.models import AuditReport, Claim, Evidence, MatchStatus, ReproGrade
from paperaudit.report.grade import (
    GRADE_LABELS,
    HEALTH_CHECK_QUADRANTS,
    QUADRANT_LABELS,
    SEVERITY_LABELS,
    STATUS_LABELS,
    finding_quadrant,
)
from paperaudit.report.language import lint_report_text, sanitize_text

__all__ = ["render_html", "write_html"]


TEMPLATE_DIR: Path = Path(__file__).resolve().parent / "templates"
TEMPLATE_NAME: str = "report.html.j2"


@lru_cache(maxsize=1)
def _environment() -> Environment:
    """The Jinja2 environment used for the HTML template."""
    return Environment(
        loader=FileSystemLoader(str(TEMPLATE_DIR)),
        autoescape=select_autoescape(default=True, default_for_string=True),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )


def _safe(value: str) -> str:
    """Mask forbidden terms inside untrusted text."""
    return sanitize_text(value)


def _grade_tone(grade: ReproGrade) -> str:
    """CSS tone class of a grade."""
    return {
        ReproGrade.REPRODUCIBLE: "tone-ok",
        ReproGrade.CONDITIONALLY_REPRO: "tone-warn",
        ReproGrade.NOT_REPRODUCIBLE: "tone-bad",
        ReproGrade.UNDETERMINED: "tone-unknown",
    }[grade]


def _section_of(claim: Claim) -> str:
    """The paper section a claim was extracted from."""
    raw = claim.locator.get("section", "") if claim.locator else ""
    section = str(raw).strip() if raw is not None else ""
    return section or "未标注章节 / Unlabelled section"


def _evidence_payload(evidence: Evidence) -> dict[str, Any]:
    """JSON-serialisable view of one piece of evidence."""
    return {
        "kind": evidence.kind,
        "path": _safe(evidence.path),
        "location": _safe(evidence.location),
        "line_start": evidence.line_start,
        "line_end": evidence.line_end,
        "snippet": _safe(evidence.snippet),
        "via": _safe(evidence.via),
        "note": _safe(evidence.note),
    }


def _claim_payload(claim: Claim, section: str) -> dict[str, Any]:
    """JSON-serialisable view of one claim (used by the embedded JavaScript)."""
    status = claim.status.value if claim.status is not None else None
    zh, en = STATUS_LABELS[claim.status] if claim.status is not None else ("未判定", "Undetermined")
    return {
        "id": _safe(claim.id),
        "kind": claim.kind.value,
        "status": status or "unset",
        "status_label_zh": zh,
        "status_label_en": en,
        "text": _safe(claim.text),
        "quote": _safe(claim.quote),
        "page": claim.page,
        "section": section,
        "confidence": claim.confidence,
        "reachability": claim.reachability.value if claim.reachability is not None else None,
        "reasoning": _safe(claim.reasoning),
        "falsifiable": claim.falsifiable,
        "evidence": [_evidence_payload(evidence) for evidence in claim.evidence],
    }


def _group_claims(report: AuditReport) -> list[dict[str, Any]]:
    """Group the claims by paper section, keeping the order of appearance."""
    groups: list[dict[str, Any]] = []
    index: dict[str, dict[str, Any]] = {}
    for claim in report.claims:
        section = _section_of(claim)
        if section not in index:
            group = {"section": section, "claims": []}
            index[section] = group
            groups.append(group)
        index[section]["claims"].append(_claim_payload(claim, section))
    return groups


def _undocumented_rows(report: AuditReport) -> list[dict[str, Any]]:
    """Reverse-scan results, most important first."""
    rows: list[dict[str, Any]] = []
    for item in sorted(
        report.undocumented, key=lambda u: (-int(u.importance), u.path, int(u.line))
    ):
        symbol = item.symbol.name if item.symbol is not None else ""
        rows.append(
            {
                "symbol": _safe(symbol),
                "path": _safe(item.path),
                "line": item.line,
                "location": _safe(f"{item.path}:{item.line}" if item.line else item.path),
                "importance": item.importance,
                "description": _safe(item.description),
                "reason": _safe(item.reason),
                "evidence": [_safe(e.location) for e in item.evidence],
            }
        )
    return rows


def _numeric_rows(report: AuditReport) -> list[dict[str, Any]]:
    """Numeric trace table rows."""
    rows: list[dict[str, Any]] = []
    for item in report.numeric:
        candidate = item.candidate
        source = ""
        if candidate is not None:
            source = f"{candidate.path}:{candidate.line}" if candidate.line else candidate.path
        rows.append(
            {
                "paper_value": _safe(item.paper_value),
                "value": item.value,
                "found": item.found,
                "source": _safe(source),
                "delta": item.delta,
                "tolerance": item.tolerance,
                "scale_adjusted": item.scale_adjusted,
                "note": _safe(item.note),
            }
        )
    return rows


def _check_rows(report: AuditReport) -> list[dict[str, Any]]:
    """Health-check findings with their quadrant."""
    rows: list[dict[str, Any]] = []
    for check in report.checks:
        rows.append(
            {
                "check": _safe(check.check),
                "quadrant": finding_quadrant(check),
                "severity": check.severity.value,
                "severity_label": SEVERITY_LABELS.get(check.severity.value, check.severity.value),
                "status": check.status,
                "title": _safe(check.title),
                "detail": _safe(check.detail),
                "evidence": [_safe(e.location) for e in check.evidence],
            }
        )
    return rows


def _build_context(report: AuditReport) -> dict[str, Any]:
    """Assemble the template context."""
    meta = report.meta
    grade_zh, grade_en = GRADE_LABELS[report.grade]
    status_counts = report.status_counts()
    total = len(report.claims)

    stats: list[dict[str, Any]] = [
        {"label": "声明总数 / Total claims", "value": str(total), "tone": "tone-plain"}
    ]
    for status in MatchStatus:
        stats.append(
            {
                "label": f"{STATUS_LABELS[status][0]} / {STATUS_LABELS[status][1]}",
                "value": str(status_counts.get(status.value, 0)),
                "tone": f"tone-{status.value}",
            }
        )

    coverage = report.coverage
    checks_rows = _check_rows(report)
    quadrants: list[dict[str, Any]] = []
    for quadrant in HEALTH_CHECK_QUADRANTS:
        quadrants.append(
            {
                "key": quadrant,
                "label": QUADRANT_LABELS[quadrant][0],
                "label_en": QUADRANT_LABELS[quadrant][1],
                "findings": [row for row in checks_rows if row["quadrant"] == quadrant],
            }
        )
    other_findings = [row for row in checks_rows if row["quadrant"] == "other"]
    if other_findings:
        quadrants.append(
            {
                "key": "other",
                "label": QUADRANT_LABELS["other"][0],
                "label_en": QUADRANT_LABELS["other"][1],
                "findings": other_findings,
            }
        )

    llm_calls = [
        {
            "purpose": _safe(call.purpose),
            "model": _safe(call.model),
            "prompt_version": _safe(call.prompt_version),
            "input_sha256": _safe(call.input_sha256),
            "output_sha256": _safe(call.output_sha256),
            "prompt_tokens": call.prompt_tokens,
            "completion_tokens": call.completion_tokens,
            "temperature": call.temperature,
            "seed": call.seed,
            "endpoint": _safe(call.endpoint),
        }
        for call in meta.llm_calls
    ]

    groups = _group_claims(report)
    payload = {"claims": [claim for group in groups for claim in group["claims"]]}

    return {
        "title": _safe(meta.paper_title) or "PaperAudit 报告 / PaperAudit Report",
        "paper_title": _safe(meta.paper_title),
        "meta": {
            "tool_version": _safe(meta.tool_version),
            "paper_title": _safe(meta.paper_title),
            "repo_url": _safe(meta.repo_url),
            "repo_commit": _safe(meta.repo_commit),
            "claims_signature": _safe(meta.claims_signature),
            "paper_sha256": _safe(meta.paper_sha256),
            "paper_path": _safe(meta.paper_path),
            "duration_seconds": meta.duration_seconds,
            "started_at": _safe(meta.started_at),
            "finished_at": _safe(meta.finished_at),
            "llm_available": meta.llm_available,
            "extractor_version": _safe(meta.extractor_version),
            "notes": [_safe(note) for note in meta.notes],
        },
        "grade": {
            "value": report.grade.value,
            "zh": grade_zh,
            "en": grade_en,
            "reason": _safe(report.grade_reason),
            "tone": _grade_tone(report.grade),
        },
        "stats": stats,
        "status_counts": status_counts,
        "total_claims": total,
        "groups": groups,
        "payload": payload,
        "coverage": coverage,
        "undocumented": _undocumented_rows(report),
        "numeric": _numeric_rows(report),
        "quadrants": quadrants,
        "appendix_claims": [
            {
                "id": _safe(claim.id),
                "kind": claim.kind.value,
                "page": claim.page,
                "section": _section_of(claim),
                "status": claim.status.value if claim.status is not None else "unset",
                "confidence": claim.confidence,
                "falsifiable": claim.falsifiable,
                "quote": _safe(claim.quote),
                "text": _safe(claim.text),
                "evidence": [_safe(e.location) for e in claim.evidence],
            }
            for claim in report.claims
        ],
        "llm_calls": llm_calls,
        "llm_available": meta.llm_available,
        "claims_signature": _safe(meta.claims_signature),
    }


def render_html(report: AuditReport) -> str:
    """Render ``report`` as one self-contained, offline HTML document.

    Raises :class:`ValueError` when the rendered document contains one of the
    forbidden terms — that must never happen, and it is checked here rather
    than trusted.
    """
    template = _environment().get_template(TEMPLATE_NAME)
    document = template.render(**_build_context(report))
    found = lint_report_text(document)
    if found:
        raise ValueError("rendered HTML report contains forbidden term(s): " + ", ".join(found))
    return document


def write_html(report: AuditReport, path: str | Path) -> Path:
    """Render ``report`` and write it to ``path`` (UTF-8)."""
    target = Path(path)
    if target.parent and not target.parent.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_html(report), encoding="utf-8")
    return target
