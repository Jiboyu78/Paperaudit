"""Stage 4a — assemble the audit result into a :class:`AuditReport`.

The builder is deliberately dumb: it takes the frozen artefacts of the
earlier stages, computes the descriptive coverage statistics and asks
:func:`paperaudit.report.grade.grade_report` for the grade.  It never
invents a conclusion of its own.
"""

from __future__ import annotations

from typing import Any

from paperaudit.models import (
    AuditReport,
    CheckFinding,
    Claim,
    ClaimKind,
    MatchStatus,
    NumericMatch,
    ReportMeta,
    Severity,
    Undocumented,
)
from paperaudit.report.grade import grade_report

__all__ = [
    "build_report",
    "claim_chain_complete",
    "compute_coverage",
    "evidence_chain_complete",
]


def claim_chain_complete(claim: Claim) -> bool:
    """Whether one claim carries a complete evidence chain.

    * A claim whose status is ``not_found`` must carry an explicit
      ``absence`` evidence — otherwise "we looked and did not find it" is
      indistinguishable from "we did not look".
    * Every other claim must carry at least one piece of evidence.
    """
    if claim.status == MatchStatus.NOT_FOUND:
        return any(evidence.kind == "absence" for evidence in claim.evidence)
    return len(claim.evidence) >= 1


def evidence_chain_complete(report: AuditReport) -> bool:
    """Whether *every* claim in ``report`` carries a complete evidence chain.

    This is an inviolable project invariant: no conclusion may be drawn
    without a traceable evidence chain.
    """
    return all(claim_chain_complete(claim) for claim in report.claims)


def _pct(part: int, whole: int) -> float:
    """Percentage of ``part`` in ``whole`` (0.0 when ``whole`` is empty)."""
    if whole <= 0:
        return 0.0
    return round(part * 100.0 / whole, 2)


def compute_coverage(report: AuditReport) -> dict[str, Any]:
    """Descriptive coverage statistics of ``report``.

    The dictionary contains the number of claims per :class:`MatchStatus` and
    per :class:`ClaimKind`, the percentage of claims that carry at least one
    piece of evidence, and the ratio of claims whose evidence chain is
    complete.
    """
    claims = report.claims
    total = len(claims)

    status_counts = {status.value: 0 for status in MatchStatus}
    kind_counts = {kind.value: 0 for kind in ClaimKind}
    with_evidence = 0
    total_evidence = 0
    complete_chains = 0

    for claim in claims:
        if claim.status is not None:
            status_counts[claim.status.value] += 1
        kind_counts[claim.kind.value] += 1
        total_evidence += len(claim.evidence)
        if claim.evidence:
            with_evidence += 1
        if claim_chain_complete(claim):
            complete_chains += 1

    checks_by_status = {"pass": 0, "warn": 0, "fail": 0, "unknown": 0}
    checks_by_severity = {severity.value: 0 for severity in Severity}
    for check in report.checks:
        checks_by_status[check.status] = checks_by_status.get(check.status, 0) + 1
        checks_by_severity[check.severity.value] += 1

    numeric_found = sum(1 for n in report.numeric if n.found)

    return {
        "total_claims": total,
        "status_counts": status_counts,
        "kind_counts": kind_counts,
        "total_evidence": total_evidence,
        "claims_with_evidence": with_evidence,
        "claims_with_evidence_pct": _pct(with_evidence, total),
        "evidence_chain_ratio": round(complete_chains / total, 4) if total else 0.0,
        "evidence_chain_complete": complete_chains == total,
        "not_found_ratio": round(status_counts[MatchStatus.NOT_FOUND.value] / total, 4)
        if total
        else 0.0,
        "undocumented_count": len(report.undocumented),
        "numeric_total": len(report.numeric),
        "numeric_found": numeric_found,
        "numeric_found_pct": _pct(numeric_found, len(report.numeric)),
        "checks_total": len(report.checks),
        "checks_by_status": checks_by_status,
        "checks_by_severity": checks_by_severity,
    }


def build_report(
    *,
    meta: ReportMeta,
    claims: list[Claim],
    undocumented: list[Undocumented],
    numeric: list[NumericMatch],
    checks: list[CheckFinding],
) -> AuditReport:
    """Assemble the final :class:`AuditReport`.

    The report's ``coverage`` block is computed from the inputs and the
    ``grade`` / ``grade_reason`` are taken from
    :func:`paperaudit.report.grade.grade_report`.
    """
    report = AuditReport(
        meta=meta,
        claims=list(claims),
        undocumented=list(undocumented),
        numeric=list(numeric),
        checks=list(checks),
    )
    report.coverage = compute_coverage(report)
    grade, reason = grade_report(report)
    report.grade = grade
    report.grade_reason = reason
    return report
