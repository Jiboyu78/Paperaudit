"""Reproducibility grading.

The grade describes **the state of the public materials** for one paper /
repository pair.  It is deliberately *not* a verdict about the paper's
quality or about the authors' intent.

The rules implemented here are fixed and evaluated in this order:

1. No claims at all -> :attr:`ReproGrade.UNDETERMINED`.
2. A falsifiable claim whose status is ``contradicted`` ->
   :attr:`ReproGrade.NOT_REPRODUCIBLE`.
3. More than 20 % of the claims have status ``not_found`` ->
   :attr:`ReproGrade.NOT_REPRODUCIBLE` (key implementation details are
   absent from the public materials).
4. A health check with severity ``high`` and status ``fail`` ->
   :attr:`ReproGrade.NOT_REPRODUCIBLE`.
5. Every check passes or is unknown, every claim is ``verified`` and the
   data is available -> :attr:`ReproGrade.REPRODUCIBLE`.
6. Otherwise -> :attr:`ReproGrade.CONDITIONALLY_REPRO`.

Every reason string is bilingual, factual and names the claims / checks that
caused the decision.  Reason strings are sanitised so that a forbidden term
can never leak in through an untrusted claim id.
"""

from __future__ import annotations

from paperaudit.models import (
    AuditReport,
    CheckFinding,
    Claim,
    MatchStatus,
    ReproGrade,
    Severity,
)
from paperaudit.report.language import sanitize_text

__all__ = [
    "GRADE_LABELS",
    "HEALTH_CHECK_QUADRANTS",
    "QUADRANT_LABELS",
    "SEVERITY_LABELS",
    "STATUS_LABELS",
    "check_quadrant",
    "data_available",
    "finding_quadrant",
    "grade_report",
]


GRADE_LABELS: dict[ReproGrade, tuple[str, str]] = {
    ReproGrade.REPRODUCIBLE: ("可复现", "Reproducible"),
    ReproGrade.CONDITIONALLY_REPRO: ("有条件可复现", "Conditionally reproducible"),
    ReproGrade.NOT_REPRODUCIBLE: ("基于公开材料不可复现", "Not reproducible from public materials"),
    ReproGrade.UNDETERMINED: ("无法判定", "Undetermined"),
}
"""Grade -> (Chinese label, English label)."""


STATUS_LABELS: dict[MatchStatus, tuple[str, str]] = {
    MatchStatus.VERIFIED: ("已核对", "Verified"),
    MatchStatus.PARTIAL: ("部分一致", "Partial"),
    MatchStatus.CONTRADICTED: ("与公开材料不一致", "Not consistent with public materials"),
    MatchStatus.NOT_FOUND: ("未在公开材料中找到", "Not found in the public materials"),
    MatchStatus.UNVERIFIABLE: ("无法静态判定", "Unverifiable"),
}
"""Match status -> (Chinese label, English label)."""


QUADRANT_LABELS: dict[str, tuple[str, str]] = {
    "data": ("数据可用性", "Data availability"),
    "seeds": ("随机种子", "Random seeds"),
    "evaluation": ("评测流程", "Evaluation"),
    "leakage": ("数据泄漏", "Data leakage"),
    "other": ("其他检查", "Other checks"),
}
"""Health-check quadrant -> (Chinese label, English label)."""


SEVERITY_LABELS: dict[str, str] = {
    "high": "高",
    "medium": "中",
    "low": "低",
    "info": "提示",
}
"""Severity value -> Chinese label."""


HEALTH_CHECK_QUADRANTS: tuple[str, ...] = ("data", "seeds", "evaluation", "leakage")
"""The four quadrants of the reproducibility health check."""


# --------------------------------------------------------------------------------------
# Health-check helpers
# --------------------------------------------------------------------------------------


def check_quadrant(name: str) -> str:
    """Map a health-check name onto one of the four quadrants.

    Returns ``"data"``, ``"seeds"``, ``"evaluation"``, ``"leakage"`` or
    ``"other"``.  The order of the tests matters: ``data_leakage`` belongs to
    the leakage quadrant, not to the data quadrant.
    """
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    if "leak" in key:
        return "leakage"
    if "seed" in key:
        return "seeds"
    if "eval" in key:
        return "evaluation"
    if "data" in key:
        return "data"
    return "other"


def finding_quadrant(finding: CheckFinding) -> str:
    """Quadrant of a concrete finding (falls back to the finding's title)."""
    quadrant = check_quadrant(finding.check)
    if quadrant != "other":
        return quadrant
    return check_quadrant(finding.title)


def data_available(report: AuditReport) -> bool:
    """Whether the public materials are known to contain the data.

    Data availability is only claimed when the health check says so: there
    must be at least one data-availability check, none of them may have
    failed, and at least one of them must have passed.  When the health check
    cannot decide (status ``unknown``) the data is *not* claimed to be
    available.
    """
    data_checks = [c for c in report.checks if finding_quadrant(c) == "data"]
    if not data_checks:
        return False
    if any(c.status == "fail" for c in data_checks):
        return False
    return any(c.status == "pass" for c in data_checks)


# --------------------------------------------------------------------------------------
# Grading
# --------------------------------------------------------------------------------------


def _ids(claims: list[Claim]) -> str:
    """Comma separated, sanitised list of claim ids."""
    return ", ".join(sanitize_text(c.id) for c in claims)


def _grade_reason(reason: str) -> str:
    """Guard the reason against forbidden terms.

    Claim ids come from an untrusted paper, so they are masked before they
    end up in the reason.
    """
    return sanitize_text(reason)


def grade_report(report: AuditReport) -> tuple[ReproGrade, str]:
    """Grade ``report`` and explain the decision.

    Returns a ``(grade, reason)`` pair.  The reason names the claims or the
    health checks that drove the decision and never contains a forbidden term.
    """
    claims = report.claims
    if not claims:
        return ReproGrade.UNDETERMINED, "没有可供判定的声明 / no claims to evaluate"

    # -- rule 2: a falsifiable claim contradicts the public materials -----------------
    contradicted = [c for c in claims if c.status == MatchStatus.CONTRADICTED and c.falsifiable]
    if contradicted:
        ids = _ids(contradicted)
        return ReproGrade.NOT_REPRODUCIBLE, _grade_reason(
            f"{len(contradicted)} 条声明与公开材料中的实现不一致（声明：{ids}） / "
            f"{len(contradicted)} claim(s) are not consistent with the implementation found "
            f"in the public materials (claims: {ids})",
        )

    total = len(claims)
    not_found = [c for c in claims if c.status == MatchStatus.NOT_FOUND]
    # Integer arithmetic: strictly more than 20 % (20 % itself does not trigger).
    if len(not_found) * 5 > total:
        ids = _ids(not_found)
        return ReproGrade.NOT_REPRODUCIBLE, _grade_reason(
            f"{len(not_found)}/{total} 条声明的关键实现细节未在公开材料中找到"
            f"（超过 20%，声明：{ids}） / key implementation details for {len(not_found)} of "
            f"{total} claims were not found in the public materials (more than 20 %; "
            f"claims: {ids})",
        )

    # -- rule 4: a high severity health check failed ---------------------------------
    high_fail = [c for c in report.checks if c.severity == Severity.HIGH and c.status == "fail"]
    if high_fail:
        names = ", ".join(
            sorted({sanitize_text(c.check or c.title or c.status) for c in high_fail})
        )
        return ReproGrade.NOT_REPRODUCIBLE, _grade_reason(
            f"健康检查存在 severity=high 的失败项（{names}）：公开材料缺少复现所需的关键条件 / "
            f"a health check with severity=high failed ({names}): the public materials lack a "
            f"condition required for reproduction",
        )

    # -- rule 5: everything verified, checks green, data available --------------------
    checks_green = all(c.status in ("pass", "unknown") for c in report.checks)
    all_verified = all(c.status == MatchStatus.VERIFIED for c in claims)
    if checks_green and all_verified and data_available(report):
        return ReproGrade.REPRODUCIBLE, _grade_reason(
            f"{total} 条声明均在公开材料中定位到一致的实现，健康检查通过且数据可用 / "
            f"all {total} claims were located in the public materials with a consistent "
            f"implementation, the health checks passed and the data is available",
        )

    # -- rule 6: everything else ------------------------------------------------------
    return ReproGrade.CONDITIONALLY_REPRO, _grade_reason(_conditional_reason(report))


def _conditional_reason(report: AuditReport) -> str:
    """Explain what is missing for a conditionally reproducible result."""
    claims = report.claims
    total = len(claims)

    grouped: dict[str, list[Claim]] = {}
    for claim in claims:
        if claim.status != MatchStatus.VERIFIED:
            key = claim.status.value if claim.status is not None else "unset"
            grouped.setdefault(key, []).append(claim)

    status_bits: list[str] = []
    for status in sorted(grouped):
        bucket = grouped[status]
        status_bits.append(f"{status}: {_ids(bucket)}")
    status_text = "; ".join(status_bits) if status_bits else "none"

    check_text = _open_check_summary(report)

    if data_available(report):
        data_text = "数据可用 / the data is available"
    else:
        data_text = "数据可用性未能确认 / the availability of the data could not be confirmed"

    unresolved = sum(len(v) for v in grouped.values())
    return (
        f"{total} 条声明中有 {unresolved} 条未在公开材料中完全定位"
        f"（{status_text}），健康检查未全部通过（{check_text}），{data_text} / "
        f"{unresolved} of {total} claims were not fully located in the public materials "
        f"({status_text}); the health checks did not all pass ({check_text}); {data_text}"
    )


def _open_check_summary(report: AuditReport) -> str:
    """Summarise the health checks that are not ``pass``.

    The same check can produce several findings (one per rule), so the names are
    de-duplicated and carry the status that was observed.
    """
    seen: dict[str, set[str]] = {}
    for check in report.checks:
        if check.status in ("pass", "unknown"):
            continue
        name = sanitize_text(check.check or check.title or check.status)
        seen.setdefault(name, set()).add(check.status)

    if not seen:
        return "none"

    parts = []
    for name in sorted(seen):
        statuses = "/".join(sorted(seen[name]))
        parts.append(f"{name} ({statuses})")
    return ", ".join(parts)
