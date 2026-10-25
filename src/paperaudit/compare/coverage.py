"""Coverage statistics for the audit.

Summarises how much of the paper the audit was actually able to check, and how
much of the repository the paper describes. Both directions matter: a low
forward coverage means the audit could not confirm the paper, and a high
reverse coverage means the paper describes the repository well.
"""

from __future__ import annotations

from paperaudit.models import Claim, MatchStatus, Undocumented


def compute_coverage(
    claims: list[Claim],
    undocumented: list[Undocumented],
) -> dict[str, object]:
    """Compute the coverage summary of an audit."""
    total = len(claims)
    counts = {status.value: 0 for status in MatchStatus}
    for claim in claims:
        if claim.status is not None:
            counts[claim.status.value] += 1

    decided = sum(
        counts[s.value]
        for s in (MatchStatus.VERIFIED, MatchStatus.PARTIAL, MatchStatus.CONTRADICTED)
    )
    unverifiable = counts[MatchStatus.UNVERIFIABLE.value]
    not_found = counts[MatchStatus.NOT_FOUND.value]

    with_evidence = sum(1 for c in claims if c.evidence)
    absence_marked = sum(1 for c in claims if any(e.kind == "absence" for e in c.evidence))

    kind_counts: dict[str, int] = {}
    for claim in claims:
        kind_counts[claim.kind.value] = kind_counts.get(claim.kind.value, 0) + 1

    return {
        "claim_count": total,
        "status_counts": counts,
        "kind_counts": kind_counts,
        "decided_count": decided,
        "decided_ratio": round(decided / total, 4) if total else 0.0,
        "unverifiable_count": unverifiable,
        "not_found_count": not_found,
        "claims_with_evidence": with_evidence,
        "claims_with_evidence_ratio": round(with_evidence / total, 4) if total else 0.0,
        "absence_marked_count": absence_marked,
        "evidence_chain_complete": _chain_complete(claims),
        "undocumented_count": len(undocumented),
        "high_importance_undocumented": sum(1 for u in undocumented if u.importance >= 3),
    }


def _chain_complete(claims: list[Claim]) -> bool:
    """True iff every claim carries an explicit evidence chain.

    A claim that was decided must cite evidence; a claim that was not found
    must carry an explicit ``absence`` record so that "we looked" and "we did
    not look" stay distinguishable.
    """
    for claim in claims:
        if claim.status is None:
            return False
        if claim.status is MatchStatus.NOT_FOUND:
            if not any(e.kind == "absence" for e in claim.evidence):
                return False
        elif not claim.evidence:
            return False
    return True


def summarize_text(coverage: dict[str, object]) -> str:
    """One-line human summary of the coverage numbers."""
    total = coverage.get("claim_count", 0)
    decided = coverage.get("decided_count", 0)
    ratio = coverage.get("decided_ratio", 0.0)
    return (
        f"{decided}/{total} claims decided ({ratio:.0%}); "
        f"{coverage.get('not_found_count', 0)} not found, "
        f"{coverage.get('unverifiable_count', 0)} unverifiable; "
        f"{coverage.get('undocumented_count', 0)} undocumented implementations"
    )
