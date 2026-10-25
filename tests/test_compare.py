"""Tests for the comparison engine: forward, reachability, reverse, numeric."""

from __future__ import annotations

import pytest

from paperaudit.compare.coverage import compute_coverage
from paperaudit.compare.forward import Candidate, apply_reachability_to_status
from paperaudit.compare.forward import compare_claim as _unused_compare_claim  # noqa: F401
from paperaudit.compare.numeric import (
    candidate_for,
    derive_tolerance,
    extract_paper_numbers,
    match_numeric,
    trace_claim_numbers,
)
from paperaudit.compare.reachability import Reachability
from paperaudit.models import (
    Claim,
    ClaimKind,
    CodeSymbol,
    Evidence,
    MatchStatus,
    RepoMap,
)

# --------------------------------------------------------------------------------------
# numeric: tolerance derivation
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "value", "tolerance", "is_pct"),
    [
        ("95.3", 95.3, 0.05, False),
        ("0.953", 0.953, 0.0005, False),
        ("95.3%", 0.953, 0.0005, True),
        ("0.9530", 0.953, 0.00005, False),
        ("32", 32.0, 0.5, False),
        ("3e-4", 0.0003, 0.00005, False),
    ],
)
def test_derive_tolerance(text: str, value: float, tolerance: float, is_pct: bool) -> None:
    spec = derive_tolerance(text)
    assert spec.value == pytest.approx(value)
    assert spec.tolerance == pytest.approx(tolerance)
    assert spec.is_percentage is is_pct


def test_derive_tolerance_doubles_for_approximate() -> None:
    exact = derive_tolerance("95")
    approx = derive_tolerance("≈95")
    assert approx.approximate is True
    assert approx.tolerance == pytest.approx(exact.tolerance * 2)


def test_derive_tolerance_marks_relational_as_unusable() -> None:
    spec = derive_tolerance(">95")
    assert spec.relational is True
    assert spec.usable is False


def test_derive_tolerance_handles_comma_thousands() -> None:
    spec = derive_tolerance("1,024")
    assert spec.value == pytest.approx(1024.0)


def test_derive_tolerance_unparsable() -> None:
    spec = derive_tolerance("no digits here")
    assert spec.value is None
    assert spec.usable is False


# --------------------------------------------------------------------------------------
# numeric: matching
# --------------------------------------------------------------------------------------


def test_match_numeric_finds_exact_value() -> None:
    candidates = [candidate_for(0.95318, "results/run.csv", 3, "accuracy")]
    result = match_numeric("95.3%", candidates)

    assert result.found is True
    assert result.scale_adjusted is False
    assert result.candidate is not None
    assert result.candidate.path == "results/run.csv"


def test_match_numeric_respects_tolerance_boundary() -> None:
    """A value outside the derived tolerance must not match."""
    candidates = [candidate_for(0.96, "results/run.csv")]
    result = match_numeric("95.3%", candidates)

    assert result.found is False
    assert result.note


def test_match_numeric_percentage_matches_fraction_directly() -> None:
    """A paper saying 95.3% matches a log storing 0.95318 without rescaling."""
    candidates = [candidate_for(0.95318, "logs/train.log", 10)]
    result = match_numeric("95.3%", candidates)

    assert result.found is True
    assert result.scale_adjusted is False
    assert result.delta == pytest.approx(0.00018, abs=1e-9)


def test_match_numeric_handles_scale_difference() -> None:
    """A paper writing a fraction matches a log that stores a percentage."""
    candidates = [candidate_for(95.318, "logs/train.log", 10)]
    result = match_numeric("0.953", candidates)

    assert result.found is True
    assert result.scale_adjusted is True
    assert result.note


def test_match_numeric_does_not_rescue_missing_value() -> None:
    """Tolerance widens the comparison, it never invents a match."""
    candidates = [candidate_for(0.5, "logs/train.log")]
    result = match_numeric("95.3%", candidates)

    assert result.found is False


def test_match_numeric_relational_is_not_checked() -> None:
    result = match_numeric(">95", [candidate_for(96.0, "logs/x.log")])

    assert result.found is False
    assert "relational" in result.note


def test_extract_paper_numbers() -> None:
    numbers = extract_paper_numbers("accuracy of 95.3% with batch size 32")
    assert "95.3%" in numbers
    assert "32" in numbers


def test_trace_claim_numbers_limits_output() -> None:
    candidates = [candidate_for(32.0, "config.yaml", 4)]
    results = trace_claim_numbers(
        "batch size 32, epochs 10, lr 0.1, seed 42, alpha 0.9",
        candidates,
        max_numbers_per_claim=2,
    )
    assert len(results) <= 2


# --------------------------------------------------------------------------------------
# reachability
# --------------------------------------------------------------------------------------


def test_defined_only_downgrades_verified_to_partial() -> None:
    status, note = apply_reachability_to_status("verified", Reachability.DEFINED_ONLY)
    assert status == "partial"
    assert "call path" in note


def test_unverifiable_reachability_downgrades_to_unverifiable() -> None:
    status, note = apply_reachability_to_status("verified", Reachability.UNVERIFIABLE)
    assert status == "unverifiable"
    assert note


def test_reachable_leaves_status_untouched() -> None:
    status, note = apply_reachability_to_status("verified", Reachability.REACHABLE)
    assert status == "verified"
    assert note == ""


def test_not_found_is_not_downgraded_by_reachability() -> None:
    status, _ = apply_reachability_to_status("not_found", Reachability.DEFINED_ONLY)
    assert status == "not_found"


# --------------------------------------------------------------------------------------
# coverage
# --------------------------------------------------------------------------------------


def _claim(status: MatchStatus | None, *, evidence: list[Evidence] | None = None) -> Claim:
    return Claim(
        id="C-001",
        kind=ClaimKind.PARAMETER,
        text="t",
        quote="q",
        page=1,
        status=status,
        evidence=evidence or [],
    )


def test_coverage_counts_statuses() -> None:
    claims = [
        _claim(MatchStatus.VERIFIED, evidence=[Evidence(kind="code", path="a.py", line_start=1)]),
        _claim(MatchStatus.NOT_FOUND, evidence=[Evidence(kind="absence", path="")]),
        _claim(
            MatchStatus.CONTRADICTED, evidence=[Evidence(kind="code", path="b.py", line_start=2)]
        ),
    ]

    coverage = compute_coverage(claims, [])

    assert coverage["claim_count"] == 3
    assert coverage["status_counts"]["verified"] == 1
    assert coverage["decided_count"] == 2
    assert coverage["evidence_chain_complete"] is True


def test_coverage_detects_incomplete_evidence_chain() -> None:
    """A not_found claim without an absence record breaks the chain."""
    claims = [_claim(MatchStatus.NOT_FOUND)]

    coverage = compute_coverage(claims, [])

    assert coverage["evidence_chain_complete"] is False


def test_coverage_detects_undecided_claim() -> None:
    claims = [_claim(None)]
    coverage = compute_coverage(claims, [])
    assert coverage["evidence_chain_complete"] is False


# --------------------------------------------------------------------------------------
# forward: candidate retrieval
# --------------------------------------------------------------------------------------


def test_candidate_to_evidence_keeps_locator() -> None:
    candidate = Candidate(
        path="train.py", line=10, snippet="batch_size = 32", via="symbol:batch_size"
    )
    evidence = candidate.to_evidence()
    assert evidence.path == "train.py"
    assert evidence.line_start == 10
    assert evidence.via == "symbol:batch_size"


def test_repo_map_category_lookup_defaults_to_other() -> None:
    repo_map = RepoMap()
    assert repo_map.category_of("unknown.txt").value == "other"


def test_code_symbol_parent_and_signature() -> None:
    symbol = CodeSymbol(
        name="train",
        kind="method",
        path="model.py",
        line=12,
        parent="Trainer",
        signature="def train(self, loader)",
    )
    assert symbol.parent == "Trainer"
    assert symbol.signature.startswith("def train")
