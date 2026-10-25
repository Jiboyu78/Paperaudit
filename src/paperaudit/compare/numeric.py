"""Numeric tracing: paper numbers -> repository artefacts.

Purely deterministic — no LLM is involved in deciding whether a number was
found. The tolerance is *derived from the paper's own precision* rather than
being a hard-coded constant, because a paper that writes ``95.3`` cannot be
held to ``95.30000``.

The tolerance never widens a conclusion. It only decides whether a candidate
value counts as the same number; when nothing matches, the result is
``not_found``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from paperaudit.models import (
    NumericCandidate,
    NumericCandidateOrigin,
    NumericMatch,
    ToleranceSpec,
)

_APPROX_CHARS = "≈~∼"
_RELATIONAL_RE = re.compile(r"(>=|<=|>|<|≥|≤|至少|至多|不超过|不少于)")
_NUMBER_RE = re.compile(
    r"(?<![\w.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*(%|percent|pct)?",
)

# Scale factors tried when a paper reports a fraction but the artefact stores a
# percentage (or vice versa).
SCALE_FACTORS: tuple[float, ...] = (0.01, 100.0)


def derive_tolerance(paper_str: str) -> ToleranceSpec:
    """Derive the value and the tolerance a paper number can support.

    Examples::

        "95.3"   -> value 95.3,  tolerance 0.05
        "0.953"  -> value 0.953, tolerance 0.0005
        "95.3%"  -> value 0.953, tolerance 0.0005
        "0.9530" -> value 0.953, tolerance 0.00005
        "~95"    -> value 95,    tolerance 1.0   (approximate -> 2x)
        ">95"    -> relational, no equality judgement
    """
    raw = (paper_str or "").strip()
    spec = ToleranceSpec(raw=raw)

    if not raw:
        return spec

    approx = any(ch in raw for ch in _APPROX_CHARS) or bool(
        re.search(r"\b(about|approximately|around|roughly|approx)\b", raw, re.I)
    )
    spec.approximate = approx

    if _RELATIONAL_RE.search(raw):
        spec.relational = True
        return spec

    cleaned = raw
    for ch in _APPROX_CHARS:
        cleaned = cleaned.replace(ch, "")
    cleaned = re.sub(r"\b(about|approximately|around|roughly|approx)\b", "", cleaned, flags=re.I)
    cleaned = _RELATIONAL_RE.sub("", cleaned)
    cleaned = cleaned.replace(",", "").strip()

    is_pct = cleaned.endswith("%") or bool(re.search(r"\bpercent\b|\bpct\b", cleaned, re.I))
    cleaned = re.sub(r"\s*(%|percent|pct)\s*$", "", cleaned, flags=re.I).strip()

    # Keep only the numeric part; trailing units are irrelevant to the value.
    match = re.search(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", cleaned)
    if not match:
        return spec

    number_text = match.group(0)
    try:
        value = float(number_text)
    except ValueError:
        return spec

    decimals, _exponent = _split_number(number_text)

    tolerance = 0.5 * (10**-decimals) if decimals else 0.5
    if approx:
        tolerance *= 2

    if is_pct:
        value /= 100.0
        tolerance /= 100.0

    spec.value = value
    spec.tolerance = tolerance
    spec.significant_decimals = decimals
    spec.is_percentage = is_pct
    return spec


def _split_number(number_text: str) -> tuple[int, int]:
    """Return ``(effective_decimals, exponent)`` for a numeric literal.

    The effective decimal count is the number of decimal places the *value*
    occupies, so scientific notation is handled: ``3e-4`` is ``0.0003`` and
    therefore has 4 decimals, not 0.
    """
    exponent = 0
    mantissa = number_text
    lowered = number_text.lower()
    if "e" in lowered:
        mantissa, _, exp_text = lowered.partition("e")
        try:
            exponent = int(exp_text)
        except ValueError:
            exponent = 0

    decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
    effective = decimals - exponent if exponent < 0 else decimals
    return max(0, effective), exponent


def extract_paper_numbers(text: str) -> list[str]:
    """All numeric literals in a piece of paper text."""
    return [m.group(1) + (m.group(2) or "") for m in _NUMBER_RE.finditer(text or "")]


def match_numeric(
    paper_value: str,
    candidates: Iterable[NumericCandidate],
    *,
    max_candidates: int = 20000,
) -> NumericMatch:
    """Try to trace a paper number to a repository value.

    Returns a :class:`NumericMatch`. ``found`` is ``False`` when no candidate
    is within tolerance — the tolerance never rescues a missing value.
    """
    spec = derive_tolerance(paper_value)
    match = NumericMatch(paper_value=paper_value)

    if not spec.usable or spec.value is None or spec.tolerance is None:
        match.note = _unusable_note(spec)
        return match

    paper_val = spec.value
    tol = spec.tolerance

    best: NumericCandidate | None = None
    best_delta = 0.0
    best_scaled = False
    considered = 0

    for candidate in candidates:
        considered += 1
        if considered > max_candidates:
            break

        delta = abs(candidate.value - paper_val)
        if delta <= tol:
            if best is None or delta < abs(best_delta):
                best = candidate
                best_delta = candidate.value - paper_val
                best_scaled = False
            continue

        for factor in SCALE_FACTORS:
            scaled_delta = abs(candidate.value * factor - paper_val)
            if scaled_delta <= tol:
                if best is None or scaled_delta < abs(best_delta):
                    best = candidate
                    best_delta = candidate.value * factor - paper_val
                    best_scaled = True
                break

    match.candidates_considered = considered
    if best is not None:
        match.found = True
        match.value = best.value
        match.candidate = best
        match.delta = best_delta
        match.tolerance = tol
        match.scale_adjusted = best_scaled
        if best_scaled:
            match.note = (
                f"matched after a x{1 / best_scaled if best_scaled else 1:.0f} scale "
                "adjustment (percentage vs fraction)"
            )
    else:
        match.note = (
            f"no repository value within +/-{tol:g} of {paper_val:g} "
            f"among {considered} candidate values"
        )
    return match


def _unusable_note(spec: ToleranceSpec) -> str:
    if spec.relational:
        return "relational constraint (e.g. '>95'); not checked for equality"
    if spec.value is None:
        return "value could not be parsed from the paper text"
    return "no usable tolerance"


def trace_claim_numbers(
    claim_text: str,
    candidates: list[NumericCandidate],
    *,
    max_numbers_per_claim: int = 4,
) -> list[NumericMatch]:
    """Trace every number mentioned in a claim."""
    results: list[NumericMatch] = []
    seen: set[str] = set()
    for literal in extract_paper_numbers(claim_text):
        if literal in seen:
            continue
        seen.add(literal)
        results.append(match_numeric(literal, candidates))
        if len(results) >= max_numbers_per_claim:
            break
    return results


def candidate_for(
    value: float,
    path: str,
    line: int | None = None,
    context: str = "",
    origin: NumericCandidateOrigin = "result_file",
) -> NumericCandidate:
    """Build a :class:`NumericCandidate` (helper for callers and tests)."""
    return NumericCandidate(
        value=value,
        path=path,
        line=line,
        context=context,
        origin=origin,
    )
