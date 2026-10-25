"""Rule-based filtering of extracted claims.

This module is the antidote to the model's most common failure mode: it
summarises instead of quoting. Every claim must carry a quotation that is
*actually present* in the paper text; anything else is discarded.

All four filters are deterministic, so the filter stage is auditable and
reproducible without an LLM.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from paperaudit.claims.extract import CandidateClaim
from paperaudit.claims.kinds import classify_kind, is_motivational
from paperaudit.models import Claim, ClaimKind, ParsedPaper

_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[\s ]+")


def normalize_text(text: str) -> str:
    """Normalise text for comparison: NFKC, collapsed whitespace, trimmed.

    PDF extraction frequently inserts line breaks mid-sentence and uses
    non-breaking spaces, so a literal ``in`` check would reject genuine quotes.
    """
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("­", "")
    return _WS_RE.sub(" ", normalized).strip()


def quote_is_present(quote: str, haystack: str) -> bool:
    """Whether ``quote`` occurs verbatim in ``haystack`` after normalisation."""
    q = normalize_text(quote)
    h = normalize_text(haystack)
    if not q:
        return False
    if q in h:
        return True
    # Tolerate a quote that spans a hyphenation or a line-break artefact by
    # comparing with all whitespace removed as a last resort.
    return q.replace(" ", "") in h.replace(" ", "")


@dataclass(slots=True)
class FilterStats:
    """What the filter removed, and why."""

    input_count: int = 0
    dropped_unverifiable_quote: int = 0
    dropped_motivational: int = 0
    dropped_duplicate: int = 0
    dropped_empty: int = 0
    dropped_not_falsifiable: int = 0
    kind_corrected: int = 0
    kept: int = 0
    notes: list[str] = field(default_factory=list)


def _similarity(a: str, b: str) -> float:
    """Token-level Jaccard similarity — no embedding model required.

    Deterministic and dependency-free, which matters because the filter stage
    must be reproducible without network access.
    """
    tokens_a = set(_tokenize(a))
    tokens_b = set(_tokenize(b))
    if not tokens_a or not tokens_b:
        return 0.0
    intersection = len(tokens_a & tokens_b)
    union = len(tokens_a | tokens_b)
    return intersection / union if union else 0.0


def _tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 1]


def filter_candidates(
    candidates: list[CandidateClaim],
    paper: ParsedPaper,
    *,
    min_claims: int = 25,
    max_claims: int = 60,
    dedupe_threshold: float = 0.92,
    keep_not_falsifiable: bool = False,
) -> tuple[list[Claim], FilterStats]:
    """Apply the full filter stack and return the surviving claims."""
    stats = FilterStats(input_count=len(candidates))

    # A lookup of every paragraph, so a quote can be verified against the paper.
    paragraph_text = [normalize_text(p.text) for p in paper.paragraphs]
    full_text = normalize_text("\n".join(p.text for p in paper.paragraphs))

    # 1. quote verification ---------------------------------------------------------
    quote_ok: list[CandidateClaim] = []
    for cand in candidates:
        if not cand.text.strip() or not cand.quote.strip():
            stats.dropped_empty += 1
            continue
        if not cand.falsifiable and not keep_not_falsifiable:
            stats.dropped_not_falsifiable += 1
            continue

        located = False
        # Prefer the paragraph the claim claims to come from.
        target_index = _paragraph_index_for(paper, cand)
        if (
            (
                target_index is not None
                and quote_is_present(cand.quote, paragraph_text[target_index])
            )
            or quote_is_present(cand.quote, full_text)
            or any(quote_is_present(cand.quote, text) for text in paragraph_text)
        ):
            located = True

        if not located:
            stats.dropped_unverifiable_quote += 1
            continue
        quote_ok.append(cand)

    # 2. motivational / summary statements ------------------------------------------
    substantive = []
    for cand in quote_ok:
        if is_motivational(cand.text) and is_motivational(cand.quote):
            stats.dropped_motivational += 1
            continue
        substantive.append(cand)

    # 3. de-duplication --------------------------------------------------------------
    deduped: list[CandidateClaim] = []
    for cand in substantive:
        duplicate = False
        for kept in deduped:
            if kept.kind != cand.kind:
                continue
            if _similarity(kept.text, cand.text) >= dedupe_threshold:
                duplicate = True
                break
            if normalize_text(kept.quote) == normalize_text(cand.quote) and kept.kind == cand.kind:
                duplicate = True
                break
        if duplicate:
            stats.dropped_duplicate += 1
            continue
        deduped.append(cand)

    # 4. kind correction -------------------------------------------------------------
    corrected: list[Claim] = []
    for index, cand in enumerate(deduped):
        kind = classify_kind(
            cand.text,
            llm_hint=cand.model_kind,
            search_keys=cand.search_keys,
        )
        if cand.model_kind is not None and kind != cand.model_kind:
            stats.kind_corrected += 1
        if not cand.search_keys:
            from paperaudit.claims.kinds import infer_search_keys

            cand.search_keys = infer_search_keys(f"{cand.text} {cand.quote}")

        corrected.append(
            Claim(
                id=f"C-{index + 1:03d}",
                kind=kind,
                text=cand.text,
                quote=cand.quote,
                page=cand.page,
                locator={
                    "section": cand.section,
                    "paragraph": cand.paragraph_index,
                },
                search_keys=cand.search_keys[:8],
                falsifiable=cand.falsifiable,
            )
        )

    # 5. quota ----------------------------------------------------------------------
    selected = _apply_quota(corrected, min_claims=min_claims, max_claims=max_claims)
    if len(selected) < len(corrected):
        stats.notes.append(
            f"quota trimmed {len(corrected) - len(selected)} claims to fit the "
            f"[{min_claims}, {max_claims}] target band"
        )
    stats.kept = len(selected)
    return selected, stats


def _paragraph_index_for(paper: ParsedPaper, cand: CandidateClaim) -> int | None:
    for index, para in enumerate(paper.paragraphs):
        if para.index == cand.paragraph_index and (
            not cand.section or para.section == cand.section
        ):
            return index
    return None


def _apply_quota(claims: list[Claim], *, min_claims: int, max_claims: int) -> list[Claim]:
    """Keep the claim count inside the target band, spreading across sections.

    If there are fewer claims than the minimum, nothing is discarded — the band
    is a *target*, and silently padding the set would be worse than reporting
    a smaller one.
    """
    if len(claims) <= max_claims:
        return claims

    # Group by section so the selection stays spread across the paper.
    by_section: dict[str, list[Claim]] = {}
    for claim in claims:
        section = str(claim.locator.get("section", "") or "")
        by_section.setdefault(section, []).append(claim)

    sections = list(by_section.keys())
    selected: list[Claim] = []
    round_index = 0
    while len(selected) < max_claims:
        added = False
        for section in sections:
            bucket = by_section[section]
            if round_index < len(bucket):
                selected.append(bucket[round_index])
                added = True
                if len(selected) >= max_claims:
                    break
        if not added:
            break
        round_index += 1

    # Preserve the original ordering.
    order = {id(c): i for i, c in enumerate(claims)}
    selected.sort(key=lambda c: order[id(c)])
    return selected


def claim_kind_distribution(claims: list[Claim]) -> dict[str, int]:
    counts = {kind.value: 0 for kind in ClaimKind}
    for claim in claims:
        counts[claim.kind.value] += 1
    return counts
