"""Claim extraction (Stage 1, the only LLM-heavy stage).

The extractor runs **in isolation**: it sees the paper and nothing else. It
never sees the repository, so it cannot adjust a claim to fit the code. This is
the mechanism that protects the audit from confirmation bias — the frozen
artefact produced here is the only claim set Stages 2-4 are allowed to use.

The output of this module is a list of :class:`CandidateClaim`, which still has
to survive the rule-based filter in :mod:`paperaudit.claims.filter`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from paperaudit.claims.kinds import infer_search_keys
from paperaudit.llm.client import LLMClient, LLMError, LLMUnavailable
from paperaudit.llm.prompts import EXTRACT_SYSTEM, EXTRACT_VERSION, build_extract_prompt
from paperaudit.models import ClaimKind, ParsedPaper

logger = logging.getLogger(__name__)

# Sections whose prose is unlikely to contain checkable implementation claims.
SKIP_SECTION_PATTERNS = (
    "reference",
    "bibliograph",
    "acknowledg",
    "appendix",
    "supplement",
    "author contribution",
    "funding",
    "conflict of interest",
    "ethics statement",
    "checklist",
)


@dataclass(slots=True)
class CandidateClaim:
    """A claim proposed by the model, before rule-based filtering."""

    text: str
    quote: str
    kind: ClaimKind
    falsifiable: bool = True
    search_keys: list[str] = field(default_factory=list)
    page: int = 0
    section: str = ""
    paragraph_index: int = 0
    source_section_title: str = ""
    model_kind: ClaimKind | None = None
    notes: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ExtractionResult:
    """Outcome of an extraction run."""

    candidates: list[CandidateClaim] = field(default_factory=list)
    llm_available: bool = True
    error: str = ""
    sections_processed: int = 0
    sections_skipped: int = 0

    @property
    def degraded(self) -> bool:
        return not self.llm_available or bool(self.error)


def _should_skip_section(title: str) -> bool:
    lowered = title.lower()
    return any(pattern in lowered for pattern in SKIP_SECTION_PATTERNS)


def _group_paragraphs_by_section(paper: ParsedPaper) -> list[tuple[str, list[dict[str, object]]]]:
    """Group the paper's paragraphs into (section title, paragraphs) batches."""
    groups: list[tuple[str, list[dict[str, object]]]] = []
    current_title = ""
    current: list[dict[str, object]] = []

    for para in paper.paragraphs:
        title = para.section or current_title
        if title != current_title and current:
            groups.append((current_title, current))
            current = []
        current_title = title
        current.append({"text": para.text, "page": para.page, "index": para.index})

    if current:
        groups.append((current_title, current))
    return groups


def extract_claims(
    paper: ParsedPaper,
    client: LLMClient,
    *,
    max_paragraphs_per_batch: int = 12,
    min_paragraph_chars: int = 80,
) -> ExtractionResult:
    """Extract candidate claims from a parsed paper.

    When no LLM is configured the result is explicitly marked as degraded with
    an empty candidate list — the caller is expected to surface that state
    rather than to present an empty audit as a clean bill of health.
    """
    result = ExtractionResult()

    if not client.available():
        result.llm_available = False
        result.error = (
            "no LLM endpoint configured; claim extraction requires an LLM and cannot "
            "be performed deterministically"
        )
        logger.warning("claim extraction skipped: %s", result.error)
        return result

    groups = _group_paragraphs_by_section(paper)
    for title, paragraphs in groups:
        if _should_skip_section(title):
            result.sections_skipped += 1
            continue

        # Very short sections (figure captions, stray fragments) rarely hold claims.
        joined = " ".join(str(p["text"]) for p in paragraphs)
        if len(joined.strip()) < min_paragraph_chars:
            result.sections_skipped += 1
            continue

        for batch in _batches(paragraphs, max_paragraphs_per_batch):
            candidates = _extract_batch(batch, title, client)
            result.candidates.extend(candidates)
            result.sections_processed += 1

    return result


def _batches(paragraphs: list[dict[str, object]], size: int) -> list[list[dict[str, object]]]:
    return [paragraphs[i : i + size] for i in range(0, len(paragraphs), size)]


def _extract_batch(
    paragraphs: list[dict[str, object]],
    section_title: str,
    client: LLMClient,
) -> list[CandidateClaim]:
    prompt = build_extract_prompt(section_title, paragraphs)
    try:
        payload = client.complete_json(
            prompt,
            system=EXTRACT_SYSTEM,
            purpose="claim-extraction",
            prompt_version=EXTRACT_VERSION,
            temperature=0.0,
        )
    except LLMUnavailable:
        raise
    except LLMError as exc:
        logger.warning("claim extraction batch failed: %s", exc)
        return []

    return _parse_candidates(payload, paragraphs, section_title)


def _parse_candidates(
    payload: object,
    paragraphs: list[dict[str, object]],
    section_title: str,
) -> list[CandidateClaim]:
    if not isinstance(payload, dict):
        return []
    raw_claims = payload.get("claims")
    if not isinstance(raw_claims, list):
        return []

    out: list[CandidateClaim] = []

    for item in raw_claims:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "")).strip()
        quote = str(item.get("quote", "")).strip()
        if not text or not quote:
            continue

        kind_raw = str(item.get("kind", "")).strip().lower()
        model_kind: ClaimKind | None = None
        try:
            model_kind = ClaimKind(kind_raw)
        except ValueError:
            model_kind = None

        falsifiable = item.get("falsifiable", True)
        falsifiable = bool(falsifiable) if isinstance(falsifiable, bool) else True

        keys_raw = item.get("search_keys")
        keys: list[str] = []
        if isinstance(keys_raw, list):
            keys = [str(k).strip() for k in keys_raw if str(k).strip()]
        if not keys:
            keys = infer_search_keys(f"{text} {quote}")

        # Locate the paragraph the quote came from so the page can be recorded.
        page = 0
        para_index = 0
        for p in paragraphs:
            if _normalize_ws(str(p["text"])).find(_normalize_ws(quote)) >= 0:
                page = _as_int(p.get("page"))
                para_index = _as_int(p.get("index"))
                break
        else:
            first = paragraphs[0] if paragraphs else {}
            page = _as_int(first.get("page"))
            para_index = _as_int(first.get("index"))

        out.append(
            CandidateClaim(
                text=text,
                quote=quote,
                kind=model_kind or ClaimKind.EXPERIMENT,
                model_kind=model_kind,
                falsifiable=falsifiable,
                search_keys=keys[:8],
                page=page,
                section=section_title,
                paragraph_index=para_index,
                source_section_title=section_title,
            )
        )

    return out


def _normalize_ws(text: str) -> str:
    return " ".join(text.split())


def _as_int(value: object) -> int:
    """Coerce a value read from a loose dictionary into an int."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return 0
    return 0
