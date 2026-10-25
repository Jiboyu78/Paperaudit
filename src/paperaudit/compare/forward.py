"""Forward comparison: paper claim -> repository implementation.

The flow is deliberately split into a deterministic retrieval stage and a
semantic adjudication stage:

1. **Retrieve** (no LLM): look the claim's search keys up in the symbol index,
   the text index and the config-key index. High recall, low precision.
2. **Trim** (no LLM): rank the candidates and keep at most
   ``max_candidates_per_claim``. This is what keeps the cost bounded on large
   repositories.
3. **Adjudicate** (LLM): decide whether a candidate *means* the same thing as
   the claim.
4. **Verify reachability** (no LLM): check that the matched symbol is actually
   used, not merely defined.

If no LLM is available the claim is set to ``unverifiable`` — never to
``not_found``, because "we could not check" is not the same as "it is absent".
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

from paperaudit.compare.reachability import apply_reachability_to_status, verify_reachability
from paperaudit.llm.client import LLMClient, LLMError
from paperaudit.llm.prompts import MATCH_SYSTEM, MATCH_VERSION, build_match_prompt
from paperaudit.models import (
    Claim,
    ClaimKind,
    CodeSymbol,
    Evidence,
    MatchStatus,
    Reachability,
    RepoMap,
)
from paperaudit.repo.index import SymbolIndex, TextIndex

logger = logging.getLogger(__name__)

# Which claim kinds are worth checking against which kinds of file.
_RESULT_HINTS = ("result", "log", "output")


@dataclass(slots=True)
class Candidate:
    """One retrieved implementation candidate for a claim."""

    path: str
    line: int
    snippet: str
    via: str
    score: float = 0.0
    kind: str = "code"

    def to_evidence(self) -> Evidence:
        return Evidence(
            kind=self.kind,
            path=self.path,
            line_start=self.line,
            snippet=self.snippet,
            via=self.via,
        )


@dataclass(slots=True)
class ForwardResult:
    """Result of comparing one claim against the repository."""

    claim_id: str
    status: MatchStatus = MatchStatus.UNVERIFIABLE
    confidence: float = 0.0
    evidence: list[Evidence] = field(default_factory=list)
    reasoning: str = ""
    reachability: Reachability | None = None
    candidates_considered: int = 0
    note: str = ""


def retrieve_candidates(
    claim: Claim,
    repo: RepoMap,
    index: SymbolIndex,
    text_index: TextIndex,
    repo_root: str,
    *,
    max_candidates: int = 12,
) -> list[Candidate]:
    """Deterministically retrieve candidate implementations for a claim."""
    candidates: dict[tuple[str, int], Candidate] = {}

    def add(path: str, line: int, snippet: str, via: str, score: float, kind: str = "code") -> None:
        key = (path, line)
        existing = candidates.get(key)
        if existing is None or score > existing.score:
            candidates[key] = Candidate(
                path=path, line=line, snippet=snippet, via=via, score=score, kind=kind
            )

    keys = [k for k in claim.search_keys if k]
    if not keys:
        keys = _keys_from_text(claim.text)

    # 1. Symbol index ---------------------------------------------------------------
    lookup = getattr(index, "lookup_all", None)
    if callable(lookup) and keys:
        try:
            for symbol in lookup(keys):
                add(
                    symbol.path,
                    symbol.line,
                    _symbol_snippet(symbol),
                    f"symbol:{symbol.name}",
                    score=3.0 + (1.0 if symbol.docstring else 0.0),
                )
        except Exception as exc:
            logger.debug("symbol lookup failed: %s", exc)

    # 2. Config keys ---------------------------------------------------------------
    config_symbols = [
        s
        for s in repo.symbols
        if s.kind == "config_key" and s.name.lower() in {k.lower() for k in keys}
    ]
    for symbol in config_symbols:
        add(
            symbol.path,
            symbol.line,
            _symbol_snippet(symbol),
            f"config:{symbol.name}",
            score=3.5,
            kind="config",
        )

    # 3. Text search ---------------------------------------------------------------
    search = getattr(text_index, "search", None)
    if callable(search) and keys:
        try:
            hits = search(keys, limit=40)
            for hit in hits:
                path = getattr(hit, "path", "")
                line = int(getattr(hit, "line", 0) or 0)
                text = str(getattr(hit, "text", ""))
                score = 1.0 + float(getattr(hit, "score", 0.0) or 0.0) * 0.1
                path_category = repo.category_of(path).value
                if path_category in _RESULT_HINTS:
                    add(path, line, text, f"text:{','.join(keys[:3])}", score=score, kind="log")
                else:
                    add(path, line, text, f"text:{','.join(keys[:3])}", score=score)
        except Exception as exc:
            logger.debug("text search failed: %s", exc)

    # 4. Result artefacts ----------------------------------------------------------
    if claim.kind in (ClaimKind.EXPERIMENT, ClaimKind.PARAMETER):
        for path in repo.result_files[:50]:
            category = repo.category_of(path).value
            kind = (
                "log" if category == "result" and path.endswith((".log", ".out")) else "result_file"
            )
            add(
                path,
                0,
                _result_artefact_snippet(repo_root, path),
                "result-file",
                score=0.8,
                kind=kind,
            )

    ordered = sorted(candidates.values(), key=lambda c: (-c.score, c.path, c.line))
    return ordered[:max_candidates]


def _keys_from_text(text: str) -> list[str]:
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}|\d+(?:\.\d+)?", text or "")
    return tokens[:6]


def _result_artefact_snippet(repo_root: str, rel_path: str, *, limit: int = 600) -> str:
    """A result artefact's actual contents, not just its path.

    A path alone tells the matcher nothing: it cannot see that the CSV row is
    ``ours,95.318`` and so cannot connect a paper's "95.3 % accuracy" to the
    artefact. The numbers are what the claim is about, so they travel with the
    candidate. Deterministic file read only — no network, no execution.
    """
    try:
        path = Path(repo_root) / rel_path
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return f"(result artefact: {rel_path})"
    text = text.strip()
    if not text:
        return f"(result artefact: {rel_path}, empty)"
    return f"(result artefact: {rel_path})\n{text[:limit]}"


def _symbol_snippet(symbol: object) -> str:
    signature = getattr(symbol, "signature", "") or ""
    docstring = getattr(symbol, "docstring", "") or ""
    parts = [p for p in (signature, docstring) if p]
    return "\n".join(parts)[:800]


def compare_claim(
    claim: Claim,
    repo: RepoMap,
    index: SymbolIndex,
    text_index: TextIndex,
    repo_root: str,
    client: LLMClient,
    *,
    max_candidates: int = 12,
) -> ForwardResult:
    """Compare a single claim against the repository."""
    result = ForwardResult(claim_id=claim.id)

    candidates = retrieve_candidates(
        claim,
        repo,
        index,
        text_index,
        repo_root,
        max_candidates=max_candidates,
    )
    result.candidates_considered = len(candidates)

    if not candidates:
        result.status = MatchStatus.NOT_FOUND
        result.note = "no candidate implementation was retrieved for this claim"
        result.evidence = [
            Evidence(
                kind="absence",
                path="",
                via="retrieval",
                note=(
                    "Searched the repository for: "
                    f"{', '.join(claim.search_keys[:6]) or '(no search keys)'}. "
                    "No matching symbol, configuration key, or text location was found."
                ),
            )
        ]
        return result

    if not client.available():
        result.status = MatchStatus.UNVERIFIABLE
        result.note = "no LLM endpoint configured; semantic agreement could not be adjudicated"
        result.evidence = [c.to_evidence() for c in candidates[:3]]
        result.reasoning = result.note
        return result

    payload_candidates = [
        {
            "path": c.path,
            "line": c.line,
            "snippet": c.snippet[:1500],
            "via": c.via,
        }
        for c in candidates
    ]
    prompt = build_match_prompt(claim.text, claim.quote, claim.kind.value, payload_candidates)

    try:
        payload = client.complete_json(
            prompt,
            system=MATCH_SYSTEM,
            purpose="claim-matching",
            prompt_version=MATCH_VERSION,
            temperature=0.0,
            max_tokens=1500,
        )
    except LLMError as exc:
        result.status = MatchStatus.UNVERIFIABLE
        result.note = f"semantic matching failed: {exc}"
        result.evidence = [c.to_evidence() for c in candidates[:3]]
        result.reasoning = result.note
        return result

    return _apply_match_payload(claim, repo, index, repo_root, candidates, payload, result)


def _apply_match_payload(
    claim: Claim,
    repo: RepoMap,
    index: SymbolIndex,
    repo_root: str,
    candidates: list[Candidate],
    payload: object,
    result: ForwardResult,
) -> ForwardResult:
    if not isinstance(payload, dict):
        result.status = MatchStatus.UNVERIFIABLE
        result.note = "malformed matcher response"
        return result

    status_raw = str(payload.get("status", "")).strip().lower()
    try:
        status = MatchStatus(status_raw)
    except ValueError:
        status = MatchStatus.UNVERIFIABLE

    confidence = payload.get("confidence", 0.0)
    confidence = float(confidence) if isinstance(confidence, (int, float)) else 0.0
    confidence = max(0.0, min(1.0, confidence))

    reasoning = str(payload.get("reasoning", "")).strip()
    indexes_raw = payload.get("evidence_indexes")
    indexes: list[int] = []
    if isinstance(indexes_raw, list):
        for item in indexes_raw:
            if isinstance(item, int) and 0 <= item < len(candidates):
                indexes.append(item)
            elif isinstance(item, str) and item.isdigit():
                value = int(item)
                if 0 <= value < len(candidates):
                    indexes.append(value)

    # Deduplicate while preserving order.
    seen: set[int] = set()
    ordered_indexes: list[int] = []
    for candidate_index in indexes:
        if candidate_index not in seen:
            seen.add(candidate_index)
            ordered_indexes.append(candidate_index)

    evidence = [candidates[i].to_evidence() for i in ordered_indexes]
    if not evidence and status not in (MatchStatus.NOT_FOUND, MatchStatus.UNVERIFIABLE):
        # The matcher asserted a status without citing evidence. Downgrade to
        # partial rather than asserting an unsupported conclusion.
        status = MatchStatus.PARTIAL
        reasoning = (reasoning + " (no evidence cited)").strip()

    # Reachability -------------------------------------------------------------
    # Reachability is a question about *code symbols*. When the evidence points
    # at a result file or a log line there is nothing to call, so reachability
    # stays ``None`` and the status is not downgraded on that basis.
    reachability: Reachability | None = None
    if evidence:
        first = candidates[ordered_indexes[0]] if ordered_indexes else candidates[0]
        symbol = _symbol_for(repo, first)
        if symbol is not None:
            reachability = verify_reachability(symbol, repo, index, repo_root)

    status_value, note = apply_reachability_to_status(status.value, reachability)

    if status is MatchStatus.NOT_FOUND:
        evidence = [
            Evidence(
                kind="absence",
                path="",
                via="retrieval",
                note=(
                    f"Candidates were retrieved ({len(candidates)}) but none were judged "
                    "to implement this claim."
                ),
            )
        ]

    result.status = MatchStatus(status_value)
    result.confidence = confidence
    result.evidence = evidence
    result.reasoning = reasoning
    result.reachability = reachability
    result.note = note
    return result


def _symbol_for(repo: RepoMap, candidate: Candidate) -> CodeSymbol | None:
    best = None
    for symbol in repo.symbols:
        if symbol.path != candidate.path:
            continue
        if best is None or abs(symbol.line - candidate.line) < abs(best.line - candidate.line):
            best = symbol
    return best


def compare_all(
    claims: list[Claim],
    repo: RepoMap,
    index: SymbolIndex,
    text_index: TextIndex,
    repo_root: str,
    client: LLMClient,
    *,
    max_candidates: int = 12,
    progress: object | None = None,
) -> list[ForwardResult]:
    """Compare every claim, returning one result per claim."""
    results: list[ForwardResult] = []
    total = len(claims)
    for position, claim in enumerate(claims, start=1):
        result = compare_claim(
            claim,
            repo,
            index,
            text_index,
            repo_root,
            client,
            max_candidates=max_candidates,
        )
        results.append(result)
        if callable(progress):
            progress(position, total, claim, result)
    return results
