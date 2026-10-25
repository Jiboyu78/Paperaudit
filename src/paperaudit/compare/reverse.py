"""Reverse comparison: repository implementation -> paper claims.

The forward direction asks "does the code do what the paper says?". The
reverse direction asks the complementary question: **what does the code do that
the paper never mentions?**

That question matters for a reproducer. A paper that describes an L1 loss while
the code silently adds an undocumented regulariser will not reproduce. A paper
that says "images are resized to 224" while the training script also performs a
random crop will not reproduce. A paper that claims to use no external data
while the code loads pretrained weights will not reproduce.

Importance is scored deterministically (see :data:`IMPORTANCE_RULES`), so the
ordering of the findings does not depend on the model.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from paperaudit.llm.client import LLMClient, LLMError
from paperaudit.llm.prompts import REVERSE_SYSTEM, REVERSE_VERSION, build_reverse_prompt
from paperaudit.models import Claim, CodeSymbol, Evidence, RepoMap, Undocumented

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ImportanceRule:
    """One deterministic importance rule."""

    name: str
    score: int
    pattern: re.Pattern[str]


# ``(?<![a-z])`` starts a segment: it fires at the beginning of the name and
# after an underscore or a digit, but not inside a word. A plain ``\b`` never
# fires between ``_`` and a letter (both are word characters), so
# ``compute_loss`` or ``total_loss`` would silently score as unimportant.
_SEGMENT = r"(?<![a-z])"

IMPORTANCE_RULES: tuple[ImportanceRule, ...] = (
    ImportanceRule(
        "preprocessing",
        3,
        re.compile(
            rf"{_SEGMENT}(preprocess|pre_process|normalize|normalise|standardize|augment|"
            rf"transform|dataset|dataloader|data_loader|tokenize|resize|crop|shuffle)\w*",
            re.I,
        ),
    ),
    ImportanceRule(
        "loss_optimizer",
        2,
        re.compile(
            rf"{_SEGMENT}(loss|criterion|objective|optimiz|optimizer|scheduler|lr_|regulariz|"
            rf"gradient|backward|step)\w*",
            re.I,
        ),
    ),
    ImportanceRule(
        "training_loop",
        2,
        re.compile(rf"{_SEGMENT}(train|fit|loop|epoch|iterat|step|update)\w*", re.I),
    ),
    ImportanceRule(
        "evaluation",
        2,
        re.compile(
            rf"{_SEGMENT}(eval|metric|accuracy|score|test|validat|infer|predict|benchmark)\w*",
            re.I,
        ),
    ),
    ImportanceRule(
        "utility",
        0,
        re.compile(
            rf"{_SEGMENT}(log|print|format|util|helper|save|load|path|seed|device)\w*",
            re.I,
        ),
    ),
)

# Symbols matching these are considered trivial and never reported as
# "undocumented implementations" — they would only produce noise.
TRIVIAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^_+$"),
    re.compile(r"^(get|set|is|has|to|make|build|create|do|on)_", re.I),
    re.compile(r"^(log|logger|print|warn|info|debug|setup|init|main|run)$", re.I),
    re.compile(r"^__\w+__$"),
)

MIN_IMPORTANCE = 2
"""Units scoring below this are not reported at all."""


@dataclass(slots=True)
class ReverseResult:
    """Outcome of the reverse scan."""

    undocumented: list[Undocumented] = field(default_factory=list)
    units_scanned: int = 0
    units_considered: int = 0
    llm_available: bool = True
    note: str = ""


def score_importance(symbol: CodeSymbol) -> int:
    """Deterministic importance score for a code unit.

    The score follows the plan's table:

    ==========================  =====
    configuration key           +3
    data preprocessing function +3
    loss / optimizer related    +2
    custom training-loop logic  +2
    evaluation metric code      +2
    utility / logging           +0
    ==========================  =====
    """
    name = symbol.name or ""
    if any(pattern.match(name) for pattern in TRIVIAL_PATTERNS):
        return 0

    best = 0
    for rule in IMPORTANCE_RULES:
        if rule.pattern.search(name):
            best = max(best, rule.score)

    if symbol.kind == "config_key":
        return best + 3
    if symbol.kind in {"function", "method"}:
        return best + 1
    return best


def select_important_units(repo: RepoMap, *, limit: int = 120) -> list[CodeSymbol]:
    """Pick the semantically important units of the repository."""
    units: list[CodeSymbol] = []
    for symbol in repo.symbols:
        if symbol.kind not in {"function", "method", "config_key"}:
            continue
        score = score_importance(symbol)
        if score < MIN_IMPORTANCE:
            continue
        units.append(symbol)

    units.sort(key=lambda s: (-score_importance(s), s.path, s.line))
    return units[:limit]


def _unit_description(symbol: CodeSymbol, repo_root: str = "") -> str:
    parts = [f"file: {symbol.path}", f"line: {symbol.line}", f"kind: {symbol.kind}"]
    if symbol.signature:
        parts.append(f"signature: {symbol.signature}")
    if symbol.docstring:
        parts.append(f"docstring: {symbol.docstring[:400]}")
    snippet = _read_snippet(symbol, repo_root)
    if snippet:
        parts.append(f"code:\n{snippet[:800]}")
    return "\n".join(parts)


def _read_snippet(symbol: CodeSymbol, repo_root: str, *, window: int = 12) -> str:
    if not repo_root:
        return ""
    from pathlib import Path

    path = Path(repo_root) / symbol.path
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    except OSError:
        return ""
    start = max(0, symbol.line - 1)
    end = min(len(lines), start + window)
    return "".join(lines[start:end])


def reverse_scan(
    repo: RepoMap,
    claims: list[Claim],
    client: LLMClient,
    repo_root: str = "",
    *,
    limit: int = 120,
    max_units_per_claim: int = 0,
) -> ReverseResult:
    """Find important code units that no claim covers."""
    result = ReverseResult()

    units = select_important_units(repo, limit=limit)
    result.units_considered = len(units)

    if not units:
        result.note = "no semantically important code units were found"
        return result

    if not claims:
        result.note = "no claims to compare against"
        return result

    claim_payloads = [
        {"id": c.id, "kind": c.kind.value, "text": c.text, "quote": c.quote} for c in claims
    ]

    # Cheap deterministic pre-filter: a unit whose own text contains a claim's
    # search keys is almost certainly covered, and needs no LLM call.
    claim_keys = {c.id: {k.lower() for k in c.search_keys if k} for c in claims}

    for symbol in units:
        result.units_scanned += 1
        snippet = _read_snippet(symbol, repo_root)
        haystack = f"{symbol.name}\n{symbol.signature}\n{symbol.docstring}\n{snippet}".lower()

        if _probably_covered(haystack, claim_keys, claims):
            continue

        if not client.available():
            result.llm_available = False
            result.note = "no LLM endpoint configured; reverse coverage could not be adjudicated"
            continue

        prompt = build_reverse_prompt(_unit_description(symbol, repo_root), claim_payloads)
        try:
            payload = client.complete_json(
                prompt,
                system=REVERSE_SYSTEM,
                purpose="reverse-coverage",
                prompt_version=REVERSE_VERSION,
                temperature=0.0,
                max_tokens=600,
            )
        except LLMError as exc:
            logger.warning("reverse coverage call failed: %s", exc)
            result.llm_available = False
            result.note = f"reverse coverage degraded: {exc}"
            continue

        if not isinstance(payload, dict):
            continue

        covered = bool(payload.get("covered", False))
        if covered:
            continue

        confidence = payload.get("confidence", 0.5)
        confidence = float(confidence) if isinstance(confidence, (int, float)) else 0.5
        reason = str(payload.get("reason", "")).strip()

        result.undocumented.append(
            Undocumented(
                symbol=symbol,
                path=symbol.path,
                line=symbol.line,
                description=symbol.signature or symbol.name,
                importance=score_importance(symbol),
                evidence=[
                    Evidence(
                        kind="code",
                        path=symbol.path,
                        line_start=symbol.line,
                        snippet=(snippet or symbol.signature)[:600],
                        via="reverse-scan",
                        note="The paper's claims contain no description of this unit.",
                    )
                ],
                reason=reason or "论文中未找到对应描述 / no matching claim found in the paper",
            )
        )

    result.undocumented.sort(key=lambda u: (-u.importance, u.path, u.line))
    if max_units_per_claim:
        result.undocumented = result.undocumented[:max_units_per_claim]
    return result


def _probably_covered(
    haystack: str,
    claim_keys: dict[str, set[str]],
    claims: list[Claim],
) -> bool:
    """Deterministic short-circuit for obviously covered units."""
    if not haystack:
        return False
    for claim in claims:
        keys = claim_keys.get(claim.id, set())
        if not keys:
            continue
        for key in keys:
            if len(key) >= 4 and key in haystack:
                return True
    return False
