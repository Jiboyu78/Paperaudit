"""Quote-bound facts for an offline, deliberately limited audit."""

from __future__ import annotations

import ast
import math
import re
from pathlib import Path

from paperaudit.compare.numeric import match_numeric
from paperaudit.models import (
    Claim,
    ClaimKind,
    Evidence,
    MatchStatus,
    NumericCandidate,
    ParsedPaper,
    RepoMap,
)

ALIASES = {
    "batch_size": ("batch_size", "train_batch_size"),
    "learning_rate": ("learning_rate", "lr"),
    "weight_decay": ("weight_decay",),
    "epochs": ("epochs", "num_epochs", "max_epochs"),
    "seed": ("seed", "random_seed"),
    "top1": ("top1", "top_1", "top1_accuracy", "top_1_accuracy"),
}
NUMBER = r"\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"
SET = r"\s*(?:(?:of|is(?: set to)?|was(?: set to)?|=|:)\s*)?"
PATTERNS = {
    **{
        key: re.compile(
            r"\b" + key.replace("_", r"[ _-]") + SET + rf"({NUMBER})(?![\w%]|\.\d|\s*[-×*^/])", re.I
        )
        for key in ALIASES
        if key != "top1"
    },
    "top1": re.compile(rf"\b({NUMBER}%)\s+top[- ]?1 accuracy\b", re.I),
    "resize": re.compile(r"\bresized? to (\d+\s*[x×]\s*\d+)\b", re.I),
}


def extract_local(paper: ParsedPaper, limit: int) -> list[Claim]:
    claims: list[Claim] = []
    seen: set[tuple[str, str]] = set()
    for para in paper.paragraphs:
        if re.search(r"references|bibliography", para.section, re.I):
            continue
        matches = sorted(
            (m.start(), key, m)
            for key, pattern in PATTERNS.items()
            for m in pattern.finditer(para.text)
        )
        for offset, key, m in matches:
            raw = m[1]
            if (key, raw) in seen or len(claims) >= limit:
                continue
            if re.search(
                r"\b(?:not|never|without|instead of)\s+(?:a |an |the )?$", para.text[:offset], re.I
            ):
                continue
            # Preserve sentence context so a reviewer can see qualifiers
            # and nearby settings. The exact matched phrase remains in text.
            start = max(
                (x.end() for x in re.finditer(r"(?<=[.!?])\s+", para.text[:offset])), default=0
            )
            boundary = re.search(r"[.!?](?:\s|$)", para.text[m.end() :])
            end = m.end() + boundary.start() + 1 if boundary else len(para.text)
            quote = para.text[start:end].strip()
            seen.add((key, raw))
            kind = {"resize": ClaimKind.DATAFLOW, "top1": ClaimKind.EXPERIMENT}.get(
                key, ClaimKind.PARAMETER
            )
            claims.append(
                Claim(
                    id=f"C-{len(claims) + 1:03d}",
                    kind=kind,
                    text=m[0],
                    quote=quote,
                    page=para.page,
                    locator={
                        "section": para.section,
                        "paragraph": para.index,
                        "offset": offset,
                        "rule": key,
                        "value": raw,
                    },
                    search_keys=list(ALIASES.get(key, ("Resize",))),
                )
            )
    return claims


def _resize_evidence(root: Path, repo: RepoMap) -> list[tuple[str, Evidence]]:
    hits = []
    for rel in repo.files:
        if not rel.endswith(".py"):
            continue
        path = root / rel
        if not path.resolve().is_relative_to(root):
            continue
        try:
            text = path.read_text(encoding="utf-8")
            tree = ast.parse(text)
        except (OSError, ValueError, SyntaxError, RecursionError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            if not isinstance(node.func, ast.Attribute) or node.func.attr != "Resize":
                continue
            size = node.args[0]
            if not isinstance(size, (ast.Tuple, ast.List)) or len(size.elts) != 2:
                continue
            if not all(isinstance(x, ast.Constant) and type(x.value) is int for x in size.elts):
                continue
            hits.append(
                (
                    "x".join(str(ast.literal_eval(x)) for x in size.elts),
                    Evidence(
                        kind="code",
                        path=rel,
                        line_start=node.lineno,
                        snippet=text.splitlines()[node.lineno - 1].strip(),
                        via="ast:Resize",
                    ),
                )
            )
    return hits


def check_local(claim: Claim, root: Path, repo: RepoMap, numbers: list[NumericCandidate]) -> None:
    """Compare only evidence with the right key and origin, never bare numbers."""
    key = claim.locator.get("rule")
    if not isinstance(key, str) or key not in PATTERNS:
        return
    match = PATTERNS[key].fullmatch(claim.text) if claim.text in claim.quote else None
    if not match:
        return
    raw = match[1]
    hits: list[tuple[bool, Evidence]] = []
    if key == "resize":
        wanted = re.sub(r"\s", "", raw).replace("×", "x")
        hits = [(size == wanted, ev) for size, ev in _resize_evidence(root, repo)]
    else:
        for num in numbers:
            field = num.context.partition("=")[0].lower().split(".")[-1]
            if field not in ALIASES[key] or num.origin != (
                "result_file" if key == "top1" else "config"
            ):
                continue
            path = Path(num.path).resolve()
            if not num.line or not path.is_relative_to(root):
                continue
            try:
                line = path.read_text(encoding="utf-8").splitlines()[num.line - 1]
            except (OSError, IndexError, UnicodeError):
                continue
            if key == "top1":
                ok = match_numeric(raw, [num]).found
            else:
                ok = math.isclose(float(raw), num.value, rel_tol=1e-10)
            hits.append(
                (
                    ok,
                    Evidence(
                        kind="result_file" if key == "top1" else "config",
                        path=str(path.relative_to(root)),
                        line_start=num.line,
                        snippet=line.strip(),
                        via=f"local:{field}",
                    ),
                )
            )
    if not hits:
        claim.status = MatchStatus.NOT_FOUND
        claim.reasoning = (
            f"No supported static evidence for {key}. Dynamic settings were not checked."
        )
        claim.evidence = [
            Evidence(kind="absence", path=".", via=f"local:{key}", note=claim.reasoning)
        ]
        claim.confidence = None
        return
    positive = [ev for ok, ev in hits if ok]
    negative = [ev for ok, ev in hits if not ok]
    claim.evidence = positive[:6] + negative[:6]
    if positive and (not negative or key == "top1"):
        claim.status = MatchStatus.VERIFIED
        claim.reasoning = (
            "Matching static value found. Run identity and runtime use remain unverified."
        )
    elif key == "top1" or positive:
        claim.status = MatchStatus.PARTIAL
        claim.reasoning = (
            "Multiple settings or a different result. Check which run the paper refers to."
        )
    else:
        claim.status = MatchStatus.CONTRADICTED
        claim.reasoning = (
            "All located literal settings differ from the quoted value. Check runtime overrides."
        )
    claim.confidence = None
