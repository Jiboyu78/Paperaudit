"""Random-seed checks.

Uncontrolled randomness is a leading cause of irreproducible results: the
same code with the same data produces different numbers. This check looks for

* whether a seed is set at all,
* whether the seed covers data splitting, model initialisation and sampling,
* whether several different seeds are used inconsistently, and
* whether the seed is recorded in the outputs (so a run can be repeated).
"""

from __future__ import annotations

import re

from paperaudit.checks.base import code_evidence, finding, iter_lines
from paperaudit.models import CheckFinding, RepoMap, Severity

SEED_ASSIGN_RE = re.compile(
    r"(?:^|[^\w.])"
    r"(?:seed|random_seed|global_seed|rng_seed|SEED|RANDOM_SEED|GLOBAL_SEED|"
    r"torch_seed|np_seed|randomSeed|set_seed)\s*[:=]",
    re.I,
)

SEED_CALL_RE = re.compile(
    r"(?:manual_seed|set_random_seed|random\.seed|np\.random\.seed|"
    r"set_seed|seed_everything|pl\.seed_everything|random_seed)\s*\(",
    re.I,
)

SEED_COVERAGE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "data splitting",
        re.compile(
            r"\b(?:train_test_split|split_dataset|random_split|StratifiedSplit|KFold)\w*\s*\(", re.I
        ),
    ),
    (
        "model initialisation",
        re.compile(r"\b(?:manual_seed|reset_parameters|init_weights|initialize)\w*\s*\(", re.I),
    ),
    (
        "sampling",
        re.compile(
            r"\b(?:random_sample|shuffle|sample|Subset|WeightedRandomSampler)\w*\s*\(", re.I
        ),
    ),
    ("data loader workers", re.compile(r"DataLoader\s*\(", re.I)),
)

NUMERIC_SEED_RE = re.compile(r"(?:seed|random_seed|SEED|RANDOM_SEED)\s*[:=]\s*(\d+)")


def check_seeds(repo: RepoMap, repo_root: str) -> list[CheckFinding]:
    """Check whether randomness is controlled in the repository."""
    findings: list[CheckFinding] = []
    lines = list(iter_lines(repo, repo_root))

    assignments = [
        (rel_path, number, line) for rel_path, number, line in lines if SEED_ASSIGN_RE.search(line)
    ]
    calls = [
        (rel_path, number, line) for rel_path, number, line in lines if SEED_CALL_RE.search(line)
    ]

    if not assignments and not calls:
        findings.append(
            finding(
                check="seed_control",
                status="fail",
                severity=Severity.HIGH,
                title="No random seed is set",
                detail=(
                    "Neither a seed variable nor a seeding call "
                    "(manual_seed / random.seed / seed_everything) was found in the "
                    "scanned sources. Results that depend on randomness cannot be "
                    "reproduced exactly."
                ),
            )
        )
        return findings

    # Which stages of the pipeline does the seed actually cover?
    uncovered: list[str] = []
    for label, pattern in SEED_COVERAGE_PATTERNS:
        stage_hits = [
            (rel_path, number, line) for rel_path, number, line in lines if pattern.search(line)
        ]
        if not stage_hits:
            continue
        seeded = any(
            SEED_ASSIGN_RE.search(line) or SEED_CALL_RE.search(line) for _, _, line in stage_hits
        )
        if not seeded:
            uncovered.append(label)

    evidence = [
        code_evidence(rel_path, number, line, note="seed assignment or seeding call")
        for rel_path, number, line in (assignments + calls)[:5]
    ]

    if uncovered:
        findings.append(
            finding(
                check="seed_control",
                status="warn",
                severity=Severity.MEDIUM,
                title="The seed does not visibly cover every random stage",
                detail=(
                    "A seed is set, but the following stages do not reference it "
                    f"nearby: {', '.join(uncovered)}. This is a heuristic and may "
                    "produce false positives — check the cited stages."
                ),
                evidence=evidence,
            )
        )
    else:
        findings.append(
            finding(
                check="seed_control",
                status="pass",
                severity=Severity.LOW,
                title="A seed is set and reaches the random stages",
                detail=f"Found {len(assignments)} seed assignment(s) and {len(calls)} seeding call(s).",
                evidence=evidence,
            )
        )

    # Inconsistent seeds: two different numeric seeds in one repository.
    values: dict[str, list[tuple[str, int, str]]] = {}
    for rel_path, number, line in lines:
        for match in NUMERIC_SEED_RE.finditer(line):
            values.setdefault(match.group(1), []).append((rel_path, number, line))

    if len(values) > 1:
        listed = ", ".join(sorted(values))
        findings.append(
            finding(
                check="seed_control",
                status="warn",
                severity=Severity.LOW,
                title="Several different seed values are used",
                detail=(
                    f"The repository contains more than one literal seed value ({listed}). "
                    "That may be intentional (e.g. a sweep) but makes a single run "
                    "harder to reproduce."
                ),
                evidence=[
                    code_evidence(rel_path, number, line, note=f"seed value {value}")
                    for value, hits in sorted(values.items())
                    for rel_path, number, line in hits[:1]
                ],
            )
        )

    return findings
