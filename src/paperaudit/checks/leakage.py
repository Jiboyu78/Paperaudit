"""Data-leakage checks.

Leakage is the most consequential failure mode a static check can detect,
because it silently inflates every reported number while leaving no trace in
the paper. The rules below are intentionally narrow: they fire on explicit,
recognisable patterns, and each one is backed by the exact line that triggered
it so a reader can judge the finding themselves.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from paperaudit.checks.base import code_evidence, finding, iter_lines
from paperaudit.models import CheckFinding, RepoMap, Severity


@dataclass(frozen=True, slots=True)
class LeakPattern:
    """One leakage pattern."""

    id: str
    pattern: re.Pattern[str]
    severity: Severity
    title: str
    detail: str


LEAK_PATTERNS: tuple[LeakPattern, ...] = (
    LeakPattern(
        id="scaler_fit_before_split",
        pattern=re.compile(
            r"(?:scaler|normalizer|standardizer|transformer)\s*\.\s*fit\s*\("
            r"\s*(?:X_all|all_data|data|train_val|full_data|entire)",
            re.I,
        ),
        severity=Severity.HIGH,
        title="Scaler is fitted on data before the split",
        detail=(
            "A preprocessing transform is fitted on the full dataset before the "
            "train/test split, so test-set statistics leak into training."
        ),
    ),
    LeakPattern(
        id="select_on_test",
        pattern=re.compile(
            r"(?:best_model|best_score|best_epoch|best_acc|selected_model)\s*=\s*"
            r"[^\n]*?(?:test|test_loader|test_set|test_data|eval_loader)",
            re.I,
        ),
        severity=Severity.HIGH,
        title="Model selection appears to use the test set",
        detail=(
            "A best-model or best-score variable is assigned from a test-set "
            "value, which makes the reported test number optimistically biased."
        ),
    ),
    LeakPattern(
        id="stat_on_full_data",
        pattern=re.compile(
            r"(?:mean|std|var|avg|average)\s*=\s*(?:np\.|torch\.)?"
            r"(?:mean|std|var)\s*\(\s*(?:data|X|all_data|X_all)\b",
            re.I,
        ),
        severity=Severity.MEDIUM,
        title="Statistics computed on the full dataset",
        detail=(
            "An aggregate statistic is computed over the whole dataset rather "
            "than over the training split only."
        ),
    ),
    LeakPattern(
        id="test_in_train_loader",
        pattern=re.compile(
            r"(?:train_loader|train_dataset|train_data)\s*=\s*[^\n]*?"
            r"(?:test|val_loader|eval_data)",
            re.I,
        ),
        severity=Severity.HIGH,
        title="Training loader appears to reference test data",
        detail="The training data loader is constructed from a test-split source.",
    ),
    LeakPattern(
        id="augment_before_split",
        pattern=re.compile(
            r"(?:transform|augmentation|augment)\s*\.\s*fit\s*\(|"
            r"(?:augment|augmentation)\s*\(\s*(?:all_data|full_data|X_all)",
            re.I,
        ),
        severity=Severity.MEDIUM,
        title="Augmentation or transform applied before the split",
        detail="An augmentation is fitted or applied to the full dataset before splitting.",
    ),
    LeakPattern(
        id="eval_during_training",
        pattern=re.compile(
            r"(?:evaluate|validation|compute_?acc|val_acc)\s*\([^)]*\)"
            r"[^\n]*?(?:best_model|best_score)\s*=",
            re.I,
        ),
        severity=Severity.LOW,
        title="Validation results feed model selection",
        detail=(
            "Validation metrics are used to select a checkpoint. This is normal "
            "practice, but it is worth stating when the split is small."
        ),
    ),
)


def check_leakage(repo: RepoMap, repo_root: str) -> list[CheckFinding]:
    """Run every leakage rule over the repository."""
    findings: list[CheckFinding] = []
    lines = list(iter_lines(repo, repo_root))

    for rule in LEAK_PATTERNS:
        hits = [
            (rel_path, number, line)
            for rel_path, number, line in lines
            if rule.pattern.search(line)
        ]
        if not hits:
            findings.append(
                finding(
                    check="data_leakage",
                    status="pass",
                    severity=rule.severity,
                    title=f"No sign of: {rule.title}",
                    detail="The corresponding pattern was not found in the scanned sources.",
                )
            )
            continue

        evidence = [
            code_evidence(rel_path, number, line, note=f"pattern {rule.id}")
            for rel_path, number, line in hits[:5]
        ]
        findings.append(
            finding(
                check="data_leakage",
                status="fail",
                severity=rule.severity,
                title=rule.title,
                detail=(
                    f"{rule.detail} "
                    f"({len(hits)} matching location(s) in the scanned sources; "
                    "review the cited locations to confirm.)"
                ),
                evidence=evidence,
            )
        )

    return findings
