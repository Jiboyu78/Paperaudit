"""Evaluation-script checks.

A number in a paper is only meaningful together with the procedure that
produced it: which metric, aggregated how, over which split, with which
tie-breaking. When the evaluation code does not state these, two runs can
legitimately produce different numbers, which is exactly the situation a
reproducer cannot resolve.

These checks look for the presence of an evaluation entrypoint, a metric
definition, an aggregation method, and evidence that the evaluation set is kept
separate from training.
"""

from __future__ import annotations

import re

from paperaudit.checks.base import code_evidence, finding, iter_lines
from paperaudit.models import CheckFinding, RepoMap, Severity

EVAL_ENTRY_RE = re.compile(
    r"\b(evaluate|evaluation|eval_|test_model|run_eval|compute_metrics?|"
    r"calculate_metrics?|main\s*\(\s*['\"]test|pytest|test_)\w*",
    re.I,
)

METRIC_RE = re.compile(
    r"\b(accuracy|f1|precision|recall|auc|bleu|rouge|mAP|perplexity|"
    r"exact_match|matthews|top_?k|ndcg|mse|rmse|mae|iou|map|mean_iou)\b",
    re.I,
)

METRIC_DEF_RE = re.compile(
    r"\b(?:def|function|class)\s+\w*(?:accuracy|f1|precision|recall|auc|bleu|rouge|"
    r"map|iou|mse|rmse|mae|metric)\w*",
    re.I,
)

AGGREGATION_RE = re.compile(
    r"\b(mean|average|median|sum|std|percentile|aggregate|micro|macro|weighted)\s*\(",
    re.I,
)

TEST_LOADER_RE = re.compile(
    r"\b(?:test_loader|val_loader|eval_loader|test_dataset|val_dataset|eval_dataset)\b",
    re.I,
)

BATCH_EVAL_RE = re.compile(
    r"\b(?:model\.eval\(\)|with\s+torch\.no_grad\(\)|torch\.inference_mode\(\))\b",
    re.I,
)


def check_evaluation(repo: RepoMap, repo_root: str) -> list[CheckFinding]:
    """Check whether the evaluation procedure is specified in the code."""
    findings: list[CheckFinding] = []
    lines = list(iter_lines(repo, repo_root))

    entry_hits = [
        (rel_path, number, line) for rel_path, number, line in lines if EVAL_ENTRY_RE.search(line)
    ]
    metric_defs = [
        (rel_path, number, line) for rel_path, number, line in lines if METRIC_DEF_RE.search(line)
    ]
    metric_uses = [
        (rel_path, number, line) for rel_path, number, line in lines if METRIC_RE.search(line)
    ]
    aggregations = [
        (rel_path, number, line) for rel_path, number, line in lines if AGGREGATION_RE.search(line)
    ]
    test_loaders = [
        (rel_path, number, line) for rel_path, number, line in lines if TEST_LOADER_RE.search(line)
    ]
    eval_mode = [
        (rel_path, number, line) for rel_path, number, line in lines if BATCH_EVAL_RE.search(line)
    ]

    # 1. An evaluation entrypoint exists?
    if not entry_hits:
        findings.append(
            finding(
                check="evaluation_script",
                status="fail",
                severity=Severity.HIGH,
                title="No evaluation entrypoint was found",
                detail=(
                    "No evaluation function, evaluation script or test entrypoint "
                    "was identified in the scanned sources. The paper's numbers "
                    "therefore cannot be regenerated from the public materials."
                ),
            )
        )
    else:
        findings.append(
            finding(
                check="evaluation_script",
                status="pass",
                severity=Severity.LOW,
                title="An evaluation entrypoint was found",
                detail=f"Found {len(entry_hits)} evaluation-related location(s).",
                evidence=[
                    code_evidence(rel_path, number, line, note="evaluation entrypoint")
                    for rel_path, number, line in entry_hits[:5]
                ],
            )
        )

    # 2. Is the metric defined in code, or only named?
    if metric_uses and not metric_defs:
        findings.append(
            finding(
                check="evaluation_script",
                status="warn",
                severity=Severity.MEDIUM,
                title="Metrics are used but not defined in the repository",
                detail=(
                    f"{len(metric_uses)} metric reference(s) were found but no metric "
                    "computation function was identified. The metric may be taken "
                    "from a third-party library, in which case its exact version "
                    "affects the reported numbers."
                ),
                evidence=[
                    code_evidence(rel_path, number, line, note="metric reference")
                    for rel_path, number, line in metric_uses[:5]
                ],
            )
        )
    elif metric_defs:
        findings.append(
            finding(
                check="evaluation_script",
                status="pass",
                severity=Severity.LOW,
                title="Metrics are computed in the repository",
                detail=f"Found {len(metric_defs)} metric definition(s).",
                evidence=[
                    code_evidence(rel_path, number, line, note="metric definition")
                    for rel_path, number, line in metric_defs[:5]
                ],
            )
        )

    # 3. Is the aggregation stated?
    if metric_uses and not aggregations:
        findings.append(
            finding(
                check="evaluation_script",
                status="warn",
                severity=Severity.MEDIUM,
                title="No aggregation method was found",
                detail=(
                    "Metrics are computed but no aggregation (mean, median, sum, "
                    "macro/micro averaging) was identified. Per-run and aggregated "
                    "numbers can differ noticeably."
                ),
            )
        )
    elif aggregations:
        findings.append(
            finding(
                check="evaluation_script",
                status="pass",
                severity=Severity.INFO,
                title="An aggregation method was found",
                detail=f"Found {len(aggregations)} aggregation call(s).",
                evidence=[
                    code_evidence(rel_path, number, line, note="aggregation")
                    for rel_path, number, line in aggregations[:5]
                ],
            )
        )

    # 4. Is the evaluation split handled separately, and in eval mode?
    if test_loaders:
        findings.append(
            finding(
                check="evaluation_script",
                status="pass",
                severity=Severity.LOW,
                title="A separate evaluation split is handled",
                detail=f"Found {len(test_loaders)} evaluation-split reference(s).",
                evidence=[
                    code_evidence(rel_path, number, line, note="evaluation split")
                    for rel_path, number, line in test_loaders[:5]
                ],
            )
        )
    else:
        findings.append(
            finding(
                check="evaluation_script",
                status="unknown",
                severity=Severity.LOW,
                title="No evaluation split reference was found",
                detail=(
                    "No test/validation loader reference was identified. The "
                    "evaluation split may be defined in a configuration file or a "
                    "notebook, which this static check does not follow."
                ),
            )
        )

    if eval_mode:
        findings.append(
            finding(
                check="evaluation_script",
                status="pass",
                severity=Severity.INFO,
                title="Evaluation is performed in inference mode",
                detail=f"Found {len(eval_mode)} inference-mode guard(s).",
                evidence=[
                    code_evidence(rel_path, number, line, note="inference mode")
                    for rel_path, number, line in eval_mode[:5]
                ],
            )
        )

    return findings
