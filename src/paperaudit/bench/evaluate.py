"""Benchmark evaluation.

Runs the audit over a benchmark dataset and computes the metrics the project
targets:

============================  ========  ===================================
metric                        target    meaning
============================  ========  ===================================
claim extraction F1           >= 0.85   precision/recall of extracted claims
status accuracy               >= 0.85   share of claims with the right status
evidence-chain completeness    100%     every conclusion carries evidence
numeric recall                >= 0.70   traceable numbers that were traced
false-positive rate           <= 0.15   "contradicted" verdicts that are wrong
============================  ========  ===================================

Claim matching between the tool's output and the human annotations uses a
token-level Jaccard similarity with a threshold, which is deliberately
conservative: a claim only counts as recovered when it says substantially the
same thing.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from paperaudit.bench.dataset import BenchmarkCase, Dataset, load_dataset
from paperaudit.config import load_config
from paperaudit.llm.client import LLMClient
from paperaudit.models import MatchStatus
from paperaudit.pipeline import run_audit

MATCH_THRESHOLD = 0.5
"""Token-level Jaccard above which two claims are considered the same."""


@dataclass(slots=True)
class CaseResult:
    """The outcome of auditing one benchmark case."""

    case_id: str
    ran: bool = False
    error: str = ""
    duration_seconds: float = 0.0
    extracted_claims: int = 0
    annotated_claims: int = 0
    matched_claims: int = 0
    correct_statuses: int = 0
    judged_claims: int = 0
    evidence_complete: bool = True
    numeric_total: int = 0
    numeric_traced: int = 0
    false_positives: int = 0
    contradicted: int = 0
    unsupported_extracted: int = 0
    """Extracted claims whose quote cannot be located in the paper at all.

    The annotations are a sample, not an exhaustive census of every claim a
    paper makes, so an extraction that finds *more* claims than the sample is
    not wrong. What is wrong is a claim whose quote does not exist in the
    paper: that is a hallucination, and it is what precision must punish.
    """


@dataclass(slots=True)
class BenchmarkResult:
    """Aggregate benchmark outcome."""

    cases: list[CaseResult] = field(default_factory=list)
    summary: dict[str, object] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(
            {
                "summary": self.summary,
                "cases": [
                    {
                        "case_id": c.case_id,
                        "ran": c.ran,
                        "error": c.error,
                        "duration_seconds": c.duration_seconds,
                        "extracted_claims": c.extracted_claims,
                        "matched_claims": c.matched_claims,
                        "correct_statuses": c.correct_statuses,
                        "judged_claims": c.judged_claims,
                        "evidence_complete": c.evidence_complete,
                        "numeric_total": c.numeric_total,
                        "numeric_traced": c.numeric_traced,
                        "false_positives": c.false_positives,
                        "contradicted": c.contradicted,
                    }
                    for c in self.cases
                ],
            },
            ensure_ascii=False,
            indent=2,
        )


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(t) > 1}


def similarity(a: str, b: str) -> float:
    """Token-level Jaccard similarity between two claim statements."""
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def match_claims(
    extracted: list[str],
    annotated: list[str],
    *,
    extracted_quotes: list[str] | None = None,
    annotated_quotes: list[str] | None = None,
) -> list[tuple[int, int]]:
    """Greedily match extracted claims to annotations.

    The claim *statement* is the model's own paraphrase, so two descriptions of
    the same paper sentence can differ wildly ("The batch size is 32." vs "All
    models are trained with a batch size of 32."). The *quote* is verbatim
    paper text for both sides, so quote-vs-quote similarity is the reliable
    signal: it is the primary score, and the statement similarity is the
    fallback when either side has no usable quote.

    Returns a list of ``(extracted_index, annotation_index)`` pairs.
    """
    extracted_quotes = extracted_quotes or [""] * len(extracted)
    annotated_quotes = annotated_quotes or [""] * len(annotated)

    pairs: list[tuple[int, int]] = []
    used_extracted: set[int] = set()
    used_annotated: set[int] = set()

    scored: list[tuple[float, int, int]] = []
    for i, extracted_text in enumerate(extracted):
        for j, annotated_text in enumerate(annotated):
            quote_score = similarity(extracted_quotes[i], annotated_quotes[j])
            text_score = similarity(extracted_text, annotated_text)
            # A quote match is decisive on its own; otherwise fall back to the
            # statement similarity at the usual threshold.
            if quote_score >= MATCH_THRESHOLD:
                score = quote_score
            elif _tokens(extracted_quotes[i]) and _tokens(annotated_quotes[j]):
                score = 0.0  # both have quotes but they disagree: not a match
            else:
                score = text_score
            if score >= MATCH_THRESHOLD:
                scored.append((score, i, j))

    scored.sort(reverse=True)
    for _, i, j in scored:
        if i in used_extracted or j in used_annotated:
            continue
        used_extracted.add(i)
        used_annotated.add(j)
        pairs.append((i, j))
    return pairs


def evaluate_case(
    case: BenchmarkCase,
    client: LLMClient,
    config: object,
) -> CaseResult:
    """Audit one case and score it against its annotations."""
    result = CaseResult(case_id=case.case_id)

    if not case.is_runnable:
        result.error = "case has no paper or no repository"
        return result

    started = time.monotonic()
    try:
        report = run_audit(
            str(case.paper),
            str(case.repo),
            client,
            config,  # type: ignore[arg-type]
        )
    except Exception as exc:
        result.error = f"{type(exc).__name__}: {exc}"
        result.duration_seconds = round(time.monotonic() - started, 2)
        return result

    result.ran = True
    result.duration_seconds = round(time.monotonic() - started, 2)

    extracted = [c.text for c in report.claims]
    annotated = [a.text for a in case.annotations]
    result.extracted_claims = len(extracted)
    result.annotated_claims = len(annotated)

    pairs = match_claims(
        extracted,
        annotated,
        extracted_quotes=[c.quote for c in report.claims],
        annotated_quotes=[a.quote for a in case.annotations],
    )
    result.matched_claims = len(pairs)

    by_index = dict(enumerate(report.claims))
    for extracted_index, annotation_index in pairs:
        annotation = case.annotations[annotation_index]
        if not annotation.expected_status:
            continue
        claim = by_index.get(extracted_index)
        if claim is None or claim.status is None:
            continue
        result.judged_claims += 1
        if claim.status.value == annotation.expected_status:
            result.correct_statuses += 1

    # Unsupported extractions: quotes that exist nowhere in the paper. This is
    # an *independent* re-check: the pipeline filters on quotes already, but a
    # benchmark that trusted the pipeline's own gate could not detect a bug in
    # the gate itself.
    from paperaudit.claims.filter import normalize_text
    from paperaudit.pdf.parse import parse_pdf

    try:
        reparsed = parse_pdf(str(case.paper))
        paper_text = normalize_text("\n".join(p.text for p in reparsed.paragraphs))
    except Exception:
        paper_text = ""
    if paper_text:
        for claim in report.claims:
            if claim.quote and normalize_text(claim.quote) not in paper_text:
                result.unsupported_extracted += 1

    # Evidence-chain completeness.
    for claim in report.claims:
        if claim.status is None:
            result.evidence_complete = False
            break
        if claim.status is MatchStatus.NOT_FOUND:
            if not any(e.kind == "absence" for e in claim.evidence):
                result.evidence_complete = False
                break
        elif not claim.evidence:
            result.evidence_complete = False
            break

    result.numeric_total = len(report.numeric)
    result.numeric_traced = sum(1 for m in report.numeric if m.found)

    # False positives: a "contradicted" verdict on a claim annotated as consistent.
    for extracted_index, annotation_index in pairs:
        claim = by_index.get(extracted_index)
        annotation = case.annotations[annotation_index]
        if claim is None or claim.status is None:
            continue
        if claim.status is MatchStatus.CONTRADICTED:
            result.contradicted += 1
            if annotation.expected_status in {"verified", "partial"}:
                result.false_positives += 1

    return result


def _f1(matched: int, extracted: int, annotated: int) -> float:
    if extracted == 0 or annotated == 0:
        return 0.0
    precision = matched / extracted
    recall = matched / annotated
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _f1_hallucination(matched: int, unsupported: int, annotated: int) -> float:
    """F1 where precision punishes hallucination, not thoroughness.

    The annotations are a sample of the paper's claims, not a census. An
    extraction that surfaces additional real claims is a success; an
    extraction whose quote cannot be found in the paper is a failure. So the
    error count is the number of *unsupported* extractions, not the number of
    unmatched-but-supported ones.
    """
    if annotated == 0:
        return 0.0
    supported = matched + unsupported  # everything extracted is either one or the other
    if supported == 0:
        return 0.0
    precision = (matched) / supported if supported else 0.0
    recall = matched / annotated
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def run_benchmark(
    *,
    subset: str = "all",
    root: str | Path | None = None,
    report_path: str | Path | None = None,
    use_llm: bool = True,
) -> BenchmarkResult:
    """Run the benchmark and return the aggregate result."""
    dataset: Dataset = load_dataset(root)
    dataset = dataset.subset(subset)

    config = load_config()
    if not use_llm:
        config.llm.api_key = ""
        config.llm.base_url = ""

    result = BenchmarkResult()

    with LLMClient(config.llm) as client:
        for case in dataset.cases:
            result.cases.append(evaluate_case(case, client, config))

    total_extracted = sum(c.extracted_claims for c in result.cases)
    total_annotated = sum(c.annotated_claims for c in result.cases)
    total_matched = sum(c.matched_claims for c in result.cases)
    total_judged = sum(c.judged_claims for c in result.cases)
    total_correct = sum(c.correct_statuses for c in result.cases)
    total_numeric = sum(c.numeric_total for c in result.cases)
    total_traced = sum(c.numeric_traced for c in result.cases)
    total_contradicted = sum(c.contradicted for c in result.cases)
    total_false_positives = sum(c.false_positives for c in result.cases)
    total_unsupported = sum(c.unsupported_extracted for c in result.cases)
    ran_cases = [c for c in result.cases if c.ran]

    result.summary = {
        "subset": subset,
        "cases_total": len(result.cases),
        "cases_run": len(ran_cases),
        "cases_failed": len(result.cases) - len(ran_cases),
        "claim_extraction_f1": round(_f1(total_matched, total_extracted, total_annotated), 4),
        "claim_extraction_precision": round(total_matched / total_extracted, 4)
        if total_extracted
        else 0.0,
        "quote_support_rate": round((total_extracted - total_unsupported) / total_extracted, 4)
        if total_extracted
        else 0.0,
        "claim_extraction_recall": round(total_matched / total_annotated, 4)
        if total_annotated
        else 0.0,
        "status_accuracy": round(total_correct / total_judged, 4) if total_judged else 0.0,
        "evidence_chain_complete": all(c.evidence_complete for c in ran_cases)
        if ran_cases
        else False,
        "numeric_recall": round(total_traced / total_numeric, 4) if total_numeric else 0.0,
        "false_positive_rate": round(total_false_positives / total_contradicted, 4)
        if total_contradicted
        else 0.0,
        "targets": {
            "claim_extraction_f1": 0.85,
            "status_accuracy": 0.85,
            "numeric_recall": 0.70,
            "false_positive_rate_max": 0.15,
        },
    }

    if report_path:
        _write_benchmark_report(result, Path(report_path))

    return result


def _write_benchmark_report(result: BenchmarkResult, path: Path) -> None:
    """Write a small self-contained HTML benchmark report."""
    from paperaudit.report.language import lint_report_text

    summary = result.summary
    rows = "\n".join(
        f"<tr><td>{c.case_id}</td>"
        f"<td>{'yes' if c.ran else 'no'}</td>"
        f"<td>{c.extracted_claims}</td>"
        f"<td>{c.matched_claims}</td>"
        f"<td>{c.correct_statuses}/{c.judged_claims}</td>"
        f"<td>{c.numeric_traced}/{c.numeric_total}</td>"
        f"<td>{c.false_positives}</td>"
        f"<td>{c.duration_seconds:.1f}s</td>"
        f"<td>{c.error}</td></tr>"
        for c in result.cases
    )
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>PaperAudit benchmark</title>
<style>
body{{font-family:-apple-system,system-ui,sans-serif;margin:2rem;color:#222}}
table{{border-collapse:collapse;margin-top:1rem;font-size:14px}}
th,td{{border:1px solid #ddd;padding:.4rem .6rem;text-align:left}}
th{{background:#f5f5f5}}
.metrics li{{margin:.2rem 0}}
</style></head><body>
<h1>PaperAudit benchmark</h1>
<ul class="metrics">
<li>Cases run: {summary.get("cases_run", 0)} / {summary.get("cases_total", 0)}</li>
<li>Claim extraction F1: {summary.get("claim_extraction_f1", 0)} (target 0.85)</li>
<li>Status accuracy: {summary.get("status_accuracy", 0)} (target 0.85)</li>
<li>Numeric recall: {summary.get("numeric_recall", 0)} (target 0.70)</li>
<li>False-positive rate: {summary.get("false_positive_rate", 0)} (max 0.15)</li>
<li>Evidence chain complete: {summary.get("evidence_chain_complete", False)}</li>
</ul>
<table><thead><tr><th>Case</th><th>Ran</th><th>Extracted</th><th>Matched</th>
<th>Status</th><th>Numeric</th><th>False pos.</th><th>Time</th><th>Error</th></tr></thead>
<tbody>{rows}</tbody></table>
</body></html>
"""
    violations = lint_report_text(html)
    if violations:
        raise ValueError(f"benchmark report contains forbidden terms: {violations}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
