"""The audit pipeline.

Four stages, with a hard boundary between the first and the second:

======  ==============================  =========================================
Stage   Input                          Output
======  ==============================  =========================================
1       the PDF only                    a signed, frozen claim set
2       the repository only             a deterministic repo-map and indexes
3       the frozen claim set + stage 2  forward / reverse / numeric comparison
4       the results of stage 3          health checks, grade, report
======  ==============================  =========================================

Stage 1 never sees the repository and stage 2 never sees the paper. The frozen
claim set is the only channel between them, which is what prevents the audit
from "discovering" whatever the code happens to do and calling it consistent.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from paperaudit.checks.data import check_data_availability
from paperaudit.checks.eval import check_evaluation
from paperaudit.checks.leakage import check_leakage
from paperaudit.checks.seeds import check_seeds
from paperaudit.claims.extract import extract_claims
from paperaudit.claims.filter import filter_candidates
from paperaudit.claims.freeze import file_sha256, freeze_claims, save_frozen
from paperaudit.claims.local import check_local, extract_local
from paperaudit.compare.coverage import compute_coverage
from paperaudit.compare.forward import compare_all
from paperaudit.compare.numeric import match_numeric, trace_claim_numbers
from paperaudit.compare.reverse import reverse_scan
from paperaudit.config import AuditConfig, LLMConfig
from paperaudit.llm.client import LLMClient
from paperaudit.models import (
    AuditReport,
    CheckFinding,
    Claim,
    Evidence,
    MatchStatus,
    NumericCandidate,
    NumericMatch,
    RepoMap,
    ReportMeta,
    Undocumented,
)
from paperaudit.pdf.parse import parse_pdf
from paperaudit.repo.cloner import clone_repo
from paperaudit.repo.index import SymbolIndex, TextIndex, build_text_index
from paperaudit.repo.mapper import build_repo_map
from paperaudit.repo.results import extract_config_numbers, extract_numbers
from paperaudit.report.grade import grade_report
from paperaudit.report.html import render_html
from paperaudit.report.json_report import render_json
from paperaudit.report.markdown import render_markdown

logger = logging.getLogger(__name__)

EXTRACTOR_VERSION = "0.2.0"


@dataclass(slots=True)
class Stage1Result:
    """Output of the isolated paper stage."""

    claims: list[Claim] = field(default_factory=list)
    signature: str = ""
    frozen_path: Path | None = None
    paper_sha256: str = ""
    paper_title: str = ""
    degraded: bool = False
    message: str = ""


@dataclass(slots=True)
class Stage2Result:
    """Output of the deterministic repository stage."""

    repo_map: RepoMap = field(default_factory=RepoMap)
    index: SymbolIndex | None = None
    text_index: TextIndex | None = None
    repo_root: str = ""
    numeric_candidates: list[NumericCandidate] = field(default_factory=list)
    degraded: bool = False
    message: str = ""


def run_stage1(
    paper_path: str | Path,
    client: LLMClient,
    config: AuditConfig,
    *,
    claims_out: str | Path | None = None,
) -> Stage1Result:
    """Parse the paper, extract claims, filter them, and freeze the result."""
    result = Stage1Result()

    paper = parse_pdf(paper_path)
    result.paper_sha256 = paper.sha256
    result.paper_title = paper.title

    if config.offline or not client.available():
        claims = extract_local(paper, config.max_claim_count)
        result.degraded = True
        result.message = "Local extraction only. Limited to explicit settings, resize calls and top-1 results. No semantic review."
    else:
        extraction = extract_claims(paper, client)
        if extraction.degraded:
            result.degraded = True
            result.message = extraction.error
            logger.warning("stage 1 degraded: %s", extraction.error)
            if not extraction.candidates:
                return result

        claims, stats = filter_candidates(
            extraction.candidates,
            paper,
            min_claims=config.min_claim_count,
            max_claims=config.max_claim_count,
            dedupe_threshold=config.dedupe_threshold,
        )
        logger.info(
            "stage 1: %d candidates -> %d claims (quotes rejected: %d, motivational: %d, "
            "duplicates: %d)",
            stats.input_count,
            stats.kept,
            stats.dropped_unverifiable_quote,
            stats.dropped_motivational,
            stats.dropped_duplicate,
        )

    frozen = freeze_claims(
        claims,
        paper_sha256=paper.sha256,
        paper_title=paper.title,
        extractor_version=EXTRACTOR_VERSION,
    )

    if claims_out:
        result.frozen_path = save_frozen(frozen, claims_out)
    else:
        result.frozen_path = None

    result.signature = frozen.signature
    result.claims = [c.model_copy(deep=True) for c in frozen.claims]
    return result


def run_stage2(
    repo_source: str,
    config: AuditConfig,
    *,
    workdir: str | Path | None = None,
) -> Stage2Result:
    """Clone (if needed) and deterministically map the repository."""
    result = Stage2Result()

    temp_dir: Path | None = None

    if Path(repo_source).is_dir():
        repo_root = str(Path(repo_source).resolve())
    else:
        if config.offline:
            raise ValueError("Offline mode requires a local repository directory")
        target = Path(workdir) / "repo" if workdir else Path("./paperaudit-repo").resolve()
        clone = clone_repo(repo_source, target)
        if not clone.ok:
            result.degraded = True
            result.message = clone.error or "clone failed"
            logger.error("stage 2: %s", result.message)
            return result
        repo_root = str(clone.path)
        temp_dir = Path(clone.path)

    result.repo_root = repo_root
    repo_map = build_repo_map(
        repo_root,
        max_files=config.max_files_scanned,
        max_file_bytes=config.max_file_bytes,
    )
    result.repo_map = repo_map

    try:
        result.index = SymbolIndex.from_symbols(repo_map.symbols)
    except Exception as exc:
        logger.warning("symbol index unavailable: %s", exc)
        result.degraded = True
        result.message = f"symbol index unavailable: {exc}"
        result.index = SymbolIndex.from_symbols([])

    try:
        result.text_index = build_text_index(repo_root, repo_map.files)
    except Exception as exc:
        logger.warning("text index unavailable: %s", exc)
        result.degraded = True
        result.message = f"text index unavailable: {exc}"
        result.text_index = build_text_index(repo_root, {})

    # Numeric candidates: results and logs first, then defaults in code/config.
    candidates: list[NumericCandidate] = []
    for rel_path in repo_map.result_files:
        candidates.extend(extract_numbers(Path(repo_root) / rel_path))
    for rel_path in repo_map.configs:
        candidates.extend(extract_config_numbers(Path(repo_root) / rel_path))
    result.numeric_candidates = candidates

    _ = temp_dir
    return result


def run_stage3(
    claims: list[Claim],
    stage2: Stage2Result,
    client: LLMClient,
    config: AuditConfig,
    *,
    progress: object | None = None,
) -> tuple[list[Claim], list[Undocumented], list[NumericMatch]]:
    """Compare the frozen claims against the repository.

    Returns ``(claims, undocumented, numeric_matches)``.
    """
    repo_map = stage2.repo_map
    if config.offline:
        client = LLMClient(LLMConfig(api_key="", base_url=""))
    local = [c for c in claims if "rule" in c.locator]
    for c in local:
        check_local(c, Path(stage2.repo_root).resolve(), repo_map, stage2.numeric_candidates)

    forward_results = compare_all(
        [c for c in claims if c not in local],
        repo_map,
        stage2.index or SymbolIndex.from_symbols([]),
        stage2.text_index or build_text_index(stage2.repo_root, {}),
        stage2.repo_root,
        client,
        max_candidates=config.max_candidates_per_claim,
        progress=progress,
    )

    by_id = {result.claim_id: result for result in forward_results}
    for claim in claims:
        if claim in local:
            continue
        outcome = by_id.get(claim.id)
        if outcome is None:
            claim.status = MatchStatus.UNVERIFIABLE
            continue
        claim.status = outcome.status
        claim.confidence = outcome.confidence
        claim.evidence = list(outcome.evidence)
        claim.reasoning = outcome.reasoning
        claim.reachability = outcome.reachability

    reverse = reverse_scan(repo_map, claims, client, stage2.repo_root)
    undocumented = list(reverse.undocumented)

    numeric_matches: list[NumericMatch] = []
    for claim in claims:
        if claim in local:
            if claim.locator["rule"] == "top1":
                numeric_matches.append(
                    match_numeric(
                        str(claim.locator["value"]),
                        [
                            n
                            for n in stage2.numeric_candidates
                            if n.context.partition("=")[0].lower() in claim.search_keys
                            and n.origin == "result_file"
                        ],
                    )
                )
            continue
        if claim.kind.value not in {"experiment", "parameter"}:
            continue
        numeric_matches.extend(
            trace_claim_numbers(
                f"{claim.text} {claim.quote}",
                stage2.numeric_candidates,
            )
        )

    return claims, undocumented, numeric_matches


def run_stage4(
    claims: list[Claim],
    undocumented: list[Undocumented],
    numeric_matches: list[NumericMatch],
    stage2: Stage2Result,
    meta: ReportMeta,
) -> AuditReport:
    """Run the health checks and assemble the report."""
    checks: list[CheckFinding] = []
    checks.extend(check_data_availability(stage2.repo_map, stage2.repo_root))
    checks.extend(check_seeds(stage2.repo_map, stage2.repo_root))
    checks.extend(check_evaluation(stage2.repo_map, stage2.repo_root))
    checks.extend(check_leakage(stage2.repo_map, stage2.repo_root))

    coverage = compute_coverage(claims, undocumented)

    report = AuditReport(
        meta=meta,
        claims=list(claims),
        undocumented=list(undocumented),
        numeric=list(numeric_matches),
        checks=checks,
        coverage=coverage,
    )
    grade, reason = grade_report(report)
    report.grade = grade
    report.grade_reason = reason
    return report


def run_audit(
    paper_path: str | Path,
    repo_source: str,
    client: LLMClient,
    config: AuditConfig,
    *,
    claims_out: str | Path | None = None,
    out_dir: str | Path | None = None,
    formats: tuple[str, ...] = ("html", "json", "md"),
    workdir: str | Path | None = None,
    progress: object | None = None,
) -> AuditReport:
    """Run the full four-stage audit."""
    started = time.monotonic()
    start_iso = datetime.now(UTC).isoformat()

    stage1 = run_stage1(paper_path, client, config, claims_out=claims_out)
    stage2 = run_stage2(repo_source, config, workdir=workdir)

    meta = ReportMeta(
        started_at=start_iso,
        paper_path=str(paper_path),
        paper_sha256=stage1.paper_sha256,
        paper_title=stage1.paper_title,
        repo_url=repo_source,
        repo_commit=stage2.repo_map.commit,
        extractor_version=EXTRACTOR_VERSION,
        llm_calls=list(client.calls),
        llm_available=not config.offline and client.available(),
    )
    if stage1.degraded:
        meta.notes.append(stage1.message)
    if stage2.degraded and stage2.message:
        meta.notes.append(stage2.message)

    claims, undocumented, numeric_matches = run_stage3(
        stage1.claims, stage2, client, config, progress=progress
    )

    meta.llm_calls = list(client.calls)
    report = run_stage4(claims, undocumented, numeric_matches, stage2, meta)
    report.meta.claims_signature = stage1.signature
    report.meta.finished_at = datetime.now(UTC).isoformat()
    report.meta.duration_seconds = round(time.monotonic() - started, 2)

    if out_dir:
        write_outputs(report, out_dir, formats=formats)

    return report


def write_outputs(
    report: AuditReport,
    out_dir: str | Path,
    *,
    formats: tuple[str, ...] = ("html", "json", "md"),
) -> dict[str, Path]:
    """Write the report in the requested formats."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    if "html" in formats:
        path = target / "audit-report.html"
        path.write_text(render_html(report), encoding="utf-8")
        written["html"] = path
    if "json" in formats:
        path = target / "audit-report.json"
        path.write_text(render_json(report), encoding="utf-8")
        written["json"] = path
    if "md" in formats:
        path = target / "audit-report.md"
        path.write_text(render_markdown(report), encoding="utf-8")
        written["md"] = path

    return written


__all__ = [
    "Evidence",
    "Stage1Result",
    "Stage2Result",
    "file_sha256",
    "match_numeric",
    "run_audit",
    "run_stage1",
    "run_stage2",
    "run_stage3",
    "run_stage4",
    "write_outputs",
]
