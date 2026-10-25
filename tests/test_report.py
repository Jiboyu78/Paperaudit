"""Tests for :mod:`paperaudit.report`.

The report is the user-facing artefact of an academic-integrity tool, so the
tests check two things at once: that the artefact is complete and usable
(evidence chain, interactivity, offline self-containment) and that it never
uses the wording the project forbids.
"""

from __future__ import annotations

import json

import pytest

from paperaudit.models import (
    AuditReport,
    CheckFinding,
    Claim,
    ClaimKind,
    Evidence,
    MatchStatus,
    ReportMeta,
    ReproGrade,
    Severity,
    Undocumented,
)
from paperaudit.report import (
    build_report,
    evidence_chain_complete,
    grade_report,
    lint_report_text,
    render_html,
    render_json,
    render_markdown,
    write_html,
    write_json,
    write_markdown,
)
from paperaudit.report import html as html_module
from paperaudit.report import markdown as markdown_module
from paperaudit.report.language import FORBIDDEN_TERMS, scan_forbidden_terms

# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------


def _claim(
    index: int,
    status: MatchStatus,
    *,
    falsifiable: bool = True,
    evidence: list[Evidence] | None = None,
) -> Claim:
    """A minimal claim with the given status."""
    if evidence is None:
        evidence = [
            Evidence(
                kind="absence" if status == MatchStatus.NOT_FOUND else "code",
                path="src/module.py",
                line_start=1,
                snippet="x = 1",
                via="symbol:x",
            )
        ]
    return Claim(
        id=f"K{index}",
        kind=ClaimKind.EQUATION,
        text="a small claim",
        quote="a small claim",
        page=1,
        locator={"section": "3.1 Method"},
        status=status,
        confidence=0.8,
        falsifiable=falsifiable,
        evidence=evidence,
    )


def _report(
    statuses: list[MatchStatus],
    *,
    checks: list[CheckFinding] | None = None,
) -> AuditReport:
    """A report built from the given claim statuses."""
    if checks is None:
        checks = [
            CheckFinding(
                check="data_availability",
                severity=Severity.HIGH,
                status="pass",
                title="data is published",
            ),
            CheckFinding(
                check="seed_control",
                severity=Severity.MEDIUM,
                status="pass",
                title="seeds are pinned",
            ),
            CheckFinding(
                check="evaluation_script",
                severity=Severity.LOW,
                status="pass",
                title="evaluation script present",
            ),
        ]
    return build_report(
        meta=ReportMeta(paper_title="Example Paper", repo_url="https://example.invalid/repo"),
        claims=[_claim(i, status) for i, status in enumerate(statuses, start=1)],
        undocumented=[],
        numeric=[],
        checks=checks,
    )


# --------------------------------------------------------------------------------------
# the wording policy
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("term", ["造假", "欺骗", "虚假", "伪造", "作弊"])
def test_linter_detects_chinese_terms(term: str) -> None:
    assert scan_forbidden_terms(f"该声明与{term}无关") == [term]


@pytest.mark.parametrize(
    "term",
    ["fraud", "fraudulent", "fake", "falsification", "misconduct", "cheating", "plagiarism"],
)
def test_linter_detects_english_terms(term: str) -> None:
    assert scan_forbidden_terms(f"this looks like {term} to me") == [term]


def test_linter_is_case_insensitive() -> None:
    assert scan_forbidden_terms("Fake") == ["fake"]
    assert scan_forbidden_terms("PLAGIARISM") == ["plagiarism"]


def test_linter_allows_the_permitted_framing() -> None:
    text = (
        "该声明与公开材料不一致 / not found in the public materials / "
        "the state of the public materials / falsifiable claims"
    )
    assert scan_forbidden_terms(text) == []
    assert lint_report_text(text) == []


def test_forbidden_terms_list_is_complete() -> None:
    for term in ("造假", "欺骗", "虚假", "伪造", "作弊", "fraud", "fake", "plagiarism"):
        assert term in FORBIDDEN_TERMS


def test_linter_reports_the_most_specific_term() -> None:
    assert scan_forbidden_terms("fraudulent") == ["fraudulent"]


# --------------------------------------------------------------------------------------
# the HTML report
# --------------------------------------------------------------------------------------


def test_render_html_is_a_single_self_contained_document(sample_report: AuditReport) -> None:
    html = render_html(sample_report)

    assert html.lstrip().startswith("<!DOCTYPE html>")
    assert "<html" in html and "</html>" in html
    assert "<style>" in html
    assert "<script>" in html

    # No external resource of any kind.
    assert 'src="http' not in html
    assert "src='http" not in html
    assert 'href="http' not in html
    assert "href='http" not in html
    assert "<script src" not in html
    assert "<link " not in html
    assert "@import" not in html
    assert "url(http" not in html
    assert "<img" not in html
    assert "fetch(" not in html
    assert "XMLHttpRequest" not in html


def test_render_html_contains_the_expected_sections(sample_report: AuditReport) -> None:
    html = render_html(sample_report)

    for marker in (
        "免责声明",
        "Disclaimer",
        "判定结果",
        "声明 / Claims",
        "证据 / Evidence",
        "反向扫描",
        "数值溯源",
        "复现健康检查",
        "附录",
        "冻结的声明清单",
        "LLM 调用日志",
    ):
        assert marker in html, marker


def test_render_html_contains_the_claim_ids(sample_report: AuditReport) -> None:
    html = render_html(sample_report)
    for claim in sample_report.claims:
        assert claim.id in html
        assert claim.text in html


def test_render_html_shows_the_header_provenance(sample_report: AuditReport) -> None:
    html = render_html(sample_report)
    meta = sample_report.meta

    assert meta.paper_title in html
    assert meta.repo_url in html
    assert meta.repo_commit in html
    assert meta.claims_signature in html
    assert meta.tool_version in html
    assert "12.50 s" in html
    assert "可用 / available" in html
    # The signature of the LLM calls is part of the appendix.
    assert meta.llm_calls[0].input_sha256 in html
    assert meta.llm_calls[0].prompt_version in html


def test_render_html_is_interactive(sample_report: AuditReport) -> None:
    html = render_html(sample_report)

    assert "window.__PAPERAUDIT__" in html
    assert 'data-claim-id="C1"' in html
    assert "evidence-panel" in html
    assert "claim-list" in html
    assert "addEventListener" in html
    # The evidence of the first claim is available to the embedded script.
    assert "src/model.py" in html
    assert "symbol:compute_loss" in html


def test_render_html_groups_the_claims_by_section(sample_report: AuditReport) -> None:
    html = render_html(sample_report)
    assert "3.1 Method" in html
    assert "3.2 Training" in html


def test_render_html_has_no_forbidden_term(sample_report: AuditReport) -> None:
    html = render_html(sample_report)
    assert lint_report_text(html) == []


def test_render_html_escapes_untrusted_content(sample_report: AuditReport) -> None:
    hostile = _claim(1, MatchStatus.VERIFIED)
    hostile.text = '<script>alert("x")</script>'
    hostile.quote = "<img src=x onerror=alert(1)>"
    report = build_report(
        meta=sample_report.meta,
        claims=[hostile],
        undocumented=[],
        numeric=[],
        checks=sample_report.checks,
    )

    html = render_html(report)
    assert "<script>alert(" not in html
    assert "<img src=x" not in html
    assert "&lt;script&gt;" in html


def test_render_html_masks_forbidden_terms_in_quoted_material(
    sample_report: AuditReport,
) -> None:
    hostile = _claim(1, MatchStatus.VERIFIED)
    hostile.text = "the FakeNews dataset is used for training"
    report = build_report(
        meta=sample_report.meta,
        claims=[hostile],
        undocumented=[],
        numeric=[],
        checks=sample_report.checks,
    )

    html = render_html(report)
    assert lint_report_text(html) == []
    assert "dataset is used for training" in html


def test_render_html_raises_when_the_linter_finds_a_term(
    sample_report: AuditReport, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(html_module, "lint_report_text", lambda text: ["fake"])
    with pytest.raises(ValueError, match="forbidden"):
        render_html(sample_report)


# --------------------------------------------------------------------------------------
# the Markdown report
# --------------------------------------------------------------------------------------


def test_render_markdown_contains_the_grade_and_the_signature(
    sample_report: AuditReport,
) -> None:
    markdown = render_markdown(sample_report)

    assert "# PaperAudit" in markdown
    assert "声明签名 / Claims signature" in markdown
    assert sample_report.meta.claims_signature in markdown
    assert "有条件可复现" in markdown or "基于公开材料不可复现" in markdown
    assert "Conditionally reproducible" in markdown or "Not reproducible" in markdown


def test_render_markdown_contains_all_sections(sample_report: AuditReport) -> None:
    markdown = render_markdown(sample_report)

    for marker in (
        "免责声明",
        "Disclaimer",
        "## 判定 / Grade",
        "## 概览 / Overview",
        "## 声明 / Claims",
        "## 反向扫描 / Reverse scan",
        "## 数值溯源 / Numeric trace",
        "## 健康检查 / Health checks",
        "## 附录 / Appendix",
    ):
        assert marker in markdown, marker


def test_render_markdown_contains_the_evidence_chain(sample_report: AuditReport) -> None:
    markdown = render_markdown(sample_report)

    for claim in sample_report.claims:
        assert claim.id in markdown
    assert "src/model.py:10-14" in markdown
    assert "configs/train.yaml:42" in markdown
    assert "results/main.csv:12" in markdown


def test_render_markdown_has_no_forbidden_term(sample_report: AuditReport) -> None:
    assert lint_report_text(render_markdown(sample_report)) == []


def test_render_markdown_raises_when_the_linter_finds_a_term(
    sample_report: AuditReport, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(markdown_module, "lint_report_text", lambda text: ["fake"])
    with pytest.raises(ValueError, match="forbidden"):
        render_markdown(sample_report)


def test_render_markdown_escapes_table_separators() -> None:
    hostile = Undocumented(
        path="src/a.py",
        line=3,
        description="a | b | c",
        importance=10,
    )
    report = build_report(
        meta=ReportMeta(),
        claims=[_claim(1, MatchStatus.VERIFIED)],
        undocumented=[hostile],
        numeric=[],
        checks=[],
    )
    markdown = render_markdown(report)
    assert "a \\| b \\| c" in markdown
    assert "| a | b | c |" not in markdown


# --------------------------------------------------------------------------------------
# the JSON report and the writers
# --------------------------------------------------------------------------------------


def test_render_json_round_trips(sample_report: AuditReport) -> None:
    payload = json.loads(render_json(sample_report))
    assert payload["grade"] == sample_report.grade.value
    assert len(payload["claims"]) == len(sample_report.claims)
    assert payload["meta"]["claims_signature"] == sample_report.meta.claims_signature


def test_writers_create_the_files(
    sample_report: AuditReport, tmp_path: pytest.TempPathFactory
) -> None:
    html_path = write_html(sample_report, tmp_path / "report.html")
    markdown_path = write_markdown(sample_report, tmp_path / "report.md")
    json_path = write_json(sample_report, tmp_path / "report.json")

    assert html_path.exists() and html_path.read_text(encoding="utf-8").startswith("<!DOCTYPE")
    assert markdown_path.exists() and "PaperAudit" in markdown_path.read_text(encoding="utf-8")
    assert json_path.exists() and json.loads(json_path.read_text(encoding="utf-8"))


def test_writers_create_missing_directories(
    sample_report: AuditReport, tmp_path: pytest.TempPathFactory
) -> None:
    target = tmp_path / "nested" / "dir" / "report.html"
    assert write_html(sample_report, target) == target
    assert target.exists()


# --------------------------------------------------------------------------------------
# grading
# --------------------------------------------------------------------------------------


def test_grade_without_claims_is_undetermined() -> None:
    grade, reason = grade_report(_report([]))
    assert grade == ReproGrade.UNDETERMINED
    assert "no claims to evaluate" in reason


def test_grade_all_verified_is_reproducible() -> None:
    grade, reason = grade_report(_report([MatchStatus.VERIFIED] * 3))
    assert grade == ReproGrade.REPRODUCIBLE
    assert "公开材料" in reason
    assert lint_report_text(reason) == []


def test_grade_one_contradicted_claim_is_not_reproducible() -> None:
    grade, reason = grade_report(_report([MatchStatus.VERIFIED, MatchStatus.CONTRADICTED]))
    assert grade == ReproGrade.NOT_REPRODUCIBLE
    assert "K2" in reason


def test_grade_many_not_found_claims_is_not_reproducible() -> None:
    grade, reason = grade_report(_report([MatchStatus.NOT_FOUND] * 3 + [MatchStatus.VERIFIED]))
    assert grade == ReproGrade.NOT_REPRODUCIBLE
    assert "K1" in reason and "K3" in reason


def test_grade_with_exactly_twenty_percent_not_found_stays_conditional() -> None:
    grade, _ = grade_report(
        _report(
            [
                MatchStatus.VERIFIED,
                MatchStatus.VERIFIED,
                MatchStatus.PARTIAL,
                MatchStatus.UNVERIFIABLE,
                MatchStatus.NOT_FOUND,
            ]
        )
    )
    assert grade == ReproGrade.CONDITIONALLY_REPRO


def test_grade_with_a_failed_high_severity_check_is_not_reproducible() -> None:
    checks = [
        CheckFinding(
            check="data_leakage",
            severity=Severity.HIGH,
            status="fail",
            title="the evaluation split is part of the training set",
        ),
        CheckFinding(
            check="data_availability",
            severity=Severity.HIGH,
            status="pass",
            title="data is published",
        ),
    ]
    grade, reason = grade_report(_report([MatchStatus.VERIFIED] * 3, checks=checks))
    assert grade == ReproGrade.NOT_REPRODUCIBLE
    assert "data_leakage" in reason


def test_grade_mixed_claims_is_conditionally_reproducible() -> None:
    grade, reason = grade_report(
        _report(
            [
                MatchStatus.VERIFIED,
                MatchStatus.VERIFIED,
                MatchStatus.PARTIAL,
                MatchStatus.UNVERIFIABLE,
                MatchStatus.NOT_FOUND,
            ]
        )
    )
    assert grade == ReproGrade.CONDITIONALLY_REPRO
    assert lint_report_text(reason) == []


def test_grade_never_uses_a_forbidden_term() -> None:
    for statuses in (
        [],
        [MatchStatus.VERIFIED],
        [MatchStatus.PARTIAL],
        [MatchStatus.CONTRADICTED],
        [MatchStatus.NOT_FOUND],
        [MatchStatus.UNVERIFIABLE],
    ):
        _, reason = grade_report(_report(statuses))
        assert lint_report_text(reason) == []


def test_grade_labels_are_bilingual() -> None:
    from paperaudit.report.grade import GRADE_LABELS

    assert GRADE_LABELS[ReproGrade.REPRODUCIBLE] == ("可复现", "Reproducible")
    assert GRADE_LABELS[ReproGrade.CONDITIONALLY_REPRO] == (
        "有条件可复现",
        "Conditionally reproducible",
    )
    assert GRADE_LABELS[ReproGrade.NOT_REPRODUCIBLE] == (
        "基于公开材料不可复现",
        "Not reproducible from public materials",
    )
    assert GRADE_LABELS[ReproGrade.UNDETERMINED] == ("无法判定", "Undetermined")


# --------------------------------------------------------------------------------------
# the evidence chain invariant
# --------------------------------------------------------------------------------------


def test_evidence_chain_of_the_sample_report_is_complete(sample_report: AuditReport) -> None:
    assert evidence_chain_complete(sample_report) is True


def test_evidence_chain_requires_an_absence_evidence_for_not_found(
    sample_report: AuditReport,
) -> None:
    broken = _claim(1, MatchStatus.NOT_FOUND, evidence=[Evidence(kind="code", path="src/a.py")])
    report = build_report(
        meta=sample_report.meta,
        claims=[broken],
        undocumented=[],
        numeric=[],
        checks=sample_report.checks,
    )
    assert evidence_chain_complete(report) is False


def test_evidence_chain_requires_an_evidence_for_other_statuses(
    sample_report: AuditReport,
) -> None:
    broken = _claim(1, MatchStatus.VERIFIED, evidence=[])
    report = build_report(
        meta=sample_report.meta,
        claims=[broken],
        undocumented=[],
        numeric=[],
        checks=sample_report.checks,
    )
    assert evidence_chain_complete(report) is False


def test_build_report_computes_the_coverage(sample_report: AuditReport) -> None:
    coverage = sample_report.coverage

    assert coverage["total_claims"] == 5
    assert coverage["status_counts"]["verified"] == 1
    assert coverage["status_counts"]["partial"] == 1
    assert coverage["status_counts"]["contradicted"] == 1
    assert coverage["status_counts"]["not_found"] == 1
    assert coverage["status_counts"]["unverifiable"] == 1
    assert coverage["kind_counts"]["equation"] == 2
    assert coverage["kind_counts"]["parameter"] == 1
    assert coverage["kind_counts"]["experiment"] == 1
    assert coverage["kind_counts"]["dataflow"] == 1
    assert coverage["claims_with_evidence"] == 5
    assert coverage["claims_with_evidence_pct"] == 100.0
    assert coverage["evidence_chain_ratio"] == 1.0
    assert coverage["evidence_chain_complete"] is True
    assert coverage["undocumented_count"] == 2
    assert coverage["numeric_total"] == 3
    assert coverage["numeric_found"] == 2
    assert coverage["checks_total"] == 5


def test_build_report_assigns_the_grade(sample_report: AuditReport) -> None:
    assert sample_report.grade == ReproGrade.NOT_REPRODUCIBLE
    assert sample_report.grade_reason
    assert lint_report_text(sample_report.grade_reason) == []
