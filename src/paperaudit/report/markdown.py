"""Stage 4c — a compact Markdown summary of the audit.

The Markdown artefact is the "small" sibling of the HTML report: it carries
the same evidence chain (claim <-> evidence locations) in a form that can be
pasted into an issue, a review or a commit message.

All content that originates from the paper or from the repository is
untrusted: it is masked against the forbidden terms and escaped so that it
cannot break the Markdown table structure.  The rendered document is linted
before it is returned.
"""

from __future__ import annotations

from pathlib import Path

from paperaudit.models import AuditReport, MatchStatus
from paperaudit.report.grade import (
    GRADE_LABELS,
    QUADRANT_LABELS,
    SEVERITY_LABELS,
    STATUS_LABELS,
    finding_quadrant,
)
from paperaudit.report.language import lint_report_text, sanitize_text

__all__ = ["render_markdown", "write_markdown"]


DISCLAIMER_ZH = (
    "本报告仅描述公开材料（论文及其公开代码仓库）的状态，不对作者的行为或意图作出任何指控。"
    "标记为“未在公开材料中找到 / not found”的声明，表示在公开材料中未能定位到对应实现，"
    "并不表示论文的结论不成立。"
)

DISCLAIMER_EN = (
    "This report describes only the state of the public materials (the paper and its public "
    "code repository). It makes no allegation about the authors. A claim marked "
    "“not found in the public materials” means that the corresponding implementation was not "
    "located in the public materials; it does not mean that the paper’s conclusions do not hold."
)


def _text(value: str) -> str:
    """Mask forbidden terms and flatten a value for inline use."""
    clean = sanitize_text(value)
    clean = clean.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    return clean.strip()


def _cell(value: str) -> str:
    """Escape a value so that it cannot break a Markdown table."""
    clean = _text(value)
    clean = clean.replace("\\", "\\\\").replace("|", "\\|")
    return clean


def _code(value: str) -> str:
    """Render a value as inline code."""
    clean = _text(value).replace("`", "'")
    return f"`{clean}`" if clean else "—"


def _number(value: float | None, digits: int = 4) -> str:
    """Format an optional number."""
    if value is None:
        return "—"
    return f"{value:.{digits}f}".rstrip("0").rstrip(".") or "0"


def _locations(evidence: list[str]) -> str:
    """Join evidence locations into one table cell."""
    if not evidence:
        return "—"
    return ", ".join(_code(location) for location in evidence)


def render_markdown(report: AuditReport) -> str:
    """Render ``report`` as a compact Markdown summary.

    Raises :class:`ValueError` when the rendered document contains one of the
    forbidden terms.
    """
    meta = report.meta
    grade_zh, grade_en = GRADE_LABELS[report.grade]
    status_counts = report.status_counts()
    coverage = report.coverage
    total = len(report.claims)

    lines: list[str] = []

    # -- header ---------------------------------------------------------------------
    title = _text(meta.paper_title) or "（未提供论文标题 / no paper title）"
    lines.append("# PaperAudit 审计报告 / Audit Report")
    lines.append("")
    lines.append(f"- **论文 / Paper:** {title}")
    lines.append(f"- **仓库 / Repository:** {_code(meta.repo_url)} @ {_code(meta.repo_commit)}")
    lines.append(f"- **声明签名 / Claims signature:** {_code(meta.claims_signature)}")
    lines.append(
        f"- **工具版本 / Tool version:** {_code(meta.tool_version)} — "
        f"**耗时 / Duration:** {meta.duration_seconds:.2f} s — "
        f"**LLM:** {'可用 / available' if meta.llm_available else '不可用 / not available'}"
    )
    lines.append("")
    lines.append(f"> **免责声明 / Disclaimer:** {DISCLAIMER_ZH}")
    lines.append(">")
    lines.append(f"> {DISCLAIMER_EN}")
    lines.append("")

    # -- grade ---------------------------------------------------------------------
    lines.append("## 判定 / Grade")
    lines.append("")
    lines.append(f"**{grade_zh} / {grade_en}**")
    lines.append("")
    lines.append(_text(report.grade_reason))
    lines.append("")

    # -- overview ------------------------------------------------------------------
    lines.append("## 概览 / Overview")
    lines.append("")
    lines.append("| 指标 / Metric | 值 / Value |")
    lines.append("| --- | --- |")
    lines.append(f"| 声明总数 / Total claims | {total} |")
    for status in MatchStatus:
        zh, en = STATUS_LABELS[status]
        lines.append(f"| {zh} / {en} | {status_counts.get(status.value, 0)} |")
    lines.append(
        "| 带证据的声明 / Claims with evidence | "
        f"{coverage.get('claims_with_evidence_pct', 0.0)}% |"
    )
    lines.append(
        f"| 证据链完整率 / Evidence chain ratio | {coverage.get('evidence_chain_ratio', 0.0)} |"
    )
    lines.append(f"| 反向扫描条目 / Undocumented units | {coverage.get('undocumented_count', 0)} |")
    lines.append(
        f"| 数值溯源 / Numeric traced | {coverage.get('numeric_found', 0)}"
        f"/{coverage.get('numeric_total', 0)} |"
    )
    lines.append("")

    # -- claims --------------------------------------------------------------------
    lines.append("## 声明 / Claims")
    lines.append("")
    lines.append(
        "| ID | 类型 / Kind | 状态 / Status | 置信度 / Confidence | 证据位置 / Evidence locations |"
    )
    lines.append("| --- | --- | --- | --- | --- |")
    for claim in report.claims:
        claim_status = claim.status
        status_text = (
            f"{STATUS_LABELS[claim_status][0]} / {STATUS_LABELS[claim_status][1]}"
            if claim_status is not None
            else "未判定 / Undetermined"
        )
        locations = [evidence.location for evidence in claim.evidence]
        confidence = "—" if claim.confidence is None else f"{claim.confidence:.2f}"
        lines.append(
            f"| {_cell(claim.id)} | {claim.kind.value} | {status_text} | {confidence} | "
            f"{_locations(locations)} |"
        )
    lines.append("")

    # -- reverse scan --------------------------------------------------------------
    lines.append("## 反向扫描 / Reverse scan")
    lines.append("")
    lines.append(
        "未被论文声明覆盖的重要代码单元，按重要度排序。 / Important code units not covered "
        "by any paper claim, most important first."
    )
    lines.append("")
    if report.undocumented:
        lines.append(
            "| 符号 / Symbol | 位置 / Location | 重要度 / Importance | 说明 / Description |"
        )
        lines.append("| --- | --- | --- | --- |")
        for unit in sorted(
            report.undocumented, key=lambda u: (-int(u.importance), u.path, int(u.line))
        ):
            symbol = unit.symbol.name if unit.symbol is not None else ""
            location = f"{unit.path}:{unit.line}" if unit.line else unit.path
            lines.append(
                f"| {_cell(symbol) if symbol else '—'} | {_code(location)} | {unit.importance} | "
                f"{_cell(unit.description) if unit.description else '—'} |"
            )
    else:
        lines.append(
            "没有发现未被声明覆盖的重要代码单元。 / No important code unit is left uncovered "
            "by the paper claims."
        )
    lines.append("")

    # -- numeric trace -------------------------------------------------------------
    lines.append("## 数值溯源 / Numeric trace")
    lines.append("")
    if report.numeric:
        lines.append(
            "| 论文值 / Paper value | 匹配值 / Matched value | 来源 / Source | 偏差 / Delta | "
            "容差 / Tolerance | 尺度调整 / Scale-adjusted |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for numeric_item in report.numeric:
            candidate = numeric_item.candidate
            source = ""
            if candidate is not None:
                source = f"{candidate.path}:{candidate.line}" if candidate.line else candidate.path
            lines.append(
                f"| {_cell(numeric_item.paper_value)} | {_number(numeric_item.value)} | "
                f"{_code(source) if source else '—'} | {_number(numeric_item.delta)} | "
                f"{_number(numeric_item.tolerance)} | "
                f"{'是 / yes' if numeric_item.scale_adjusted else '否 / no'} |"
            )
    else:
        lines.append("没有可溯源的数值。 / No numeric value could be traced.")
    lines.append("")

    # -- health checks -------------------------------------------------------------
    lines.append("## 健康检查 / Health checks")
    lines.append("")
    if report.checks:
        lines.append(
            "| 检查 / Check | 象限 / Quadrant | 严重度 / Severity | 状态 / Status | 标题 / Title |"
        )
        lines.append("| --- | --- | --- | --- | --- |")
        for check in report.checks:
            quadrant = finding_quadrant(check)
            quadrant_label = QUADRANT_LABELS.get(quadrant, ("其他", "Other"))[0]
            severity = SEVERITY_LABELS.get(check.severity.value, check.severity.value)
            lines.append(
                f"| {_cell(check.check)} | {quadrant_label} | {severity} / {check.severity.value} | "
                f"{check.status} | {_cell(check.title)} |"
            )
    else:
        lines.append("没有健康检查结果。 / No health check result is available.")
    lines.append("")

    # -- appendix ------------------------------------------------------------------
    lines.append("## 附录 / Appendix")
    lines.append("")
    lines.append(f"- **声明签名 / Claims signature:** {_code(meta.claims_signature)}")
    lines.append(f"- **论文 SHA-256:** {_code(meta.paper_sha256)}")
    lines.append(f"- **仓库 / Repository:** {_code(meta.repo_url)} @ {_code(meta.repo_commit)}")
    lines.append(f"- **抽取器版本 / Extractor version:** {_code(meta.extractor_version)}")
    lines.append(f"- **LLM 调用次数 / LLM calls:** {len(meta.llm_calls)}")
    lines.append("")
    if meta.llm_calls:
        lines.append(
            "| 用途 / Purpose | 模型 / Model | 提示版本 / Prompt version | 输入 SHA-256 | "
            "输入 tokens | 输出 tokens |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for call in meta.llm_calls:
            lines.append(
                f"| {_cell(call.purpose)} | {_cell(call.model)} | {_cell(call.prompt_version)} | "
                f"{_code(call.input_sha256)} | "
                f"{'—' if call.prompt_tokens is None else call.prompt_tokens} | "
                f"{'—' if call.completion_tokens is None else call.completion_tokens} |"
            )
        lines.append("")

    document = "\n".join(lines).rstrip() + "\n"

    found = lint_report_text(document)
    if found:
        raise ValueError("rendered Markdown report contains forbidden term(s): " + ", ".join(found))
    return document


def write_markdown(report: AuditReport, path: str | Path) -> Path:
    """Render ``report`` and write the Markdown summary to ``path`` (UTF-8)."""
    target = Path(path)
    if target.parent and not target.parent.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_markdown(report), encoding="utf-8")
    return target
