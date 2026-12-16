"""Command-line interface.

The CLI is the primary interface of the project: it is what a reviewer, a
graduate student, or a CI job actually calls.

Commands
--------
``audit``          run the full four-stage audit
``extract``        extract and freeze claims only (never touches the repository)
``compare``        compare a frozen claim set against a repository
``numeric``        trace the paper's numbers only
``reverse``        run the reverse (code -> claims) scan only
``verify-freeze``  check a frozen claim set's signature
``bench``          evaluate the project against its benchmark set
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from paperaudit.config import load_config
from paperaudit.llm.client import LLMClient
from paperaudit.models import AuditReport, MatchStatus, NumericCandidate, NumericMatch
from paperaudit.pipeline import (
    EXTRACTOR_VERSION,
    run_audit,
    run_stage1,
    run_stage2,
    run_stage3,
    run_stage4,
    write_outputs,
)

console = Console()
error_console = Console(stderr=True)


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=error_console, rich_tracebacks=True, show_path=False)],
    )


def _client(config: object) -> LLMClient:
    return LLMClient(config.llm)  # type: ignore[attr-defined]


def _print_claim_table(report: AuditReport) -> None:
    table = Table(title="Claim comparison", show_lines=False)
    table.add_column("ID", style="bold", no_wrap=True)
    table.add_column("Kind", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Conf", justify="right", no_wrap=True)
    table.add_column("Evidence", no_wrap=True)
    table.add_column("Claim", overflow="fold")

    style = {
        MatchStatus.VERIFIED.value: "green",
        MatchStatus.PARTIAL.value: "yellow",
        MatchStatus.CONTRADICTED.value: "red",
        MatchStatus.NOT_FOUND.value: "dim",
        MatchStatus.UNVERIFIABLE.value: "blue",
    }

    for claim in report.claims:
        status = claim.status.value if claim.status else "-"
        locations = ", ".join(e.location for e in claim.evidence[:2] if e.kind != "absence")
        if not locations:
            locations = "(absence recorded)" if claim.evidence else "(none)"
        table.add_row(
            claim.id,
            claim.kind.value,
            f"[{style.get(status, 'white')}]{status}[/]",
            f"{claim.confidence:.2f}" if claim.confidence is not None else "-",
            locations,
            claim.text,
        )
    console.print(table)


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(package_name="paperaudit", prog_name="paperaudit")
@click.option("-v", "--verbose", is_flag=True, help="Verbose logging.")
def main(verbose: bool) -> None:
    """Audit the alignment between a paper's claims and its code."""
    _setup_logging(verbose)


@main.command()
@click.option(
    "--paper",
    "paper_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="Path to the paper PDF.",
)
@click.option(
    "--repo", "repo_source", required=True, help="Repository URL or path to a local checkout."
)
@click.option(
    "--out",
    "out_dir",
    type=click.Path(file_okay=False),
    default=None,
    help="Directory to write the report into.",
)
@click.option(
    "--claims-out",
    type=click.Path(dir_okay=False),
    default=None,
    help="Write the frozen claim set here.",
)
@click.option(
    "--format",
    "formats",
    multiple=True,
    type=click.Choice(["html", "json", "md"]),
    default=("html", "json", "md"),
    help="Output formats (repeatable).",
)
@click.option("--offline", is_flag=True, help="Never contact the network; LLM stages degrade.")
@click.option(
    "--max-candidates",
    type=int,
    default=None,
    help="Maximum candidates handed to the semantic matcher per claim.",
)
def audit(
    paper_path: str,
    repo_source: str,
    out_dir: str | None,
    claims_out: str | None,
    formats: tuple[str, ...],
    offline: bool,
    max_candidates: int | None,
) -> None:
    """Run the full audit of a paper against its repository."""
    config = load_config()
    config.offline = offline
    if offline:
        config.llm.api_key = ""
    if offline and not Path(repo_source).is_dir():
        raise click.UsageError("Offline mode requires a local repository directory")
    if max_candidates is not None:
        config.max_candidates_per_claim = max_candidates

    if not config.llm.is_configured() and not offline:
        error_console.print(
            "[yellow]No LLM endpoint is configured.[/] Set PAPERAUDIT_LLM_BASE_URL and "
            "PAPERAUDIT_LLM_API_KEY (or ANTHROPIC_BASE_URL / ANTHROPIC_AUTH_TOKEN).\n"
            "Local extraction covers explicit settings and selected results. "
            "Semantic matching is disabled."
        )

    with _client(config) as client:
        report = run_audit(
            paper_path,
            repo_source,
            client,
            config,
            claims_out=claims_out,
            out_dir=out_dir,
            formats=formats,
        )

    if not report.claims:
        error_console.print("[yellow]No supported claims extracted. This audit is inconclusive.[/]")
    _print_claim_table(report)
    console.print()
    console.print(f"[bold]Grade:[/] {report.grade.value} — {report.grade_reason}")
    if report.coverage:
        console.print(f"[bold]Coverage:[/] {json.dumps(report.coverage.get('status_counts', {}))}")
    if out_dir:
        console.print(f"[green]Report written to[/] {out_dir}")

    if report.grade.value == "not_reproducible":
        sys.exit(2)


@main.command()
@click.option("--paper", "paper_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--out",
    "claims_out",
    required=True,
    type=click.Path(dir_okay=False),
    help="Where to write the frozen claim set.",
)
@click.option("--offline", is_flag=True)
def extract(paper_path: str, claims_out: str, offline: bool) -> None:
    """Extract and freeze the claims of a paper (never touches the repository)."""
    config = load_config()
    config.offline = offline
    if offline:
        config.llm.api_key = ""

    with _client(config) as client:
        result = run_stage1(paper_path, client, config, claims_out=claims_out)

    if result.degraded and not result.claims:
        error_console.print(f"[red]{result.message}[/]")
        sys.exit(1)

    console.print(f"[green]Wrote[/] {result.frozen_path} ({len(result.claims)} claims)")
    console.print(f"  paper sha256: {result.paper_sha256}")
    if result.degraded:
        console.print(f"[yellow]{result.message}[/]")


@main.command()
@click.option(
    "--claims", "claims_path", required=True, type=click.Path(exists=True, dir_okay=False)
)
@click.option("--repo", "repo_source", required=True)
@click.option("--out", "out_dir", type=click.Path(file_okay=False), default=None)
@click.option(
    "--format",
    "formats",
    multiple=True,
    type=click.Choice(["html", "json", "md"]),
    default=("html", "json", "md"),
)
@click.option("--offline", is_flag=True)
def compare(
    claims_path: str,
    repo_source: str,
    out_dir: str | None,
    formats: tuple[str, ...],
    offline: bool,
) -> None:
    """Compare an existing frozen claim set against a repository."""
    from paperaudit.claims.freeze import load_frozen
    from paperaudit.models import ReportMeta

    config = load_config()
    config.offline = offline
    if offline:
        config.llm.api_key = ""

    try:
        frozen = load_frozen(claims_path)
    except ValueError as exc:
        error_console.print(f"[red]{exc}[/]")
        sys.exit(1)

    if offline and not Path(repo_source).is_dir():
        raise click.UsageError("Offline mode requires a local repository directory")
    with _client(config) as client:
        stage2 = run_stage2(repo_source, config)
        if stage2.degraded and not stage2.repo_map.files:
            error_console.print(f"[red]{stage2.message}[/]")
            sys.exit(1)

        claims, undocumented, numeric_matches = run_stage3(frozen.claims, stage2, client, config)

        meta = ReportMeta(
            paper_sha256=frozen.paper_sha256,
            paper_title=frozen.paper_title,
            repo_url=repo_source,
            repo_commit=stage2.repo_map.commit,
            extractor_version=frozen.extractor_version,
            claims_signature=frozen.signature,
            llm_calls=list(client.calls),
            llm_available=client.available(),
        )
        report = run_stage4(claims, undocumented, numeric_matches, stage2, meta)

    _print_claim_table(report)
    console.print(f"\n[bold]Grade:[/] {report.grade.value} — {report.grade_reason}")
    if out_dir:
        write_outputs(report, out_dir, formats=formats)
        console.print(f"[green]Report written to[/] {out_dir}")


@main.command()
@click.option(
    "--claims", "claims_path", required=True, type=click.Path(exists=True, dir_okay=False)
)
@click.option("--repo", "repo_source", required=True)
def numeric(claims_path: str, repo_source: str) -> None:
    """Trace the paper's numbers to the repository's result artefacts."""
    from paperaudit.claims.freeze import load_frozen

    config = load_config()
    try:
        frozen = load_frozen(claims_path)
    except ValueError as exc:
        error_console.print(f"[red]{exc}[/]")
        sys.exit(1)

    stage2 = run_stage2(repo_source, config)
    matches = []
    for claim in frozen.claims:
        matches.extend(trace_numbers(claim.text + " " + claim.quote, stage2.numeric_candidates))

    table = Table(title="Numeric tracing")
    table.add_column("Paper value", no_wrap=True)
    table.add_column("Found", no_wrap=True)
    table.add_column("Value", justify="right")
    table.add_column("Delta", justify="right")
    table.add_column("Tolerance", justify="right")
    table.add_column("Source", overflow="fold")

    for match in matches:
        source = ""
        if match.candidate:
            source = f"{match.candidate.path}:{match.candidate.line or ''}"
        table.add_row(
            match.paper_value,
            "[green]yes[/]" if match.found else "[dim]no[/]",
            f"{match.value:g}" if match.value is not None else "-",
            f"{match.delta:.6g}" if match.delta is not None else "-",
            f"{match.tolerance:g}" if match.tolerance is not None else "-",
            source,
        )
    console.print(table)


def trace_numbers(text: str, candidates: list[NumericCandidate]) -> list[NumericMatch]:
    """Local alias so the CLI does not import the compare package eagerly."""
    from paperaudit.compare.numeric import trace_claim_numbers

    return trace_claim_numbers(text, candidates)


@main.command()
@click.option(
    "--claims", "claims_path", required=True, type=click.Path(exists=True, dir_okay=False)
)
@click.option("--repo", "repo_source", required=True)
def reverse(claims_path: str, repo_source: str) -> None:
    """Find implementations the paper does not mention."""
    from paperaudit.claims.freeze import load_frozen

    config = load_config()
    try:
        frozen = load_frozen(claims_path)
    except ValueError as exc:
        error_console.print(f"[red]{exc}[/]")
        sys.exit(1)

    with _client(config) as client:
        stage2 = run_stage2(repo_source, config)
        from paperaudit.compare.reverse import reverse_scan

        result = reverse_scan(stage2.repo_map, frozen.claims, client, stage2.repo_root)

    table = Table(title=f"Undocumented implementations ({len(result.undocumented)})")
    table.add_column("Importance", justify="right", no_wrap=True)
    table.add_column("Location", no_wrap=True)
    table.add_column("Description", overflow="fold")
    table.add_column("Reason", overflow="fold")

    for item in result.undocumented:
        table.add_row(
            str(item.importance),
            f"{item.path}:{item.line}",
            item.description,
            item.reason,
        )
    console.print(table)
    if result.note:
        console.print(f"[yellow]{result.note}[/]")


@main.command("verify-freeze")
@click.option(
    "--claims", "claims_path", required=True, type=click.Path(exists=True, dir_okay=False)
)
@click.option(
    "--paper",
    type=click.Path(exists=True, dir_okay=False),
    help="Also verify the original PDF digest.",
)
def verify_freeze(claims_path: str, paper: str | None) -> None:
    """Verify a frozen claim set's signature."""
    from paperaudit.claims.freeze import verify_frozen_file

    ok, message = verify_frozen_file(claims_path)
    if ok and paper:
        from paperaudit.claims.freeze import file_sha256, load_frozen

        if load_frozen(claims_path).paper_sha256 != file_sha256(paper):
            raise click.ClickException("PDF digest mismatch")
    if ok:
        console.print(f"[green]OK[/] {message}")
    else:
        error_console.print(f"[red]FAILED[/] {message}")
        sys.exit(1)


@main.command()
@click.option("--subset", default="all", help="Benchmark subset to evaluate.")
@click.option(
    "--report",
    "report_path",
    type=click.Path(dir_okay=False),
    default=None,
    help="Write an HTML benchmark report here.",
)
@click.option("--offline", is_flag=True, help="Use only the local extractor and comparison rules.")
@click.option(
    "--cases",
    type=click.Path(exists=True, file_okay=False),
    help="Custom benchmark cases directory.",
)
def bench(subset: str, report_path: str | None, offline: bool, cases: str | None) -> None:
    """Evaluate the project against its benchmark set."""
    from paperaudit.bench.evaluate import run_benchmark

    result = run_benchmark(subset=subset, report_path=report_path, root=cases, use_llm=not offline)
    if not result.cases:
        raise click.ClickException("No benchmark cases found for this subset")
    console.print(json.dumps(result.summary, indent=2, ensure_ascii=False))
    if report_path:
        console.print(f"[green]Benchmark report written to[/] {report_path}")
    if any(not case.ran for case in result.cases):
        raise click.ClickException("One or more benchmark cases failed")


@main.command()
@click.option("--paper", "paper_path", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--repo", "repo_source", required=True)
@click.option("--claims-out", type=click.Path(dir_okay=False), default=None)
@click.option(
    "--format",
    "formats",
    multiple=True,
    type=click.Choice(["html", "json", "md"]),
    default=("html", "json", "md"),
)
def review(
    paper_path: str,
    repo_source: str,
    claims_out: str | None,
    formats: tuple[str, ...],
) -> None:
    """Produce a reviewer-oriented draft of the audit findings."""
    config = load_config()
    with _client(config) as client:
        report = run_audit(
            paper_path,
            repo_source,
            client,
            config,
            claims_out=claims_out,
            formats=formats,
        )

    console.print(_reviewer_draft(report))


def _reviewer_draft(report: AuditReport) -> str:
    """A structured, factual draft suitable for a review report."""
    lines: list[str] = []
    lines.append("# Reviewer draft: paper/code consistency audit")
    lines.append("")
    lines.append(
        f"Paper: {report.meta.paper_title or '(title not detected)'} "
        f"(sha256 {report.meta.paper_sha256[:16]}…)"
    )
    lines.append(f"Repository: {report.meta.repo_url} @ {report.meta.repo_commit[:12]}")
    lines.append(f"Claim set signature: {report.meta.claims_signature}")
    lines.append("")
    lines.append(
        "This draft lists observations about the relationship between the paper "
        "and the published code. Each item cites the location that supports it."
    )
    lines.append("")

    contradicted = [
        c for c in report.claims if c.status is not None and c.status.value == "contradicted"
    ]
    missing = [c for c in report.claims if c.status is not None and c.status.value == "not_found"]

    if contradicted:
        lines.append("## Points requiring clarification")
        lines.append("")
        for claim in contradicted:
            lines.append(f"- **{claim.id}** ({claim.kind.value}) {claim.text}")
            lines.append(f"  - Paper states: “{claim.quote}”")
            for evidence in claim.evidence[:3]:
                lines.append(f"  - Code at `{evidence.location}`: {evidence.snippet[:200]}")
            if claim.reasoning:
                lines.append(f"  - Observation: {claim.reasoning}")
        lines.append("")

    if missing:
        lines.append("## Claims with no located implementation")
        lines.append("")
        for claim in missing:
            lines.append(f"- **{claim.id}** ({claim.kind.value}) {claim.text}")
            lines.append(f"  - Paper states: “{claim.quote}”")
        lines.append("")

    lines.append("## Reproducibility of the published materials")
    lines.append("")
    lines.append(f"Overall state: **{report.grade.value}** — {report.grade_reason}")
    lines.append("")
    return "\n".join(lines)


__all__ = ["EXTRACTOR_VERSION", "Path", "main"]


if __name__ == "__main__":  # pragma: no cover
    main()
