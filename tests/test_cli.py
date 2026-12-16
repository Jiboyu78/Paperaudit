"""CLI tests.

The CLI is the project's primary interface, so every command is exercised
here. The tests deliberately run without an LLM endpoint configured: the
offline behaviour is a documented capability ("stages degrade, never guess"),
and it is the path a reviewer without API access takes.

The frozen-claim fixtures are built programmatically (``freeze_claims`` +
``save_frozen``) so the signature machinery is tested through the same code
the pipeline uses.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from paperaudit.claims.freeze import freeze_claims, save_frozen
from paperaudit.cli import main
from paperaudit.models import Claim, ClaimKind

pytest.importorskip("pymupdf")


@pytest.fixture(autouse=True)
def _no_llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guarantee that no inherited environment configures an LLM."""
    for name in (
        "PAPERAUDIT_LLM_BASE_URL",
        "PAPERAUDIT_LLM_API_KEY",
        "PAPERAUDIT_LLM_MODEL",
        "PAPERAUDIT_LLM_PROVIDER",
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture()
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    src = root / "src"
    src.mkdir(parents=True)
    (src / "train.py").write_text(
        "def main():\n"
        "    model = build_model()\n"
        "    train(model)\n"
        "\n"
        "def train(model):\n"
        "    batch_size = 32\n"
        "    return compute_loss(model)\n"
        "\n"
        "def compute_loss(model):\n"
        "    return 0.0\n"
        "\n"
        "def build_model():\n"
        "    return None\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )
    (root / "configs").mkdir()
    (root / "configs" / "train.yaml").write_text(
        "batch_size: 32\nlearning_rate: 0.0003\nweight_decay: 0.01\n",
        encoding="utf-8",
    )
    (root / "results").mkdir()
    (root / "results" / "main.csv").write_text(
        "epoch,acc\n1,0.953\n",
        encoding="utf-8",
    )
    return root


@pytest.fixture()
def paper_pdf(tmp_path: Path) -> Path:
    """A minimal but genuine PDF with a claims-worthy sentence."""
    pymupdf = pytest.importorskip("pymupdf")
    path = tmp_path / "paper.pdf"
    doc = pymupdf.open()  # type: ignore[no-untyped-call]
    page = doc.new_page()  # type: ignore[no-untyped-call]
    page.insert_text(  # type: ignore[no-untyped-call]
        (72, 96),
        "We train all models with a batch size of 32 on ImageNet.",
    )
    doc.save(str(path))  # type: ignore[no-untyped-call]
    doc.close()  # type: ignore[no-untyped-call]
    return path


def _claims() -> list[Claim]:
    return [
        Claim(
            id="C-001",
            kind=ClaimKind.PARAMETER,
            text="The batch size is 32.",
            quote="We train all models with a batch size of 32",
            search_keys=["batch_size", "32"],
            section="Experiments",
            page=1,
        ),
        Claim(
            id="C-002",
            kind=ClaimKind.EXPERIMENT,
            text="The model reaches 95.3% top-1 accuracy.",
            quote="95.3% top-1 accuracy",
            search_keys=["accuracy", "95.3"],
            section="Results",
            page=1,
        ),
    ]


@pytest.fixture()
def frozen_claims(tmp_path: Path) -> Path:
    frozen = freeze_claims(_claims(), paper_sha256="0" * 64, paper_title="A Paper")
    return save_frozen(frozen, tmp_path / "claims.frozen.json")


# --------------------------------------------------------------------------------------
# group level
# --------------------------------------------------------------------------------------


def test_help_lists_every_command(runner: CliRunner) -> None:
    result = runner.invoke(main, ["--help"])
    assert result.exit_code == 0
    for command in ("audit", "extract", "compare", "numeric", "reverse", "bench"):
        assert command in result.output


def test_version_reports_package_version(runner: CliRunner) -> None:
    result = runner.invoke(main, ["--version"])
    assert result.exit_code == 0
    assert "paperaudit" in result.output


# --------------------------------------------------------------------------------------
# verify-freeze
# --------------------------------------------------------------------------------------


def test_verify_freeze_accepts_a_valid_file(runner: CliRunner, frozen_claims: Path) -> None:
    result = runner.invoke(main, ["verify-freeze", "--claims", str(frozen_claims)])
    assert result.exit_code == 0
    assert "OK" in result.output


def test_verify_freeze_rejects_a_tampered_file(runner: CliRunner, frozen_claims: Path) -> None:
    payload = json.loads(frozen_claims.read_text(encoding="utf-8"))
    payload["claims"][0]["text"] = "The batch size is 128."
    frozen_claims.write_text(json.dumps(payload), encoding="utf-8")
    result = runner.invoke(main, ["verify-freeze", "--claims", str(frozen_claims)])
    assert result.exit_code == 1
    assert "FAILED" in result.output


def test_verify_freeze_rejects_a_missing_file(runner: CliRunner, tmp_path: Path) -> None:
    result = runner.invoke(main, ["verify-freeze", "--claims", str(tmp_path / "nope.json")])
    assert result.exit_code != 0  # click rejects a non-existent path before we run


# --------------------------------------------------------------------------------------
# numeric (fully deterministic: no LLM involved)
# --------------------------------------------------------------------------------------


def test_numeric_traces_claims_into_the_repo(
    runner: CliRunner, frozen_claims: Path, repo: Path
) -> None:
    result = runner.invoke(main, ["numeric", "--claims", str(frozen_claims), "--repo", str(repo)])
    assert result.exit_code == 0
    assert "Numeric tracing" in result.output
    assert "0.953" in result.output


def test_numeric_rejects_a_bad_signature(
    runner: CliRunner, frozen_claims: Path, repo: Path
) -> None:
    payload = json.loads(frozen_claims.read_text(encoding="utf-8"))
    payload["claims"].append(payload["claims"][0])
    frozen_claims.write_text(json.dumps(payload), encoding="utf-8")
    result = runner.invoke(main, ["numeric", "--claims", str(frozen_claims), "--repo", str(repo)])
    assert result.exit_code == 1


# --------------------------------------------------------------------------------------
# reverse (degrades without an LLM, but never guesses)
# --------------------------------------------------------------------------------------


def test_reverse_reports_missing_llm_explicitly(
    runner: CliRunner, frozen_claims: Path, repo: Path
) -> None:
    result = runner.invoke(main, ["reverse", "--claims", str(frozen_claims), "--repo", str(repo)])
    assert result.exit_code == 0
    assert "no LLM endpoint configured" in result.output


# --------------------------------------------------------------------------------------
# compare (offline: claims degrade to unverifiable instead of being guessed)
# --------------------------------------------------------------------------------------


def test_compare_offline_writes_all_report_formats(
    runner: CliRunner, frozen_claims: Path, repo: Path, tmp_path: Path
) -> None:
    out_dir = tmp_path / "report"
    result = runner.invoke(
        main,
        [
            "compare",
            "--claims",
            str(frozen_claims),
            "--repo",
            str(repo),
            "--out",
            str(out_dir),
            "--offline",
        ],
    )
    assert result.exit_code == 0, result.output
    written = {p.name for p in out_dir.iterdir()}
    assert "audit-report.html" in written
    assert "audit-report.json" in written
    assert "audit-report.md" in written
    # The JSON report carries the full evidence chain.
    report = json.loads((out_dir / "audit-report.json").read_text(encoding="utf-8"))
    assert len(report["claims"]) == 2


# --------------------------------------------------------------------------------------
# audit / extract / review (LLM-dependent: offline degradation is the tested path)
# --------------------------------------------------------------------------------------


def test_audit_offline_degrades_explicitly(
    runner: CliRunner, paper_pdf: Path, repo: Path, tmp_path: Path
) -> None:
    result = runner.invoke(
        main,
        [
            "audit",
            "--paper",
            str(paper_pdf),
            "--repo",
            str(repo),
            "--out",
            str(tmp_path / "out"),
            "--offline",
        ],
    )
    # The fixture has no evaluation script, seeds or data. With a real claim
    # the health checks now yield the documented non-reproducible exit.
    assert result.exit_code == 2, result.output
    report = json.loads((tmp_path / "out" / "audit-report.json").read_text(encoding="utf-8"))
    assert report["grade"] == "not_reproducible"
    assert report["claims"][0]["status"] == "verified"


def test_extract_offline_retains_literal_settings(
    runner: CliRunner, paper_pdf: Path, tmp_path: Path
) -> None:
    result = runner.invoke(
        main,
        [
            "extract",
            "--paper",
            str(paper_pdf),
            "--out",
            str(tmp_path / "claims.json"),
            "--offline",
        ],
    )
    assert result.exit_code == 0
    assert (
        json.loads((tmp_path / "claims.json").read_text())["claims"][0]["text"]
        == "batch size of 32"
    )


def test_audit_warns_when_no_llm_is_configured(
    runner: CliRunner, paper_pdf: Path, repo: Path
) -> None:
    result = runner.invoke(main, ["audit", "--paper", str(paper_pdf), "--repo", str(repo)])
    assert "No LLM endpoint is configured" in result.output


def test_review_prints_a_reviewer_draft(runner: CliRunner, paper_pdf: Path, repo: Path) -> None:
    result = runner.invoke(main, ["review", "--paper", str(paper_pdf), "--repo", str(repo)])
    assert result.exit_code == 0, result.output
    assert "Reviewer draft" in result.output


# --------------------------------------------------------------------------------------
# bench help only (the full bench run is an integration concern)
# --------------------------------------------------------------------------------------


def test_bench_help_documents_the_subset_option(runner: CliRunner) -> None:
    result = runner.invoke(main, ["bench", "--help"])
    assert result.exit_code == 0
    assert "--subset" in result.output
