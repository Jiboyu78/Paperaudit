import json
import shutil
from pathlib import Path

from click.testing import CliRunner

from paperaudit.claims.freeze import load_frozen
from paperaudit.cli import main
from paperaudit.llm.client import LLMClient

CASE = Path(__file__).resolve().parents[1] / "bench/cases/synthetic-basic"


def test_isolated_audit(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPERAUDIT_LLM_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("PAPERAUDIT_LLM_API_KEY", "test")

    def forbidden(*args, **kwargs):
        raise AssertionError("network call")

    monkeypatch.setattr(LLMClient, "complete", forbidden)
    repo = tmp_path / "repo"
    shutil.copytree(CASE / "repo", repo)
    frozen = tmp_path / "frozen.json"
    out = tmp_path / "out"
    paper = CASE / "paper.pdf"
    runner = CliRunner()
    cmd = [
        "audit",
        "--offline",
        "--paper",
        str(paper),
        "--out",
        str(out),
        "--claims-out",
        str(frozen),
        "--repo",
    ]
    assert runner.invoke(main, [*cmd, "https://example.invalid/repo"]).exit_code == 2
    assert not frozen.exists()
    result = runner.invoke(main, [*cmd, str(repo)])
    assert result.exit_code == 0, result.output
    report = json.loads((out / "audit-report.json").read_text())
    assert report["meta"]["claims_signature"] == load_frozen(frozen).signature
    assert not report["meta"]["llm_calls"]
    assert len(report["claims"]) == 5
    for claim in report["claims"]:
        assert claim["status"] == "verified"
        ev = claim["evidence"][0]
        assert ev["snippet"] in (repo / ev["path"]).read_text().splitlines()[ev["line_start"] - 1]
    verify = ["verify-freeze", "--claims", str(frozen), "--paper"]
    assert runner.invoke(main, [*verify, str(paper)]).exit_code == 0
    assert runner.invoke(main, [*verify, str(frozen)]).exit_code == 1
    data = json.loads(frozen.read_text())
    data["paper_sha256"] = "a" * 64
    frozen.write_text(json.dumps(data))
    assert runner.invoke(main, verify[:-1]).exit_code == 1
    config = repo / "configs/train.yaml"
    config.write_text("batch_size: 64\nseed: 32\nlearning_rate: 0.03\n")
    result = runner.invoke(main, [*cmd, str(repo)])
    assert result.exit_code in (0, 2)
    claims = json.loads((out / "audit-report.json").read_text())["claims"]
    assert [c["status"] for c in claims[:3]] == ["contradicted", "contradicted", "not_found"]
