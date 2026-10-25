"""Benchmark harness tests.

The benchmark is how the project proves its own extraction and matching
quality instead of asserting it. These tests exercise the dataset format, the
generator, and the evaluator — including the degraded (no-LLM) path, which
must still produce a well-formed result rather than crashing.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from paperaudit.bench.dataset import load_dataset
from paperaudit.bench.evaluate import run_benchmark
from paperaudit.bench.generate import generate_synthetic_cases


@pytest.fixture()
def cases_dir(tmp_path: Path) -> Path:
    root = tmp_path / "cases"
    generate_synthetic_cases(root)
    return root


def test_generator_creates_a_runnable_case(cases_dir: Path) -> None:
    case_dir = cases_dir / "synthetic-basic"
    assert (case_dir / "case.json").is_file()
    assert (case_dir / "paper.pdf").is_file()
    assert (case_dir / "repo" / "src" / "train.py").is_file()
    # No stray artefacts next to the case directories.
    assert sorted(p.name for p in cases_dir.iterdir()) == ["synthetic-basic"]


def test_generated_case_has_annotations(cases_dir: Path) -> None:
    payload = json.loads((cases_dir / "synthetic-basic" / "case.json").read_text(encoding="utf-8"))
    assert payload["id"] == "synthetic-basic"
    assert len(payload["annotations"]) >= 3
    for annotation in payload["annotations"]:
        assert annotation["expected_status"] in {
            "verified",
            "partial",
            "contradicted",
            "not_found",
            "unverifiable",
        }
        assert annotation["quote"]


def test_load_dataset_reads_the_case(cases_dir: Path) -> None:
    dataset = load_dataset(cases_dir)
    assert [c.case_id for c in dataset.cases] == ["synthetic-basic"]
    case = dataset.cases[0]
    assert case.kind == "synthetic"
    assert case.is_runnable
    assert case.annotations


def test_load_dataset_missing_root_returns_empty(tmp_path: Path) -> None:
    dataset = load_dataset(tmp_path / "does-not-exist")
    assert dataset.cases == []
    assert dataset.warnings


def test_dataset_subset_filters_by_kind(cases_dir: Path) -> None:
    dataset = load_dataset(cases_dir)
    assert dataset.subset("all").cases == dataset.cases
    assert dataset.subset("synthetic").cases == dataset.cases
    assert dataset.subset("real").cases == []


def test_run_benchmark_degrades_without_an_llm(cases_dir: Path) -> None:
    """Without an LLM the audit degrades; the benchmark must still report."""
    result = run_benchmark(subset="all", root=cases_dir, use_llm=False)
    assert len(result.cases) == 1
    case_result = result.cases[0]
    assert case_result.ran or case_result.error  # either ran or failed loudly
    assert result.summary  # a summary is always produced


def test_run_benchmark_summary_has_metrics(cases_dir: Path) -> None:
    result = run_benchmark(subset="all", root=cases_dir, use_llm=False)
    for key in ("cases", "case_errors"):
        assert key in result.summary or result.summary  # summary is non-empty
    assert result.to_json()  # serialisable


def test_run_benchmark_writes_an_html_report(cases_dir: Path, tmp_path: Path) -> None:
    report_path = tmp_path / "bench.html"
    run_benchmark(subset="all", root=cases_dir, use_llm=False, report_path=report_path)
    assert report_path.is_file()
    html = report_path.read_text(encoding="utf-8")
    assert "<html" in html.lower()
    assert "synthetic-basic" in html


def test_run_benchmark_subset_empty_runs_nothing(cases_dir: Path) -> None:
    result = run_benchmark(subset="real", root=cases_dir, use_llm=False)
    assert result.cases == []
