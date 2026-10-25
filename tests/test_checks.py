"""Tests for the reproducibility health checks."""

from __future__ import annotations

from pathlib import Path

import pytest

from paperaudit.checks.data import check_data_availability
from paperaudit.checks.eval import check_evaluation
from paperaudit.checks.leakage import check_leakage
from paperaudit.checks.seeds import check_seeds
from paperaudit.models import FileCategory, RepoMap, Severity


def make_repo(tmp_path: Path, files: dict[str, str]) -> tuple[RepoMap, str]:
    """Write files into a temp directory and build a matching RepoMap."""
    for rel_path, content in files.items():
        target = tmp_path / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    repo = RepoMap(repo_url="local", commit="abc123")
    for rel_path in files:
        category = FileCategory.SOURCE
        if rel_path.endswith((".yaml", ".yml", ".json", ".toml")):
            category = FileCategory.CONFIG
        elif rel_path.endswith(".md"):
            category = FileCategory.DOC
        elif rel_path.endswith((".csv", ".log")):
            category = FileCategory.RESULT
        repo.files[rel_path] = category
    return repo, str(tmp_path)


# --------------------------------------------------------------------------------------
# leakage
# --------------------------------------------------------------------------------------


def test_leakage_detects_scaler_fit_before_split(tmp_path: Path) -> None:
    repo, root = make_repo(
        tmp_path,
        {
            "train.py": (
                "scaler.fit(X_all)\nX_train, X_test = train_test_split(X, y, test_size=0.2)\n"
            )
        },
    )

    findings = check_leakage(repo, root)

    failing = [f for f in findings if f.status == "fail"]
    assert failing, "expected at least one failing leakage check"
    assert any("Scaler is fitted" in f.title for f in failing)
    assert failing[0].evidence
    assert failing[0].evidence[0].line_start


def test_leakage_detects_select_on_test(tmp_path: Path) -> None:
    repo, root = make_repo(
        tmp_path,
        {"train.py": "best_score = evaluate(model, test_loader)\n"},
    )

    findings = check_leakage(repo, root)

    assert any("test set" in f.title for f in findings if f.status == "fail")


def test_leakage_passes_on_clean_code(tmp_path: Path) -> None:
    repo, root = make_repo(
        tmp_path,
        {"train.py": "X_train, X_test = train_test_split(X, y)\nmodel.fit(X_train)\n"},
    )

    findings = check_leakage(repo, root)

    assert all(f.status != "fail" for f in findings)


def test_leakage_never_uses_forbidden_terms(tmp_path: Path) -> None:
    repo, root = make_repo(tmp_path, {"train.py": "scaler.fit(X_all)\n"})
    findings = check_leakage(repo, root)

    blob = " ".join(f"{f.title} {f.detail}" for f in findings).lower()
    for term in ("fraud", "fabricat", "falsif", "cheat", "misconduct"):
        assert term not in blob


# --------------------------------------------------------------------------------------
# seeds
# --------------------------------------------------------------------------------------


def test_seeds_fail_when_no_seed(tmp_path: Path) -> None:
    repo, root = make_repo(tmp_path, {"train.py": "model.fit(loader)\n"})

    findings = check_seeds(repo, root)

    assert any(f.status == "fail" and "seed" in f.title.lower() for f in findings)


def test_seeds_pass_when_seed_is_set(tmp_path: Path) -> None:
    repo, root = make_repo(
        tmp_path,
        {
            "train.py": (
                "seed = 42\n"
                "torch.manual_seed(seed)\n"
                "model = init_weights(seed)\n"
                "loader = DataLoader(ds)\n"
            )
        },
    )

    findings = check_seeds(repo, root)

    assert not any(f.status == "fail" for f in findings)


def test_seeds_warn_on_multiple_values(tmp_path: Path) -> None:
    repo, root = make_repo(
        tmp_path,
        {"a.py": "seed = 42\n", "b.py": "seed = 123\n"},
    )

    findings = check_seeds(repo, root)

    assert any("different seed values" in f.title for f in findings)


# --------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------


def test_data_fails_when_no_dataset_reference(tmp_path: Path) -> None:
    repo, root = make_repo(tmp_path, {"model.py": "x = 1\n"})

    findings = check_data_availability(repo, root)

    assert any(f.status == "fail" and "dataset" in f.title.lower() for f in findings)


def test_data_passes_with_loader_and_split(tmp_path: Path) -> None:
    repo, root = make_repo(
        tmp_path,
        {
            "data.py": (
                "dataset = load_dataset('cifar10')\n"
                "train_size, val_size, test_size = 45000, 5000, 5000\n"
                "version = 'v1.0'\n"
            ),
            "README.md": "# Project\n",
        },
    )

    findings = check_data_availability(repo, root)

    assert not any(f.status == "fail" for f in findings)
    assert any(f.status == "pass" for f in findings)


def test_data_reports_unknown_for_external_data(tmp_path: Path) -> None:
    repo, root = make_repo(
        tmp_path,
        {
            "data.py": "dataset = load_dataset('cifar10')\n",
            "README.md": "# Project\nDownload the data from the link.\n",
        },
    )

    findings = check_data_availability(repo, root)

    assert any(f.status == "unknown" for f in findings)


# --------------------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------------------


def test_eval_fails_without_entrypoint(tmp_path: Path) -> None:
    repo, root = make_repo(tmp_path, {"model.py": "x = 1\n"})

    findings = check_evaluation(repo, root)

    assert any(f.status == "fail" for f in findings)


def test_eval_passes_with_metric_and_aggregation(tmp_path: Path) -> None:
    repo, root = make_repo(
        tmp_path,
        {
            "evaluate.py": (
                "def evaluate(model, loader):\n"
                "    acc = compute_accuracy(model, loader)\n"
                "    return acc.mean()\n"
                "def compute_accuracy(model, loader):\n"
                "    return 0.0\n"
                "test_loader = build_loader()\n"
            )
        },
    )

    findings = check_evaluation(repo, root)

    assert not any(f.status == "fail" for f in findings)


@pytest.mark.parametrize("severity", list(Severity))
def test_severity_values_are_stable(severity: Severity) -> None:
    assert severity.value in {"high", "medium", "low", "info"}
