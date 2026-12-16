"""The benchmark dataset.

The dataset is a directory of *cases*. Each case pairs a paper (a PDF, or a
generator that produces one) with a repository and a set of annotations:

::

    bench/cases/<case-id>/
        case.json          # metadata + annotations
        paper.pdf          # the paper (optional if "generator" is given)
        repo/              # a checkout of the repository (optional)

Two kinds of case exist:

``static``
    A real paper PDF plus a real repository checkout.
``synthetic``
    A programmatic generator that produces both, used for the deterministic
    regression tests that must never need the network.

The loader validates the shape of a dataset up front and reports what is
missing, so a partially-populated dataset directory is usable rather than
fatal.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_DATASET_DIR = Path(__file__).resolve().parent / "cases"
if not DEFAULT_DATASET_DIR.is_dir():
    DEFAULT_DATASET_DIR = Path(__file__).resolve().parents[3] / "bench" / "cases"


@dataclass(slots=True)
class Annotation:
    """A human annotation for one claim of a benchmark case."""

    claim_id: str
    text: str
    kind: str
    quote: str = ""
    expected_status: str = ""
    """The status a correct audit should reach, e.g. ``verified``."""
    page: int = 0
    section: str = ""


@dataclass(slots=True)
class BenchmarkCase:
    """One paper/repository pair plus its annotations."""

    case_id: str
    path: Path
    paper: Path | None = None
    repo: Path | None = None
    kind: str = "static"
    generator: str = ""
    annotations: list[Annotation] = field(default_factory=list)
    meta: dict[str, object] = field(default_factory=dict)

    @property
    def is_runnable(self) -> bool:
        return self.paper is not None and self.repo is not None


@dataclass(slots=True)
class Dataset:
    """A loaded benchmark dataset."""

    cases: list[BenchmarkCase] = field(default_factory=list)
    root: Path | None = None
    warnings: list[str] = field(default_factory=list)

    def subset(self, name: str) -> Dataset:
        """Select a subset by name.

        ``all`` returns everything; otherwise the name is matched against the
        case's ``kind`` or its ``case_id``.
        """
        if name in {"", "all"}:
            return self
        selected = [
            case
            for case in self.cases
            if case.kind == name or case.case_id == name or case.case_id.startswith(f"{name}-")
        ]
        return Dataset(cases=selected, root=self.root, warnings=list(self.warnings))


def load_dataset(root: str | Path | None = None) -> Dataset:
    """Load a benchmark dataset from a directory of cases."""
    base = Path(root) if root else DEFAULT_DATASET_DIR
    dataset = Dataset(root=base)

    if not base.exists():
        dataset.warnings.append(f"benchmark directory not found: {base}")
        return dataset

    for case_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        case = _load_case(case_dir)
        if case is not None:
            dataset.cases.append(case)

    return dataset


def _load_case(case_dir: Path) -> BenchmarkCase | None:
    meta_path = case_dir / "case.json"
    if not meta_path.exists():
        return None

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    paper_path = case_dir / "paper.pdf"
    repo_path = case_dir / "repo"

    annotations = []
    for item in meta.get("annotations", []) or []:
        if not isinstance(item, dict):
            continue
        annotations.append(
            Annotation(
                claim_id=str(item.get("claim_id", "")),
                text=str(item.get("text", "")),
                kind=str(item.get("kind", "experiment")),
                quote=str(item.get("quote", "")),
                expected_status=str(item.get("expected_status", "")),
                page=int(item.get("page", 0) or 0),
                section=str(item.get("section", "")),
            )
        )

    return BenchmarkCase(
        case_id=str(meta.get("id", case_dir.name)),
        path=case_dir,
        paper=paper_path if paper_path.exists() else None,
        repo=repo_path if repo_path.exists() else None,
        kind=str(meta.get("kind", "static")),
        generator=str(meta.get("generator", "")),
        annotations=annotations,
        meta=meta,
    )


def save_case(
    case_id: str,
    *,
    root: str | Path | None = None,
    paper: Path | None = None,
    repo: Path | None = None,
    annotations: list[Annotation] | None = None,
    kind: str = "static",
    generator: str = "",
    extra: dict[str, object] | None = None,
) -> Path:
    """Write a benchmark case's metadata and copy in its paper and repo."""
    base = Path(root) if root else DEFAULT_DATASET_DIR
    case_dir = base / case_id
    case_dir.mkdir(parents=True, exist_ok=True)

    payload: dict[str, object] = {
        "id": case_id,
        "kind": kind,
        "generator": generator,
        "annotations": [
            {
                "claim_id": a.claim_id,
                "text": a.text,
                "kind": a.kind,
                "quote": a.quote,
                "expected_status": a.expected_status,
                "page": a.page,
                "section": a.section,
            }
            for a in (annotations or [])
        ],
    }
    if extra:
        payload.update(extra)

    (case_dir / "case.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    if paper is not None:
        target = case_dir / "paper.pdf"
        if paper.resolve() != target.resolve():
            target.write_bytes(Path(paper).read_bytes())

    if repo is not None:
        import shutil

        target_repo = case_dir / "repo"
        if target_repo.exists():
            shutil.rmtree(target_repo)
        shutil.copytree(
            repo,
            target_repo,
            symlinks=True,
            ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"),
        )

    return case_dir
