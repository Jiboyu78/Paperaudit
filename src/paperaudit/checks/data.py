"""Data-availability checks.

SCORE (a large multi-institution study published in *Nature*) found that only
about a quarter of papers released their data, and that the precise
reproduction rate collapsed to roughly 11% when the dataset had to be rebuilt.
These checks look for the concrete artefacts that decide whether a reader can
obtain the same data:

* a download instruction or dataset loader,
* a declared split ratio,
* a dataset version, checksum or identifier,
* and, as a separate signal, whether the repository ships the data itself.
"""

from __future__ import annotations

import re

from paperaudit.checks.base import code_evidence, finding, iter_lines, read_text
from paperaudit.models import CheckFinding, RepoMap, Severity

DATASET_HINT_RE = re.compile(
    r"\b(dataset|datasets|data_dir|data_path|data_root|hf_dataset|"
    r"load_dataset|download|tarball|zip|archive|url|base_url)\b",
    re.I,
)

SPLIT_RATIO_RE = re.compile(
    r"\b(?:train[_\s-]?(?:val|test|dev)[_\s-]?\w*|val[_\s-]?test|test[_\s-]?size|"
    r"train_size|val_size)\b",
    re.I,
)

RATIO_VALUE_RE = re.compile(r"\b(?:0?\.\d{1,3}\s*[:/]\s*0?\d{1,3}\s*[:/]\s*0?\d{1,3})\b")

VERSION_RE = re.compile(
    r"\b(?:version|revision|sha256|checksum|md5|etag|commit|tag)\b\s*[:=]",
    re.I,
)

LOAD_CALL_RE = re.compile(
    r"\b(?:load_dataset|download_and_extract|torch\.load\(|datasets\.load_|"
    r"pd\.read_csv|read_parquet|open\(|\.load\(\))\s*",
    re.I,
)


def check_data_availability(repo: RepoMap, repo_root: str) -> list[CheckFinding]:
    """Check whether the data used by the paper can be obtained."""
    findings: list[CheckFinding] = []
    lines = list(iter_lines(repo, repo_root))

    dataset_refs = [
        (rel_path, number, line) for rel_path, number, line in lines if DATASET_HINT_RE.search(line)
    ]
    split_refs = [
        (rel_path, number, line)
        for rel_path, number, line in lines
        if SPLIT_RATIO_RE.search(line) or RATIO_VALUE_RE.search(line)
    ]
    version_refs = [
        (rel_path, number, line) for rel_path, number, line in lines if VERSION_RE.search(line)
    ]
    load_calls = [
        (rel_path, number, line) for rel_path, number, line in lines if LOAD_CALL_RE.search(line)
    ]

    # Does the repository ship the data itself?
    shipped = [path for path in repo.datasets if repo.category_of(path).value == "dataset"]
    shipped_non_empty = []
    for path in shipped[:50]:
        text = read_text(repo_root, path)
        if text.strip():
            shipped_non_empty.append(path)

    has_docs = any(repo.category_of(path).value == "doc" for path in repo.files)

    # 1. Is the data source identified at all?
    if not dataset_refs and not load_calls:
        findings.append(
            finding(
                check="data_availability",
                status="fail",
                severity=Severity.HIGH,
                title="No dataset reference was found",
                detail=(
                    "The scanned sources contain no dataset path, download "
                    "instruction, or dataset loader call. Based on the public "
                    "materials it is not possible to tell which data the paper used."
                ),
            )
        )
    else:
        findings.append(
            finding(
                check="data_availability",
                status="pass",
                severity=Severity.LOW,
                title="A dataset reference was found",
                detail=f"Found {len(dataset_refs)} dataset reference(s) in the sources.",
                evidence=[
                    code_evidence(rel_path, number, line, note="dataset reference")
                    for rel_path, number, line in dataset_refs[:5]
                ],
            )
        )

    # 2. Is the split declared?
    if not split_refs:
        findings.append(
            finding(
                check="data_availability",
                status="warn",
                severity=Severity.MEDIUM,
                title="No train/validation/test split was found",
                detail=(
                    "No split ratio or split-size declaration was found in the "
                    "scanned sources, so the data partition cannot be reconstructed "
                    "from the public materials."
                ),
            )
        )
    else:
        findings.append(
            finding(
                check="data_availability",
                status="pass",
                severity=Severity.LOW,
                title="A data split was declared",
                detail=f"Found {len(split_refs)} split declaration(s).",
                evidence=[
                    code_evidence(rel_path, number, line, note="split declaration")
                    for rel_path, number, line in split_refs[:5]
                ],
            )
        )

    # 3. Is the data versioned?
    if not version_refs:
        findings.append(
            finding(
                check="data_availability",
                status="warn",
                severity=Severity.MEDIUM,
                title="No dataset version or checksum was found",
                detail=(
                    "No dataset version, revision, checksum or commit reference was "
                    "found. The exact dataset revision used for the published "
                    "numbers is therefore not pinned."
                ),
            )
        )
    else:
        findings.append(
            finding(
                check="data_availability",
                status="pass",
                severity=Severity.LOW,
                title="The data revision appears to be pinned",
                detail=f"Found {len(version_refs)} version/checksum reference(s).",
                evidence=[
                    code_evidence(rel_path, number, line, note="version reference")
                    for rel_path, number, line in version_refs[:5]
                ],
            )
        )

    # 4. Is the data shipped or downloadable?
    if shipped_non_empty:
        findings.append(
            finding(
                check="data_availability",
                status="pass",
                severity=Severity.LOW,
                title="Data files are included in the repository",
                detail=f"Found {len(shipped_non_empty)} non-empty data file(s).",
            )
        )
    elif has_docs:
        findings.append(
            finding(
                check="data_availability",
                status="unknown",
                severity=Severity.INFO,
                title="Data appears to be obtained externally",
                detail=(
                    "No data files are included in the repository. Whether the data "
                    "is downloadable could not be determined from the static "
                    "sources; consult the README for download instructions."
                ),
            )
        )

    return findings
