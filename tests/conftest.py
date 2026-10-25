"""Shared fixtures for the PaperAudit test suite.

The package is not necessarily installed in the virtualenv, so the ``src``
directory is put on ``sys.path`` here; the test-suite therefore also runs
straight from a checkout.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pymupdf  # noqa: F401  (available to PDF fixtures)
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from paperaudit.models import (  # noqa: E402
    AuditReport,
    CheckFinding,
    Claim,
    ClaimKind,
    CodeSymbol,
    Evidence,
    LLMCallRecord,
    MatchStatus,
    NumericCandidate,
    NumericMatch,
    Reachability,
    ReportMeta,
    Severity,
    Undocumented,
)
from paperaudit.report import build_report  # noqa: E402


def build_sample_meta() -> ReportMeta:
    """Provenance header of the synthetic audit."""
    return ReportMeta(
        tool_version="0.1.0",
        started_at="2026-01-05T09:00:00+00:00",
        finished_at="2026-01-05T09:00:12+00:00",
        duration_seconds=12.5,
        paper_path="papers/example.pdf",
        paper_sha256="a" * 64,
        paper_title="Length Bucketed Attention for Efficient Sequence Modelling",
        repo_url="https://github.com/example/length-bucketed-attention",
        repo_commit="9f2c1ab7de3456789012345678901234567890ab",
        claims_signature="b" * 64,
        extractor_version="0.1.0",
        llm_available=True,
        llm_calls=[
            LLMCallRecord(
                purpose="semantic matching",
                model="example-model-1",
                temperature=0.0,
                seed=7,
                prompt_version="match-v3",
                input_sha256="c" * 64,
                prompt_tokens=2048,
                completion_tokens=317,
                output_sha256="d" * 64,
                endpoint="https://llm.example.invalid/v1",
            ),
            LLMCallRecord(
                purpose="claim normalisation",
                model="example-model-1",
                temperature=0.0,
                seed=7,
                prompt_version="norm-v2",
                input_sha256="e" * 64,
                prompt_tokens=1024,
                completion_tokens=96,
                output_sha256="f" * 64,
                endpoint="https://llm.example.invalid/v1",
            ),
        ],
        notes=["离线渲染检查 / offline rendering check"],
    )


def build_sample_claims() -> list[Claim]:
    """Five claims — one per :class:`MatchStatus`."""
    return [
        Claim(
            id="C1",
            kind=ClaimKind.EQUATION,
            text="训练使用交叉熵损失，并按样本权重对每个样本的损失加权。",
            quote="We train with a weighted cross-entropy loss.",
            page=4,
            locator={"section": "3.1 Method"},
            search_keys=["cross_entropy", "weight"],
            status=MatchStatus.VERIFIED,
            confidence=0.93,
            reachability=Reachability.REACHABLE,
            evidence=[
                Evidence(
                    kind="code",
                    path="src/model.py",
                    line_start=10,
                    line_end=14,
                    snippet=(
                        "def compute_loss(logits, labels, weights):\n"
                        "    return F.cross_entropy(logits, labels, weight=weights)"
                    ),
                    via="symbol:compute_loss",
                    note="损失函数在训练主循环中被调用。",
                )
            ],
            reasoning="公开材料中的损失函数实现与声明一致，且在训练路径上可达。",
        ),
        Claim(
            id="C2",
            kind=ClaimKind.PARAMETER,
            text="训练批大小为 128。",
            quote="The batch size is 128.",
            page=5,
            locator={"section": "3.2 Training"},
            search_keys=["batch_size"],
            status=MatchStatus.PARTIAL,
            confidence=0.61,
            reachability=Reachability.REACHABLE,
            evidence=[
                Evidence(
                    kind="config",
                    path="configs/train.yaml",
                    line_start=42,
                    snippet="batch_size: 128",
                    via="config:batch_size",
                )
            ],
            reasoning="默认配置中的批大小与声明一致，但训练脚本中还存在一处覆盖。",
        ),
        Claim(
            id="C3",
            kind=ClaimKind.EXPERIMENT,
            text="所有结果在 5 个随机种子上取平均。",
            quote="All results are averaged over 5 random seeds.",
            page=9,
            locator={"section": "4.1 Main results"},
            search_keys=["seed"],
            status=MatchStatus.CONTRADICTED,
            confidence=0.88,
            reachability=Reachability.REACHABLE,
            evidence=[
                Evidence(
                    kind="code",
                    path="src/train.py",
                    line_start=88,
                    line_end=92,
                    snippet="for seed in [0]:\n    run(seed)",
                    via="symbol:main",
                    note="训练入口只遍历了一个种子。",
                )
            ],
            reasoning="训练入口只遍历一个种子，与声明的 5 个种子不一致。",
        ),
        Claim(
            id="C4",
            kind=ClaimKind.DATAFLOW,
            text="输入特征在训练前按分位数归一化。",
            quote="Features are normalised by quantiles before training.",
            page=6,
            locator={"section": "3.3 Preprocessing"},
            search_keys=["quantile", "normalize"],
            status=MatchStatus.NOT_FOUND,
            confidence=0.2,
            evidence=[
                Evidence(
                    kind="absence",
                    path="repository-wide search",
                    snippet="",
                    via="grep:quantile|quantile_transform|robust_scale",
                    note="在仓库的全部源文件中未找到按分位数归一化的实现。",
                )
            ],
            reasoning="在公开材料中未找到按分位数归一化的实现。",
        ),
        Claim(
            id="C5",
            kind=ClaimKind.EQUATION,
            text="注意力权重由 softmax 归一化。",
            quote="We normalise the attention weights with a softmax.",
            page=4,
            locator={"section": "3.1 Method"},
            search_keys=["softmax", "attention"],
            status=MatchStatus.UNVERIFIABLE,
            confidence=0.35,
            reachability=Reachability.UNVERIFIABLE,
            evidence=[
                Evidence(
                    kind="code",
                    path="src/attention.py",
                    line_start=5,
                    line_end=9,
                    snippet="attn = softmax(q @ k.transpose(-2, -1) / sqrt(d))",
                    via="symbol:Attention.forward",
                )
            ],
            reasoning="实现通过动态分派调用，无法静态判定归一化的具体方式。",
        ),
    ]


def build_sample_undocumented() -> list[Undocumented]:
    """Two important code units that no claim covers."""
    return [
        Undocumented(
            symbol=CodeSymbol(
                name="_bucket_sampler",
                kind="function",
                path="src/data/bucket.py",
                line=44,
                end_line=61,
                docstring="Length bucketed sampler.",
            ),
            path="src/data/bucket.py",
            line=44,
            description="按 token 长度分桶的采样器 / length bucketed sampler",
            importance=87,
            evidence=[
                Evidence(
                    kind="code",
                    path="src/data/bucket.py",
                    line_start=44,
                    line_end=61,
                    snippet="def _bucket_sampler(dataset, buckets=32):",
                    via="symbol:_bucket_sampler",
                )
            ],
            reason="论文的声明中没有覆盖该采样器 / no claim of the paper covers this sampler",
        ),
        Undocumented(
            symbol=CodeSymbol(
                name="warmup_steps",
                kind="config_key",
                path="configs/train.yaml",
                line=21,
            ),
            path="configs/train.yaml",
            line=21,
            description="学习率预热步数 / warm-up steps of the learning-rate schedule",
            importance=42,
            evidence=[
                Evidence(
                    kind="config",
                    path="configs/train.yaml",
                    line_start=21,
                    snippet="warmup_steps: 1000",
                    via="config:warmup_steps",
                )
            ],
            reason="论文的声明中没有覆盖该超参数 / no claim of the paper covers this value",
        ),
    ]


def build_sample_numeric() -> list[NumericMatch]:
    """Three traced numbers: two matched, one not located."""
    return [
        NumericMatch(
            paper_value="94.2",
            value=94.18,
            tolerance=0.05,
            found=True,
            scale_adjusted=False,
            candidate=NumericCandidate(
                value=94.18,
                path="results/main.csv",
                line=12,
                context="test_acc,94.18",
                origin="result_file",
            ),
            delta=0.02,
            candidates_considered=3,
        ),
        NumericMatch(
            paper_value="128",
            value=128.0,
            tolerance=0.0,
            found=True,
            scale_adjusted=True,
            candidate=NumericCandidate(
                value=1024.0,
                path="configs/train.yaml",
                line=8,
                context="effective_batch_size: 1024",
                origin="config",
            ),
            delta=0.0,
            candidates_considered=5,
            note="以 8 倍设备数缩放后匹配 / matched after an 8x device-count rescaling",
        ),
        NumericMatch(
            paper_value="0.91 ± 0.02",
            value=None,
            tolerance=0.02,
            found=False,
            scale_adjusted=False,
            delta=None,
            candidates_considered=7,
            note="未能在公开材料中定位该数值 / the value was not located in the public materials",
        ),
    ]


def build_sample_checks() -> list[CheckFinding]:
    """Five health-check findings across the four quadrants and severities."""
    return [
        CheckFinding(
            check="data_availability",
            severity=Severity.HIGH,
            status="pass",
            title="数据集已随仓库公开 / the dataset is published with the repository",
            detail="仓库中包含数据下载脚本与校验和。",
        ),
        CheckFinding(
            check="seed_control",
            severity=Severity.MEDIUM,
            status="warn",
            title="随机种子未固定 / the random seeds are not pinned",
            detail="配置中只有一个默认种子，多个实验没有记录种子。",
            evidence=[
                Evidence(
                    kind="config",
                    path="configs/train.yaml",
                    line_start=5,
                    snippet="seed: 0",
                    via="config:seed",
                )
            ],
        ),
        CheckFinding(
            check="evaluation_script",
            severity=Severity.LOW,
            status="pass",
            title="评测脚本可独立运行 / the evaluation script runs on its own",
            detail="scripts/evaluate.py 读取已生成的预测文件。",
        ),
        CheckFinding(
            check="data_leakage",
            severity=Severity.INFO,
            status="pass",
            title="未发现划分泄漏 / no split leakage detected",
            detail="训练与评测使用互不相交的数据划分。",
        ),
        CheckFinding(
            check="training_entrypoint",
            severity=Severity.HIGH,
            status="unknown",
            title="训练入口未确认 / the training entry point could not be confirmed",
            detail="入口文件存在，但缺少运行所需的参数文件。",
        ),
    ]


def build_sample_report() -> AuditReport:
    """The synthetic audit used across the report tests."""
    return build_report(
        meta=build_sample_meta(),
        claims=build_sample_claims(),
        undocumented=build_sample_undocumented(),
        numeric=build_sample_numeric(),
        checks=build_sample_checks(),
    )


@pytest.fixture
def sample_report() -> AuditReport:
    """The synthetic audit used across the report tests."""
    return build_sample_report()


# --------------------------------------------------------------------------------------
# Synthetic PDFs (Stage 1)
# --------------------------------------------------------------------------------------

try:  # pragma: no cover - the tests directory is on sys.path via pytest
    from pdf_fixtures import build_synthetic_paper_pdf
except ImportError:  # pragma: no cover - fallback for unusual import modes
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from pdf_fixtures import build_synthetic_paper_pdf  # type: ignore[no-redef]


@pytest.fixture
def synthetic_paper_pdf(tmp_path: Path) -> Path:
    """A two page synthetic paper written to the temporary directory."""
    return build_synthetic_paper_pdf(tmp_path / "synthetic_paper.pdf")


@pytest.fixture
def synthetic_two_column_pdf(tmp_path: Path) -> Path:
    """A synthetic paper whose first page uses a two-column layout."""
    return build_synthetic_paper_pdf(tmp_path / "synthetic_two_column.pdf", two_column=True)
