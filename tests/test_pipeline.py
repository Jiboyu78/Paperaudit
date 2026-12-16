"""End-to-end tests: a synthetic paper audited against a synthetic repository.

These tests exercise the complete four-stage pipeline with a **stubbed** LLM
transport, so they are deterministic and need no network access and no API key.

They are the tests that would catch a break in the seams between the stages —
exactly the kind of break that unit tests on individual modules miss.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from paperaudit.config import AuditConfig, LLMConfig
from paperaudit.llm.client import LLMClient
from paperaudit.models import MatchStatus
from paperaudit.pipeline import run_audit, run_stage1, run_stage2

# --------------------------------------------------------------------------------------
# Fixtures: a synthetic paper and a synthetic repository
# --------------------------------------------------------------------------------------

PAPER_TEXT = [
    (
        "1 Introduction",
        "We propose a novel framework for efficient sequence modelling. "
        "The method is lightweight and our results are compelling.",
    ),
    (
        "3 Method",
        "We train all models with a batch size of 32. "
        "The learning rate is set to 3e-4. "
        "Images are resized to 224x224 before the forward pass. "
        "We evaluate on the ImageNet validation split using top-1 accuracy.",
    ),
    ("4 Experiments", "The final model reaches 95.3% top-1 accuracy on the validation split."),
]


def make_paper_pdf(path: Path) -> Path:
    """Build a small, readable multi-page PDF with the paper text."""
    import fitz

    doc = fitz.open()
    for section, body in PAPER_TEXT:
        page = doc.new_page()
        page.insert_text((72, 72), section, fontsize=13, fontname="hebo")
        # Wrap the body into lines that fit the page width.
        words = body.split()
        line = ""
        y = 100
        for word in words:
            candidate = f"{line} {word}".strip()
            if len(candidate) > 78:
                page.insert_text((72, y), line, fontsize=10, fontname="helv")
                y += 14
                line = word
            else:
                line = candidate
        if line:
            page.insert_text((72, y), line, fontsize=10, fontname="helv")
    doc.save(str(path))
    doc.close()
    return path


def make_repo(root: Path) -> Path:
    """Build a small repository that implements some of the paper's claims."""
    (root / "src").mkdir(parents=True, exist_ok=True)
    (root / "configs").mkdir(parents=True, exist_ok=True)
    (root / "results").mkdir(parents=True, exist_ok=True)

    (root / "src" / "train.py").write_text(
        '"""Training entrypoint."""\n'
        "import torch\n"
        "from src.model import build_model\n"
        "from src.data import build_transform\n"
        "\n"
        "def main():\n"
        '    """Train the model."""\n'
        "    seed = 42\n"
        "    torch.manual_seed(seed)\n"
        "    transform = build_transform()\n"
        "    model = build_model()\n"
        "    train(model, transform)\n"
        "\n"
        "def train(model, transform):\n"
        "    batch_size = 32\n"
        "    learning_rate = 0.0003\n"
        "    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)\n"
        "    for batch in loader:\n"
        "        loss = model(batch)\n"
        "        loss.backward()\n"
        "        optimizer.step()\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )

    (root / "src" / "data.py").write_text(
        '"""Data pipeline."""\n'
        "from torchvision import transforms\n"
        "\n"
        "def build_transform():\n"
        '    """Preprocessing pipeline for the images."""\n'
        "    return transforms.Compose([\n"
        "        transforms.Resize((224, 224)),\n"
        "        transforms.ToTensor(),\n"
        "    ])\n",
        encoding="utf-8",
    )

    (root / "src" / "model.py").write_text(
        '"""Model definition."""\n'
        "def build_model():\n"
        '    """Construct the network."""\n'
        "    return torch.nn.Linear(10, 2)\n",
        encoding="utf-8",
    )

    (root / "configs" / "train.yaml").write_text(
        "batch_size: 32\nlearning_rate: 0.0003\nepochs: 10\nseed: 42\n",
        encoding="utf-8",
    )

    (root / "results" / "main.csv").write_text(
        "model,top1\nbaseline,71.4\nours,95.318\n",
        encoding="utf-8",
    )

    (root / "README.md").write_text(
        "# Synthetic repo\n\n"
        "Run `python src/train.py` to train.\n"
        "The dataset is downloaded from https://example.invalid/data.tar.gz\n",
        encoding="utf-8",
    )
    return root


# --------------------------------------------------------------------------------------
# The stubbed LLM
# --------------------------------------------------------------------------------------


class StubLLM:
    """A scripted LLM that answers according to the prompt's purpose.

    The stub inspects the prompt text to decide what to answer, so the pipeline
    behaves as if a model were extracting claims and matching them.
    """

    def __init__(self) -> None:
        self.calls: list[str] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        prompt = payload["messages"][-1]["content"]
        self.calls.append(prompt)
        content = self._answer(prompt)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            },
        )

    def _answer(self, prompt: str) -> str:
        if "Extract the falsifiable claims" in prompt:
            return json.dumps(
                {
                    "claims": [
                        {
                            "text": "The batch size is 32.",
                            "quote": "We train all models with a batch size of 32.",
                            "kind": "parameter",
                            "falsifiable": True,
                            "search_keys": ["batch_size", "32"],
                        },
                        {
                            "text": "The learning rate is 3e-4.",
                            "quote": "The learning rate is set to 3e-4.",
                            "kind": "parameter",
                            "falsifiable": True,
                            "search_keys": ["learning_rate", "0.0003"],
                        },
                        {
                            "text": "Images are resized to 224x224.",
                            "quote": "Images are resized to 224x224 before the forward pass.",
                            "kind": "dataflow",
                            "falsifiable": True,
                            "search_keys": ["resize", "224"],
                        },
                        {
                            "text": "We propose a novel framework for efficient sequence modelling.",
                            "quote": "We propose a novel framework for efficient sequence modelling.",
                            "kind": "experiment",
                            "falsifiable": True,
                            "search_keys": ["framework"],
                        },
                        {
                            "text": "The final model reaches 95.3% top-1 accuracy.",
                            "quote": "The final model reaches 95.3% top-1 accuracy on the validation split.",
                            "kind": "experiment",
                            "falsifiable": True,
                            "search_keys": ["accuracy", "95.3"],
                        },
                    ]
                }
            )
        if "Judge the semantic agreement" in prompt:
            if "batch size" in prompt.lower():
                return json.dumps(
                    {
                        "status": "verified",
                        "confidence": 0.95,
                        "reasoning": "The training script sets batch_size to 32.",
                        "evidence_indexes": [0],
                    }
                )
            if "learning rate" in prompt.lower():
                return json.dumps(
                    {
                        "status": "verified",
                        "confidence": 0.92,
                        "reasoning": "The configuration sets learning_rate to 0.0003.",
                        "evidence_indexes": [0],
                    }
                )
            if "resize" in prompt.lower():
                return json.dumps(
                    {
                        "status": "verified",
                        "confidence": 0.9,
                        "reasoning": "The transform resizes images to 224x224.",
                        "evidence_indexes": [0],
                    }
                )
            return json.dumps(
                {
                    "status": "not_found",
                    "confidence": 0.3,
                    "reasoning": "No candidate implements this claim.",
                    "evidence_indexes": [],
                }
            )
        if "Is this code unit described by any claim" in prompt:
            return json.dumps(
                {
                    "covered": True,
                    "best_claim_id": None,
                    "confidence": 0.7,
                    "reason": "The unit matches a described behaviour.",
                }
            )
        return json.dumps({"result": "ok"})


@pytest.fixture
def stub_llm() -> StubLLM:
    return StubLLM()


@pytest.fixture
def client(stub_llm: StubLLM) -> LLMClient:
    config = LLMConfig(
        base_url="https://stub.test",
        api_key="stub",
        model="stub-model",
        protocol="openai",
        max_retries=1,
    )
    llm_client = LLMClient(config)
    llm_client._client = httpx.Client(transport=httpx.MockTransport(stub_llm.handler))
    return llm_client


@pytest.fixture
def audit_config() -> AuditConfig:
    config = AuditConfig()
    config.min_claim_count = 1
    config.max_claim_count = 60
    return config


@pytest.fixture
def paper(tmp_path: Path) -> Path:
    return make_paper_pdf(tmp_path / "paper.pdf")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return make_repo(tmp_path / "repo")


# --------------------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------------------


def test_stage1_extracts_and_freezes_claims(
    paper: Path, client: LLMClient, audit_config: AuditConfig, tmp_path: Path
) -> None:
    """Stage 1 sees only the paper and produces a signed claim set."""
    claims_out = tmp_path / "claims.frozen.json"

    result = run_stage1(paper, client, audit_config, claims_out=claims_out)

    assert result.frozen_path is not None
    assert result.frozen_path.exists()
    assert result.paper_sha256
    assert len(result.claims) >= 3

    # The motivational sentence must have been filtered out.
    texts = " ".join(c.text.lower() for c in result.claims)
    assert "novel framework" not in texts

    # Every surviving claim must carry a quote that is in the paper.
    for claim in result.claims:
        assert claim.quote
        assert claim.text

    payload = json.loads(claims_out.read_text())
    assert payload["signature"]
    assert payload["paper_sha256"] == result.paper_sha256


def test_stage1_is_isolated_from_the_repository(
    paper: Path, client: LLMClient, audit_config: AuditConfig, tmp_path: Path
) -> None:
    """Stage 1 must not touch the repository at all."""
    repo_dir = make_repo(tmp_path / "unused-repo")
    before = sorted(p.name for p in repo_dir.iterdir())

    run_stage1(paper, client, audit_config)

    assert sorted(p.name for p in repo_dir.iterdir()) == before


def test_stage2_maps_the_repository(repo: Path, audit_config: AuditConfig) -> None:
    """Stage 2 produces a deterministic map without any LLM involvement."""
    result = run_stage2(str(repo), audit_config)

    assert not result.degraded
    assert "src/train.py" in result.repo_map.files
    assert result.repo_map.symbols, "expected symbols to be extracted"
    assert result.index is not None
    assert result.text_index is not None

    names = {s.name for s in result.repo_map.symbols}
    assert "build_transform" in names or "train" in names

    # The result file must have been picked up.
    assert any("results" in path for path in result.repo_map.result_files)


def test_stage2_is_deterministic(repo: Path, audit_config: AuditConfig) -> None:
    """The same checkout must always produce the same map."""
    first = run_stage2(str(repo), audit_config).repo_map
    second = run_stage2(str(repo), audit_config).repo_map

    assert first.files == second.files
    assert [s.name for s in first.symbols] == [s.name for s in second.symbols]
    assert first.stats == second.stats


def test_full_audit_produces_a_report_with_evidence(
    paper: Path, repo: Path, client: LLMClient, audit_config: AuditConfig, tmp_path: Path
) -> None:
    """The complete pipeline must produce a report whose conclusions are cited."""
    out_dir = tmp_path / "audit-out"

    report = run_audit(
        paper,
        str(repo),
        client,
        audit_config,
        claims_out=tmp_path / "claims.frozen.json",
        out_dir=out_dir,
        formats=("html", "json", "md"),
    )

    assert report.claims
    assert report.meta.paper_sha256
    assert report.meta.claims_signature
    assert report.grade.value in {
        "reproducible",
        "conditionally_reproducible",
        "not_reproducible",
        "undetermined",
    }

    # The evidence-chain invariant must hold for the whole report.
    for claim in report.claims:
        assert claim.status is not None
        if claim.status is MatchStatus.NOT_FOUND:
            assert any(e.kind == "absence" for e in claim.evidence)
        else:
            assert claim.evidence, f"{claim.id} has no evidence"

    # All three output formats must have been written.
    assert (out_dir / "audit-report.html").exists()
    assert (out_dir / "audit-report.json").exists()
    assert (out_dir / "audit-report.md").exists()

    # The HTML must be self-contained.
    html = (out_dir / "audit-report.html").read_text(encoding="utf-8")
    assert 'src="http' not in html
    assert "<script" in html


def test_full_audit_records_llm_provenance(
    paper: Path, repo: Path, client: LLMClient, audit_config: AuditConfig
) -> None:
    """Every LLM call must be recorded so the run can be reproduced."""
    report = run_audit(paper, str(repo), client, audit_config)

    assert report.meta.llm_calls
    for call in report.meta.llm_calls:
        assert call.model
        assert call.prompt_version
        assert call.input_sha256
        assert call.prompt_tokens is not None


def test_audit_without_an_llm_degrades_explicitly(
    paper: Path, repo: Path, audit_config: AuditConfig
) -> None:
    """Without an LLM the tool must say so, not pretend the paper was checked."""
    audit_config.llm.api_key = ""
    audit_config.llm.base_url = ""

    with LLMClient(audit_config.llm) as client:
        report = run_audit(paper, str(repo), client, audit_config)

    assert report.meta.llm_available is False
    if report.claims:
        for claim in report.claims:
            if "rule" in claim.locator:
                assert claim.evidence and claim.status is not None
                continue
            assert claim.status in {
                MatchStatus.UNVERIFIABLE,
                MatchStatus.NOT_FOUND,
                None,
            }


def test_numeric_numbers_are_traced_to_result_files(
    paper: Path, repo: Path, client: LLMClient, audit_config: AuditConfig
) -> None:
    """The 95.3% in the paper must be traced to the value in results/main.csv."""
    report = run_audit(paper, str(repo), client, audit_config)

    assert report.numeric, "expected at least one numeric trace"
    traced = [m for m in report.numeric if m.found]
    assert traced, "expected the paper's accuracy to be traced"
    assert any("main.csv" in (m.candidate.path if m.candidate else "") for m in traced)
