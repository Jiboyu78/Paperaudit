"""Tests for the reverse scan: important code that no claim covers."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from paperaudit.compare.reverse import (
    MIN_IMPORTANCE,
    reverse_scan,
    score_importance,
    select_important_units,
)
from paperaudit.config import LLMConfig
from paperaudit.llm.client import LLMClient
from paperaudit.models import Claim, ClaimKind, CodeSymbol, RepoMap
from paperaudit.repo.mapper import build_repo_map


def _sym(
    name: str,
    kind: str = "function",
    path: str = "src/model.py",
    line: int = 1,
    docstring: str = "",
) -> CodeSymbol:
    return CodeSymbol(
        name=name,
        kind=kind,
        path=path,
        line=line,
        signature=f"def {name}():",
        docstring=docstring,
    )


# --------------------------------------------------------------------------------------
# score_importance
# --------------------------------------------------------------------------------------


def test_config_key_scores_at_least_three() -> None:
    # config keys are the paper-facing surface of the implementation: +3 alone.
    assert score_importance(_sym("batch_size", kind="config_key")) >= MIN_IMPORTANCE + 1


def test_loss_function_is_important() -> None:
    assert score_importance(_sym("compute_loss")) >= MIN_IMPORTANCE


def test_snake_case_loss_scores_like_a_plain_loss() -> None:
    """``compute_loss`` must score the same as ``loss`` (segment boundary)."""
    assert score_importance(_sym("compute_loss")) == score_importance(_sym("loss"))


def test_word_interior_is_not_matched() -> None:
    """``glossary`` must not trigger the loss rule (no false positives)."""
    assert score_importance(_sym("glossary")) < MIN_IMPORTANCE


def test_optimizer_code_is_important() -> None:
    assert score_importance(_sym("configure_optimizer")) >= MIN_IMPORTANCE


def test_build_prefixed_factory_is_trivial() -> None:
    """``build_`` factories are convention noise, never reported."""
    assert score_importance(_sym("build_optimizer")) < MIN_IMPORTANCE


def test_preprocessing_is_important() -> None:
    assert score_importance(_sym("preprocess_images")) >= MIN_IMPORTANCE


def test_evaluation_metric_is_important() -> None:
    assert score_importance(_sym("evaluate_model")) >= MIN_IMPORTANCE


def test_trivial_utility_below_threshold() -> None:
    assert score_importance(_sym("utils")) < MIN_IMPORTANCE
    assert score_importance(_sym("logger")) < MIN_IMPORTANCE
    assert score_importance(_sym("set_seed")) < MIN_IMPORTANCE


def test_plain_function_below_threshold() -> None:
    assert score_importance(_sym("generic_helper")) < MIN_IMPORTANCE


# --------------------------------------------------------------------------------------
# select_important_units
# --------------------------------------------------------------------------------------


def test_select_important_units_filters_and_sorts() -> None:
    repo = RepoMap()
    repo.symbols = [
        _sym("utils", line=1),
        _sym("compute_loss", line=2),
        _sym("batch_size", kind="config_key", path="configs/train.yaml", line=1),
        _sym("preprocess_images", line=3),
    ]
    units = select_important_units(repo)
    names = [u.name for u in units]
    assert "utils" not in names
    assert "batch_size" in names
    # Higher importance first.
    assert names.index("batch_size") < names.index("compute_loss")


def test_select_important_units_respects_limit() -> None:
    repo = RepoMap()
    repo.symbols = [_sym(f"compute_loss_{i}", line=i + 1) for i in range(10)]
    units = select_important_units(repo, limit=3)
    assert len(units) == 3


# --------------------------------------------------------------------------------------
# reverse_scan
# --------------------------------------------------------------------------------------


@pytest.fixture()
def repo_with_loss(tmp_path: Path) -> Path:
    src = tmp_path / "src"
    src.mkdir(parents=True)
    (src / "train.py").write_text(
        "def main():\n"
        "    model = build_model()\n"
        "    loss = compute_contrastive_loss(model)\n"
        "\n"
        "def compute_contrastive_loss(model):\n"
        "    return 0.0\n",
        encoding="utf-8",
    )
    (src / "evaluate.py").write_text(
        "def evaluate_accuracy(model):\n    return 0.0\n",
        encoding="utf-8",
    )
    return tmp_path


def _claim(text: str, quote: str, keys: list[str], cid: str = "C-001") -> Claim:
    return Claim(
        id=cid,
        kind=ClaimKind.EQUATION,
        text=text,
        quote=quote,
        search_keys=keys,
        section="Methods",
        page=1,
    )


def _client(handler) -> LLMClient:
    config = LLMConfig(
        base_url="https://example.test",
        api_key="secret",
        model="test-model",
        protocol="openai",
        max_retries=1,
    )
    client = LLMClient(config)
    client._client = httpx.Client(transport=httpx.MockTransport(handler))
    return client


def test_reverse_scan_without_important_units_returns_note(tmp_path: Path) -> None:
    repo = build_repo_map(str(tmp_path))
    client = _client(lambda request: httpx.Response(500))
    result = reverse_scan(repo, [], client, str(tmp_path))
    assert result.undocumented == []
    assert result.note


def test_reverse_scan_without_claims_returns_note(repo_with_loss: Path) -> None:
    repo = build_repo_map(str(repo_with_loss))
    client = _client(lambda request: httpx.Response(500))
    result = reverse_scan(repo, [], client, str(repo_with_loss))
    assert result.note
    assert result.units_scanned == 0


def test_reverse_scan_without_llm_is_explicit(repo_with_loss: Path) -> None:
    repo = build_repo_map(str(repo_with_loss))
    claims = [_claim("InfoNCE loss", "we use InfoNCE", ["infonce"])]
    config = LLMConfig(base_url="", api_key="", model="")
    client = LLMClient(config)
    assert not client.available()
    result = reverse_scan(repo, claims, client, str(repo_with_loss))
    assert result.llm_available is False
    assert result.note


def test_reverse_scan_reports_uncovered_important_unit(repo_with_loss: Path) -> None:
    """A loss function no claim mentions is reported as undocumented."""
    repo = build_repo_map(str(repo_with_loss))
    claims = [
        _claim("AdamW optimizer", "We optimise with AdamW.", ["adamw"], cid="C-001"),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        prompt = payload["messages"][-1]["content"]
        assert "reverse" in prompt.lower() or "unit" in prompt.lower()
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "covered": False,
                                    "best_claim_id": None,
                                    "confidence": 0.9,
                                    "reason": "no claim describes this loss",
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    client = _client(handler)
    result = reverse_scan(repo, claims, client, str(repo_with_loss))
    names = {u.symbol.name if u.symbol else "" for u in result.undocumented}
    assert "compute_contrastive_loss" in names


def test_reverse_scan_skips_units_covered_by_search_keys(tmp_path: Path) -> None:
    """The deterministic pre-filter avoids an LLM call when keys match."""
    src = tmp_path / "src"
    src.mkdir(parents=True)
    (src / "train.py").write_text(
        "def main():\n"
        "    model = None\n"
        "    loss = compute_contrastive_loss(model)\n"
        "\n"
        "def compute_contrastive_loss(model):\n"
        "    return 0.0\n",
        encoding="utf-8",
    )
    repo = build_repo_map(str(tmp_path))
    claims = [
        _claim(
            "Contrastive loss",
            "We use a contrastive loss.",
            ["compute_contrastive_loss"],
            cid="C-001",
        )
    ]
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append("hit")
        return httpx.Response(500)

    client = _client(handler)
    result = reverse_scan(repo, claims, client, str(repo_with_loss))
    assert calls == []  # pre-filter handled it, no LLM call was attempted
    loss_names = [
        u.symbol.name
        for u in result.undocumented
        if u.symbol and u.symbol.name == "compute_contrastive_loss"
    ]
    assert loss_names == []


def test_undocumented_unit_carries_evidence_and_reason(repo_with_loss: Path) -> None:
    repo = build_repo_map(str(repo_with_loss))
    claims = [_claim("AdamW", "AdamW.", ["adamw"])]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "covered": False,
                                    "best_claim_id": None,
                                    "confidence": 0.9,
                                    "reason": "not described",
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    client = _client(handler)
    result = reverse_scan(repo, claims, client, str(repo_with_loss))
    for unit in result.undocumented:
        assert unit.path  # location is recorded
        assert unit.importance >= MIN_IMPORTANCE
