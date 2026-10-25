"""Tests for the claim extraction, filtering and freezing stages."""

from __future__ import annotations

import json

import pytest

from paperaudit.claims.extract import CandidateClaim, ExtractionResult
from paperaudit.claims.filter import (
    FilterStats,
    filter_candidates,
    normalize_text,
    quote_is_present,
)
from paperaudit.claims.freeze import (
    freeze_claims,
    load_frozen,
    save_frozen,
    verify_frozen_file,
)
from paperaudit.claims.kinds import classify_kind, infer_search_keys, is_motivational
from paperaudit.models import Claim, ClaimKind, FrozenClaims, Paragraph, ParsedPaper


def make_paper(paragraphs: list[str]) -> ParsedPaper:
    """Build a minimal ParsedPaper from paragraph texts."""
    return ParsedPaper(
        path="synthetic.pdf",
        sha256="a" * 64,
        title="A Synthetic Paper",
        n_pages=1,
        paragraphs=[
            Paragraph(text=text, page=1, index=i, section="3 Method")
            for i, text in enumerate(paragraphs)
        ],
    )


# --------------------------------------------------------------------------------------
# kinds
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("We train all models with a batch size of 32.", ClaimKind.PARAMETER),
        ("Images are resized to 224x224 before the forward pass.", ClaimKind.DATAFLOW),
        ("We evaluate on the ImageNet validation split.", ClaimKind.EXPERIMENT),
        ("The objective is L_total = L1 + 0.5 * L2 = ", ClaimKind.EQUATION),
    ],
)
def test_classify_kind_by_text(text: str, expected: ClaimKind) -> None:
    assert classify_kind(text) is expected


def test_classify_kind_prefers_rules_over_model_hint() -> None:
    """A hyperparameter with a value is a parameter claim even if the model said otherwise."""
    text = "The learning rate is set to 0.001."
    assert classify_kind(text, llm_hint=ClaimKind.EXPERIMENT) is ClaimKind.PARAMETER


def test_is_motivational() -> None:
    assert is_motivational("We propose a novel framework for efficient inference.")
    assert is_motivational("Extensive experiments demonstrate the effectiveness of our method.")
    assert not is_motivational("The batch size is set to 32.")


def test_infer_search_keys() -> None:
    keys = infer_search_keys("We use batch_size=32 with AdamW and lr 3e-4")
    assert any("batch_size" in k for k in keys)
    assert any(k.isdigit() for k in keys)


# --------------------------------------------------------------------------------------
# filter
# --------------------------------------------------------------------------------------


def test_normalize_text_collapses_whitespace() -> None:
    assert normalize_text("a\n  b\tc") == "a b c"


def test_quote_is_present_across_linebreaks() -> None:
    haystack = "We train all models\nwith a batch size of 32."
    assert quote_is_present("batch size of 32", haystack)


def test_quote_is_present_rejects_paraphrase() -> None:
    haystack = "We train all models with a batch size of 32."
    assert not quote_is_present("the batch size was thirty-two", haystack)


def _candidate(text: str, quote: str, kind: ClaimKind = ClaimKind.PARAMETER) -> CandidateClaim:
    return CandidateClaim(
        text=text,
        quote=quote,
        kind=kind,
        search_keys=["batch_size", "32"],
        page=1,
        section="3 Method",
        paragraph_index=0,
    )


def test_filter_rejects_unverifiable_quote() -> None:
    """A claim whose quote is not in the paper must never survive."""
    paper = make_paper(["We train all models with a batch size of 32."])
    candidates = [_candidate("Batch size is 32", "the batch size is thirty two")]

    claims, stats = filter_candidates(candidates, paper)

    assert claims == []
    assert stats.dropped_unverifiable_quote == 1
    assert stats.kept == 0


def test_filter_keeps_verified_quote() -> None:
    paper = make_paper(["We train all models with a batch size of 32."])
    candidates = [_candidate("Batch size is 32", "batch size of 32")]

    claims, stats = filter_candidates(candidates, paper)

    assert len(claims) == 1
    assert claims[0].kind is ClaimKind.PARAMETER
    assert stats.kept == 1


def test_filter_drops_motivational_claims() -> None:
    paper = make_paper(["We propose a novel framework for image classification."])
    candidates = [
        CandidateClaim(
            text="We propose a novel framework for image classification.",
            quote="We propose a novel framework for image classification.",
            kind=ClaimKind.EXPERIMENT,
            search_keys=["framework"],
            page=1,
            section="1 Intro",
            paragraph_index=0,
        )
    ]

    claims, stats = filter_candidates(candidates, paper)

    assert claims == []
    assert stats.dropped_motivational == 1


def test_filter_drops_duplicates() -> None:
    paper = make_paper(["We train all models with a batch size of 32."])
    candidates = [
        _candidate("The batch size is set to 32", "batch size of 32"),
        _candidate("The batch size is set to 32", "batch size of 32"),
    ]

    claims, stats = filter_candidates(candidates, paper)

    assert len(claims) == 1
    assert stats.dropped_duplicate == 1


def test_filter_assigns_sequential_ids() -> None:
    paper = make_paper(["We train all models with a batch size of 32."])
    candidates = [_candidate("Batch size is 32", "batch size of 32")]

    claims, _ = filter_candidates(candidates, paper)

    assert claims[0].id == "C-001"


def test_filter_applies_quota() -> None:
    """When there are too many claims, the quota keeps a spread across sections."""
    paragraphs = [f"Step {i} uses learning rate 0.00{i}." for i in range(20)]
    paper = ParsedPaper(
        paragraphs=[
            Paragraph(text=t, page=1, index=i, section=f"3.{i} Sub")
            for i, t in enumerate(paragraphs)
        ]
    )
    candidates = [
        CandidateClaim(
            text=f"Step {i} uses learning rate 0.00{i}.",
            quote=f"learning rate 0.00{i}",
            kind=ClaimKind.PARAMETER,
            search_keys=["learning_rate"],
            page=1,
            section=f"3.{i} Sub",
            paragraph_index=i,
        )
        for i in range(20)
    ]

    claims, stats = filter_candidates(candidates, paper, max_claims=10)

    assert len(claims) == 10
    assert stats.notes  # the trim is recorded


def test_filter_never_pads_below_the_minimum() -> None:
    """A short paper must yield a short claim list, not an invented one."""
    paper = make_paper(["We train all models with a batch size of 32."])
    candidates = [_candidate("Batch size is 32", "batch size of 32")]

    claims, _ = filter_candidates(candidates, paper, min_claims=25)

    assert len(claims) == 1


# --------------------------------------------------------------------------------------
# freeze
# --------------------------------------------------------------------------------------


def test_freeze_signs_and_verifies() -> None:
    claim = Claim(
        id="C-001",
        kind=ClaimKind.PARAMETER,
        text="Batch size is 32",
        quote="batch size of 32",
        page=1,
    )
    frozen = freeze_claims([claim], paper_sha256="b" * 64)

    assert frozen.signature
    assert frozen.verify()


def test_frozen_signature_detects_tampering() -> None:
    claim = Claim(
        id="C-001",
        kind=ClaimKind.PARAMETER,
        text="Batch size is 32",
        quote="batch size of 32",
        page=1,
    )
    frozen = freeze_claims([claim], paper_sha256="b" * 64)
    frozen.claims[0].text = "Batch size is 64"

    assert not frozen.verify()


def test_save_and_load_roundtrip(tmp_path) -> None:
    claim = Claim(
        id="C-001",
        kind=ClaimKind.PARAMETER,
        text="Batch size is 32",
        quote="batch size of 32",
        page=1,
    )
    frozen = freeze_claims([claim], paper_sha256="b" * 64)
    path = save_frozen(frozen, tmp_path / "claims.frozen.json")

    loaded = load_frozen(path)

    assert loaded.signature == frozen.signature
    assert len(loaded.claims) == 1


def test_load_rejects_tampered_file(tmp_path) -> None:
    claim = Claim(
        id="C-001",
        kind=ClaimKind.PARAMETER,
        text="Batch size is 32",
        quote="batch size of 32",
        page=1,
    )
    frozen = freeze_claims([claim], paper_sha256="b" * 64)
    path = save_frozen(frozen, tmp_path / "claims.frozen.json")

    payload = json.loads(path.read_text())
    payload["claims"][0]["text"] = "Batch size is 64"
    path.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match="signature mismatch"):
        load_frozen(path)


def test_verify_frozen_file_reports_tampering(tmp_path) -> None:
    path = tmp_path / "claims.frozen.json"
    path.write_text(json.dumps({"paper_sha256": "x", "claims": []}))

    ok, message = verify_frozen_file(path)

    assert not ok
    assert "signature" in message


def test_frozen_signature_is_stable_across_key_order() -> None:
    """The signature must not depend on dict ordering inside a claim."""
    claim_a = Claim(id="C-001", kind=ClaimKind.PARAMETER, text="t", quote="q", page=1)
    frozen_a = freeze_claims([claim_a], paper_sha256="c" * 64)

    payload = frozen_a.model_dump(mode="json")
    reordered = FrozenClaims.model_validate(payload)
    reordered.claims[0].model_fields_set  # noqa: B018 - touching the model

    assert reordered.compute_signature() == frozen_a.signature


def test_extraction_result_reports_degraded_state() -> None:
    result = ExtractionResult(llm_available=False, error="no endpoint")
    assert result.degraded


def test_filter_stats_start_at_zero() -> None:
    assert FilterStats().input_count == 0
