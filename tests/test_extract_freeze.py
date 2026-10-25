"""Direct tests for claim extraction and freezing.

Stage 1 is the anti-hallucination boundary of the whole audit, so its
degradation paths, quote-location logic and signature machinery get direct
tests here (the pipeline tests cover them only indirectly).
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from paperaudit.claims.extract import (
    CandidateClaim,
    ExtractionResult,
    _batches,
    _group_paragraphs_by_section,
    _parse_candidates,
    _should_skip_section,
    extract_claims,
)
from paperaudit.claims.freeze import (
    file_sha256,
    freeze_claims,
    load_frozen,
    save_frozen,
    verify_frozen_file,
)
from paperaudit.config import LLMConfig
from paperaudit.llm.client import LLMClient, LLMUnavailable
from paperaudit.models import Claim, ClaimKind, Paragraph, ParsedPaper


def _paper(paragraphs: list[tuple[str, str, int]]) -> ParsedPaper:
    return ParsedPaper(
        paragraphs=[
            Paragraph(text=text, section=section, page=page, index=i)
            for i, (section, text, page) in enumerate(paragraphs)
        ]
    )


# --------------------------------------------------------------------------------------
# section grouping / skipping
# --------------------------------------------------------------------------------------


def test_references_and_acknowledgments_are_skipped() -> None:
    for title in ("References", "Acknowledgments", "Appendix A", "Bibliography"):
        assert _should_skip_section(title), title


def test_content_sections_are_kept() -> None:
    for title in ("3 Method", "4 Experiments", "Results and Analysis"):
        assert not _should_skip_section(title), title


def test_paragraphs_are_grouped_by_section() -> None:
    paper = _paper(
        [
            ("1 Introduction", "intro one", 1),
            ("1 Introduction", "intro two", 1),
            ("2 Method", "method one", 2),
        ]
    )
    groups = _group_paragraphs_by_section(paper)
    assert [(title, len(paras)) for title, paras in groups] == [
        ("1 Introduction", 2),
        ("2 Method", 1),
    ]


def test_batching_splits_paragraphs() -> None:
    paragraphs = [{"text": f"p{i}", "index": i} for i in range(25)]
    batches = _batches(paragraphs, 12)
    assert [len(b) for b in batches] == [12, 12, 1]


# --------------------------------------------------------------------------------------
# extraction degradation
# --------------------------------------------------------------------------------------


def test_extraction_without_llm_degrades_explicitly() -> None:
    client = LLMClient(LLMConfig(base_url="", api_key="", model=""))
    result = extract_claims(_paper([("3 Method", "x" * 200, 1)]), client)
    assert result.degraded
    assert result.llm_available is False
    assert result.candidates == []
    assert "no LLM endpoint" in result.error


def test_extraction_skips_short_and_reference_sections() -> None:
    class Stub:
        def available(self) -> bool:
            return True

        calls: list[str] = []  # noqa: RUF012

        def complete_json(self, prompt, **kwargs):
            Stub.calls.append(prompt)
            return {"claims": []}

    paper = _paper(
        [
            ("Abstract", "too short", 1),  # below min_paragraph_chars
            ("References", "some reference text " * 20, 1),  # skipped by title
            ("3 Method", "the method section " * 20, 2),  # processed
        ]
    )
    result = extract_claims(paper, Stub())  # type: ignore[arg-type]
    assert result.sections_skipped == 2
    assert len(Stub.calls) == 1
    assert "the method section" in Stub.calls[0]


# --------------------------------------------------------------------------------------
# candidate parsing (the quote-location contract)
# --------------------------------------------------------------------------------------


def _paragraphs() -> list[dict[str, object]]:
    return [
        {"text": "We train with a batch size of 32 on 8 GPUs.", "page": 3, "index": 7},
        {"text": "The learning rate is 3e-4.", "page": 4, "index": 8},
    ]


def test_parse_candidates_locates_the_paragraph_of_a_quote() -> None:
    payload = {
        "claims": [
            {
                "text": "The learning rate is 3e-4.",
                "quote": "The learning rate is 3e-4.",
                "kind": "parameter",
                "falsifiable": True,
                "search_keys": ["learning_rate"],
            }
        ]
    }
    out = _parse_candidates(payload, _paragraphs(), "3 Method")
    assert len(out) == 1
    assert out[0].page == 4
    assert out[0].paragraph_index == 8


def test_parse_candidates_falls_back_to_first_paragraph() -> None:
    """A quote that cannot be located still records where the section starts."""
    payload = {
        "claims": [
            {
                "text": "Something.",
                "quote": "not present anywhere",
                "kind": "experiment",
            }
        ]
    }
    out = _parse_candidates(payload, _paragraphs(), "3 Method")
    assert out[0].page == 3
    assert out[0].paragraph_index == 7


def test_parse_candidates_rejects_malformed_items() -> None:
    payload = {
        "claims": [
            {"text": "", "quote": "x"},  # empty text
            {"text": "y", "quote": ""},  # empty quote
            "not-a-dict",  # not a dict
            {"text": "ok", "quote": "We train with a batch size of 32", "kind": "nonsense"},
        ]
    }
    out = _parse_candidates(payload, _paragraphs(), "3 Method")
    assert len(out) == 1
    # Unknown kinds fall back to EXPERIMENT but keep the model's guess.
    assert out[0].kind is ClaimKind.EXPERIMENT
    assert out[0].model_kind is None


def test_parse_candidates_infers_search_keys_when_missing() -> None:
    payload = {"claims": [{"text": "The batch size is 32.", "quote": "batch size of 32"}]}
    out = _parse_candidates(payload, _paragraphs(), "3 Method")
    assert out[0].search_keys  # inferred rather than empty


def test_parse_candidates_rejects_non_dict_payload() -> None:
    assert _parse_candidates(["nope"], _paragraphs(), "s") == []
    assert _parse_candidates({"claims": "nope"}, _paragraphs(), "s") == []


def test_parse_candidates_coerces_loose_page_values() -> None:
    paragraphs = [{"text": "quote here", "page": "5", "index": "9"}]
    payload = {"claims": [{"text": "t", "quote": "quote here", "kind": "dataflow"}]}
    out = _parse_candidates(payload, paragraphs, "s")
    assert out[0].page == 5
    assert out[0].paragraph_index == 9


# --------------------------------------------------------------------------------------
# freeze / tamper detection
# --------------------------------------------------------------------------------------


def _claims() -> list[Claim]:
    return [
        Claim(
            id="C-001",
            kind=ClaimKind.PARAMETER,
            text="The batch size is 32.",
            quote="batch size of 32",
            search_keys=["batch_size"],
            section="3 Method",
            page=3,
        )
    ]


def test_freeze_signs_and_roundtrips(tmp_path: Path) -> None:
    frozen = freeze_claims(_claims(), paper_sha256="a" * 64, paper_title="T")
    assert frozen.signature
    path = save_frozen(frozen, tmp_path / "f.json")
    loaded = load_frozen(path)
    assert loaded.signature == frozen.signature
    assert [c.id for c in loaded.claims] == ["C-001"]


def test_load_frozen_rejects_a_tampered_claim(tmp_path: Path) -> None:
    path = save_frozen(freeze_claims(_claims(), paper_sha256="a" * 64), tmp_path / "f.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["claims"][0]["text"] = "The batch size is 128."
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="signature"):
        load_frozen(path)


def test_load_frozen_rejects_an_unsigned_file(tmp_path: Path) -> None:
    path = tmp_path / "f.json"
    payload = save_frozen(freeze_claims(_claims(), paper_sha256="a" * 64), path)
    data = json.loads(payload.read_text(encoding="utf-8"))
    data["signature"] = ""
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="no signature"):
        load_frozen(path)


def test_verify_frozen_file_reports_each_failure_mode(tmp_path: Path) -> None:
    ok_path = save_frozen(freeze_claims(_claims(), paper_sha256="a" * 64), tmp_path / "ok.json")
    assert verify_frozen_file(ok_path)[0] is True

    missing = verify_frozen_file(tmp_path / "missing.json")
    assert missing[0] is False
    assert "cannot read" in missing[1]

    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    invalid = verify_frozen_file(broken)
    assert invalid[0] is False

    unsigned = tmp_path / "unsigned.json"
    data = json.loads(ok_path.read_text(encoding="utf-8"))
    data["signature"] = ""
    unsigned.write_text(json.dumps(data), encoding="utf-8")
    nosig = verify_frozen_file(unsigned)
    assert nosig[0] is False
    assert "no signature" in nosig[1]


def test_file_sha256_is_stable(tmp_path: Path) -> None:
    path = tmp_path / "bin"
    path.write_bytes(b"paperaudit")
    assert file_sha256(path) == file_sha256(path)
    assert len(file_sha256(path)) == 64


def test_file_sha256_missing_file_raises(tmp_path: Path) -> None:
    """A missing paper is an error, never a silently-empty fingerprint."""
    with pytest.raises(FileNotFoundError):
        file_sha256(tmp_path / "nope")


# --------------------------------------------------------------------------------------
# LLMUnavailable propagates out of extraction (never silently swallowed)
# --------------------------------------------------------------------------------------


def test_extraction_propagates_llm_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "x"}}]})

    config = LLMConfig(
        base_url="https://example.test", api_key="k", model="m", protocol="openai", max_retries=1
    )
    client = LLMClient(config)
    client._client = httpx.Client(transport=httpx.MockTransport(handler))

    def unavailable(self, *args, **kwargs):
        raise LLMUnavailable("endpoint down")

    original = LLMClient.complete_json
    LLMClient.complete_json = unavailable  # type: ignore[method-assign]
    try:
        with pytest.raises(LLMUnavailable):
            extract_claims(_paper([("3 Method", "x" * 200, 1)]), client)
    finally:
        LLMClient.complete_json = original  # type: ignore[method-assign]
    _ = handler


def test_extraction_result_degraded_flag() -> None:
    result = ExtractionResult()
    assert not result.degraded
    result.error = "boom"
    assert result.degraded
    result.error = ""
    result.llm_available = False
    assert result.degraded


def test_candidate_claim_defaults() -> None:
    claim = CandidateClaim(text="t", quote="q", kind=ClaimKind.EQUATION)
    assert claim.falsifiable is True
    assert claim.search_keys == []
    assert claim.model_kind is None
