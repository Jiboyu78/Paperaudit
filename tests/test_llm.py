"""Tests for the LLM access layer.

No test here contacts a real endpoint: the HTTP transport is stubbed so the
provenance bookkeeping can be verified deterministically.
"""

from __future__ import annotations

import json

import httpx
import pytest

from paperaudit.config import LLMConfig
from paperaudit.llm.client import (
    LLMClient,
    LLMError,
    LLMUnavailable,
    extract_json,
)
from paperaudit.llm.prompts import (
    EXTRACT_SYSTEM,
    EXTRACT_VERSION,
    MATCH_SYSTEM,
    build_extract_prompt,
    build_match_prompt,
    build_reverse_prompt,
)

# --------------------------------------------------------------------------------------
# JSON extraction
# --------------------------------------------------------------------------------------


def test_extract_json_plain_object() -> None:
    assert extract_json('{"a": 1}') == {"a": 1}


def test_extract_json_strips_code_fence() -> None:
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_extract_json_finds_embedded_object() -> None:
    text = 'Here is the result:\n{"claims": [{"text": "x"}]}\nHope that helps.'
    assert extract_json(text) == {"claims": [{"text": "x"}]}


def test_extract_json_parses_array() -> None:
    assert extract_json("[1, 2, 3]") == [1, 2, 3]


def test_extract_json_raises_on_garbage() -> None:
    with pytest.raises(LLMError):
        extract_json("no json at all")


def test_extract_json_raises_on_empty() -> None:
    with pytest.raises(LLMError):
        extract_json("   ")


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------


def test_protocol_detection_anthropic() -> None:
    config = LLMConfig(base_url="https://api.anthropic.com", api_key="k")
    assert config.resolved_protocol() == "anthropic"


def test_protocol_detection_defaults_to_openai() -> None:
    config = LLMConfig(base_url="https://api.teamorouter.cn", api_key="k")
    assert config.resolved_protocol() == "openai"


def test_endpoint_url_adds_v1_when_missing() -> None:
    config = LLMConfig(base_url="https://api.teamorouter.cn", api_key="k")
    assert config.endpoint_url() == "https://api.teamorouter.cn/v1/chat/completions"


def test_endpoint_url_keeps_existing_v1() -> None:
    config = LLMConfig(base_url="https://modelflare.dev/v1", api_key="k")
    assert config.endpoint_url() == "https://modelflare.dev/v1/chat/completions"


def test_endpoint_url_for_anthropic_protocol() -> None:
    config = LLMConfig(base_url="https://api.anthropic.com", api_key="k", protocol="anthropic")
    assert config.endpoint_url() == "https://api.anthropic.com/v1/messages"


def test_explicit_protocol_wins() -> None:
    config = LLMConfig(base_url="https://example.com", api_key="k", protocol="openai")
    assert config.resolved_protocol() == "openai"


def test_is_configured_requires_key_and_url() -> None:
    assert not LLMConfig().is_configured()
    assert not LLMConfig(base_url="https://x").is_configured()
    assert LLMConfig(base_url="https://x", api_key="k").is_configured()


# --------------------------------------------------------------------------------------
# Client behaviour
# --------------------------------------------------------------------------------------


def _client_with_handler(handler, **overrides) -> LLMClient:
    config = LLMConfig(
        base_url="https://example.test",
        api_key="secret",
        model="test-model",
        protocol="openai",
        max_retries=2,
    )
    for key, value in overrides.items():
        setattr(config, key, value)

    client = LLMClient(config)
    client._client = httpx.Client(transport=httpx.MockTransport(handler))
    return client


def test_complete_returns_text_and_records_provenance() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "hello"}}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 3},
            },
        )

    with _client_with_handler(handler) as client:
        reply = client.complete(
            "hi",
            purpose="test",
            prompt_version="v1",
        )

    assert reply == "hello"
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call.model == "test-model"
    assert call.prompt_version == "v1"
    assert call.purpose == "test"
    assert call.input_sha256 and call.output_sha256
    assert call.prompt_tokens == 11
    assert call.completion_tokens == 3


def test_complete_json_parses_the_reply() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"status": "verified"}'}}]},
        )

    with _client_with_handler(handler) as client:
        payload = client.complete_json("hi", purpose="test")

    assert payload == {"status": "verified"}


def test_http_error_is_retried_then_raises() -> None:
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        return httpx.Response(500, text="boom")

    with _client_with_handler(handler, max_retries=2) as client, pytest.raises(LLMError):
        client.complete("hi", purpose="test")

    assert attempts["n"] == 2


def test_unavailable_client_raises_before_any_request() -> None:
    client = LLMClient(LLMConfig())
    with pytest.raises(LLMUnavailable):
        client.complete("hi")


def test_anthropic_protocol_sends_expected_shape() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 5, "output_tokens": 2},
            },
        )

    config = LLMConfig(
        base_url="https://anthropic.test", api_key="k", model="m", protocol="anthropic"
    )
    client = LLMClient(config)
    client._client = httpx.Client(transport=httpx.MockTransport(handler))
    with client:
        reply = client.complete("prompt", system="sys", purpose="t")

    assert reply == "ok"
    assert seen["url"] == "https://anthropic.test/v1/messages"
    body = seen["body"]
    assert isinstance(body, dict)
    assert body["model"] == "m"
    assert body["system"] == "sys"


def test_usage_summary_aggregates_tokens() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "a"}}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1},
            },
        )

    with _client_with_handler(handler) as client:
        client.complete("one", purpose="t")
        client.complete("two", purpose="t")

    summary = client.usage_summary()
    assert summary["calls"] == 2
    assert summary["prompt_tokens"] == 4
    assert summary["completion_tokens"] == 2


# --------------------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------------------


def test_extract_prompt_contains_paragraph_text() -> None:
    prompt = build_extract_prompt("3 Method", [{"text": "We use batch size 32.", "page": 3}])
    assert "3 Method" in prompt
    assert "batch size 32" in prompt


def test_match_prompt_numbers_the_candidates() -> None:
    prompt = build_match_prompt(
        "batch size is 32",
        "batch size of 32",
        "parameter",
        [{"path": "train.py", "line": 3, "snippet": "batch_size = 32", "via": "symbol:batch_size"}],
    )
    assert "[0]" in prompt
    assert "train.py" in prompt
    assert "symbol:batch_size" in prompt


def test_match_prompt_handles_no_candidates() -> None:
    prompt = build_match_prompt("t", "q", "parameter", [])
    assert "no candidates retrieved" in prompt


def test_reverse_prompt_lists_claims() -> None:
    prompt = build_reverse_prompt(
        "file: a.py\nline: 1",
        [{"id": "C-001", "kind": "parameter", "text": "batch size 32"}],
    )
    assert "C-001" in prompt
    assert "batch size 32" in prompt


def test_prompt_versions_are_declared() -> None:
    assert EXTRACT_VERSION.startswith("extract")
    assert EXTRACT_SYSTEM
    assert MATCH_SYSTEM
