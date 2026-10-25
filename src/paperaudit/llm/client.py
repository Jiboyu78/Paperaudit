"""LLM access layer.

Only one narrow job is delegated to a language model in PaperAudit: *semantic
matching* — deciding whether a snippet of code means the same thing as a
sentence in a paper. Every existence question ("does this symbol exist?",
"is this number in the results file?") is answered by deterministic code.

Every call is recorded (:class:`~paperaudit.models.LLMCallRecord`) with the
model, parameters, prompt version and input hash so a run can be reproduced.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Iterator
from typing import Any

import httpx

from paperaudit.config import LLMConfig
from paperaudit.models import LLMCallRecord

_JSON_BLOCK = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


class LLMError(RuntimeError):
    """Raised when the LLM endpoint cannot be used."""


class LLMUnavailable(LLMError):
    """Raised when no LLM endpoint is configured at all."""


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract_json(text: str) -> Any:
    """Parse JSON out of an LLM reply.

    Models routinely wrap JSON in prose or fences despite instructions. This
    helper is deliberately forgiving about the *envelope* and strict about the
    *payload*: if no valid JSON object can be recovered, an error is raised
    rather than a silently wrong value.
    """
    text = text.strip()
    if not text:
        raise LLMError("empty LLM response")

    fenced = _JSON_BLOCK.search(text)
    if fenced:
        text = fenced.group(1).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Fall back to the outermost balanced { } or [ ] span.
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end > start:
            candidate = text[start : end + 1]
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                continue

    raise LLMError(f"could not parse JSON from LLM response: {text[:200]!r}")


class LLMClient:
    """A thin client over the Anthropic Messages and OpenAI Chat APIs."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.calls: list[LLMCallRecord] = []
        self._client: httpx.Client | None = None

    # -- lifecycle ------------------------------------------------------------------

    def __enter__(self) -> LLMClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=self.config.timeout)
        return self._client

    def available(self) -> bool:
        return self.config.is_configured()

    # -- request --------------------------------------------------------------------

    def complete(
        self,
        prompt: str,
        *,
        system: str = "",
        purpose: str = "",
        prompt_version: str = "",
        temperature: float | None = None,
        max_tokens: int = 4096,
        seed: int | None = None,
    ) -> str:
        """Send a single prompt and return the raw text reply.

        Raises :class:`LLMUnavailable` when no endpoint is configured and
        :class:`LLMError` when the endpoint fails after all retries.
        """
        if not self.available():
            raise LLMUnavailable(
                "No LLM endpoint configured. Set PAPERAUDIT_LLM_BASE_URL and "
                "PAPERAUDIT_LLM_API_KEY (or ANTHROPIC_BASE_URL / ANTHROPIC_AUTH_TOKEN)."
            )

        temp = self.config.temperature if temperature is None else temperature
        protocol = self.config.resolved_protocol()
        last_error: Exception | None = None

        for attempt in range(self.config.max_retries):
            try:
                raw, usage = self._dispatch(protocol, prompt, system, temp, max_tokens, seed)
                self._record(
                    purpose=purpose,
                    prompt_version=prompt_version,
                    prompt=prompt,
                    output=raw,
                    temperature=temp,
                    seed=seed,
                    usage=usage,
                )
                return raw
            except (httpx.HTTPError, LLMError) as exc:
                last_error = exc
                if attempt + 1 < self.config.max_retries:
                    time.sleep(min(2**attempt, 8))

        raise LLMError(f"LLM request failed after {self.config.max_retries} attempts: {last_error}")

    def complete_json(
        self,
        prompt: str,
        *,
        system: str = "",
        purpose: str = "",
        prompt_version: str = "",
        temperature: float | None = None,
        max_tokens: int = 4096,
        seed: int | None = None,
    ) -> Any:
        """Send a prompt and parse the reply as JSON."""
        raw = self.complete(
            prompt,
            system=system,
            purpose=purpose,
            prompt_version=prompt_version,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
        )
        return extract_json(raw)

    # -- transports -----------------------------------------------------------------

    def _dispatch(
        self,
        protocol: str,
        prompt: str,
        system: str,
        temperature: float,
        max_tokens: int,
        seed: int | None,
    ) -> tuple[str, dict[str, int]]:
        if protocol == "anthropic":
            return self._dispatch_anthropic(prompt, system, temperature, max_tokens)
        if protocol == "openai":
            return self._dispatch_openai(prompt, system, temperature, max_tokens, seed)
        raise LLMError(f"unsupported LLM protocol: {protocol!r}")

    def _dispatch_anthropic(
        self, prompt: str, system: str, temperature: float, max_tokens: int
    ) -> tuple[str, dict[str, int]]:
        url = self.config.endpoint_url()
        payload: dict[str, Any] = {
            "model": self.config.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            payload["system"] = system
        headers = {
            "content-type": "application/json",
            "x-api-key": self.config.api_key,
            "anthropic-version": "2023-06-01",
            "authorization": f"Bearer {self.config.api_key}",
        }
        response = self.client.post(url, json=payload, headers=headers)
        if response.status_code >= 400:
            raise LLMError(
                f"Anthropic endpoint returned {response.status_code}: {response.text[:400]}"
            )
        data = response.json()
        text = "".join(
            block.get("text", "")
            for block in data.get("content", [])
            if block.get("type") == "text"
        )
        usage = data.get("usage", {}) or {}
        return text, {
            "prompt_tokens": int(usage.get("input_tokens", 0)),
            "completion_tokens": int(usage.get("output_tokens", 0)),
        }

    def _dispatch_openai(
        self,
        prompt: str,
        system: str,
        temperature: float,
        max_tokens: int,
        seed: int | None,
    ) -> tuple[str, dict[str, int]]:
        url = self.config.endpoint_url()
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if seed is not None:
            payload["seed"] = seed
        headers = {
            "content-type": "application/json",
            "authorization": f"Bearer {self.config.api_key}",
        }
        response = self.client.post(url, json=payload, headers=headers)
        if response.status_code >= 400:
            raise LLMError(
                f"OpenAI-compatible endpoint returned {response.status_code}: {response.text[:400]}"
            )
        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            raise LLMError(f"no choices in LLM response: {json.dumps(data)[:300]}")
        text = (choices[0].get("message") or {}).get("content") or ""
        usage = data.get("usage", {}) or {}
        return text, {
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
        }

    # -- provenance -----------------------------------------------------------------

    def _record(
        self,
        *,
        purpose: str,
        prompt_version: str,
        prompt: str,
        output: str,
        temperature: float,
        seed: int | None,
        usage: dict[str, int],
    ) -> None:
        self.calls.append(
            LLMCallRecord(
                purpose=purpose,
                model=self.config.model,
                temperature=temperature,
                seed=seed,
                top_p=None,
                prompt_version=prompt_version,
                input_sha256=_sha256(prompt),
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                output_sha256=_sha256(output),
                endpoint=f"{self.config.resolved_protocol()}://{self.config.base_url}",
            )
        )

    def iter_calls(self) -> Iterator[LLMCallRecord]:
        yield from self.calls

    def usage_summary(self) -> dict[str, int]:
        return {
            "calls": len(self.calls),
            "prompt_tokens": sum(c.prompt_tokens or 0 for c in self.calls),
            "completion_tokens": sum(c.completion_tokens or 0 for c in self.calls),
        }
