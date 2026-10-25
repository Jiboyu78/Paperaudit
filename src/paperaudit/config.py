"""Runtime configuration.

Everything is overridable by environment variable so the tool can run in CI
without a config file, and every value that influences a result is echoed into
``ReportMeta`` so a run can be reproduced.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_MODEL = "claude-sonnet-5-5"
DEFAULT_ENDPOINT = "https://api.teamorouter.cn"


def _env(*names: str, default: str | None = None) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return default


@dataclass(slots=True)
class LLMConfig:
    """Which LLM to use, and how.

    Two wire protocols are supported:

    ``anthropic``
        ``POST {base_url}/v1/messages`` with ``x-api-key``.
    ``openai``
        ``POST {base_url}/chat/completions`` with ``Authorization: Bearer``.

    The protocol is auto-detected from the base URL unless ``protocol`` is set
    explicitly. ``PAPERAUDIT_LLM_PROVIDER`` may be ``anthropic`` or ``openai``.
    """

    base_url: str = field(default_factory=lambda: _env("PAPERAUDIT_LLM_BASE_URL") or "")
    api_key: str = field(default_factory=lambda: _env("PAPERAUDIT_LLM_API_KEY") or "")
    model: str = field(
        default_factory=lambda: _env("PAPERAUDIT_LLM_MODEL", default=DEFAULT_MODEL) or DEFAULT_MODEL
    )
    protocol: str = field(default_factory=lambda: _env("PAPERAUDIT_LLM_PROVIDER", default="") or "")
    timeout: float = field(
        default_factory=lambda: float(_env("PAPERAUDIT_LLM_TIMEOUT", default="120") or 120)
    )
    max_retries: int = field(
        default_factory=lambda: int(_env("PAPERAUDIT_LLM_MAX_RETRIES", default="3") or 3)
    )
    temperature: float = 0.0
    """Default sampling temperature. 0.0 keeps extraction as deterministic as
    the provider allows; the exact value used is recorded per call."""

    def resolved_protocol(self) -> str:
        """Which wire protocol to use.

        ``openai`` (the ``/chat/completions`` shape) is the default because it
        is the de-facto standard for OpenAI-compatible gateways. Set
        ``PAPERAUDIT_LLM_PROVIDER=anthropic`` for the ``/messages`` shape.
        """
        if self.protocol:
            return self.protocol
        if "anthropic" in self.base_url.lower():
            return "anthropic"
        return "openai"

    def endpoint_url(self) -> str:
        """The fully-qualified URL of the chat endpoint.

        The ``/v1`` segment is added only when the configured base URL does
        not already carry it, so both ``https://host`` and ``https://host/v1``
        work.
        """
        base = self.base_url.rstrip("/")
        root = base if base.endswith("/v1") else base + "/v1"
        if self.resolved_protocol() == "anthropic":
            return root + "/messages"
        return root + "/chat/completions"

    def is_configured(self) -> bool:
        return bool(self.api_key and self.base_url)

    def describe(self) -> str:
        if not self.is_configured():
            return "not configured"
        return f"{self.resolved_protocol()}://{self.base_url} ({self.model})"


@dataclass(slots=True)
class AuditConfig:
    """Top-level audit configuration."""

    llm: LLMConfig = field(default_factory=LLMConfig)
    max_candidates_per_claim: int = 12
    """How many repository candidates are handed to the semantic matcher."""
    min_claim_count: int = 25
    max_claim_count: int = 60
    """Target band for the number of extracted claims (see plan §4.2)."""
    dedupe_threshold: float = 0.92
    """Similarity above which two claims of the same kind are considered duplicates."""
    numeric_recall_target: float = 0.70
    max_files_scanned: int = 20000
    max_file_bytes: int = 4_000_000
    """Files larger than this are skipped (protects against huge data blobs)."""
    offline: bool = False
    """When true, never touch the network — LLM stages degrade to ``unverifiable``."""
    cache_dir: Path | None = None

    @classmethod
    def from_env(cls) -> AuditConfig:
        cfg = cls()
        llm = cfg.llm
        # Fall back to the widely used ANTHROPIC_* variables so the tool works
        # out of the box in environments that already export a Claude endpoint.
        llm.base_url = llm.base_url or (_env("ANTHROPIC_BASE_URL") or "")
        llm.api_key = llm.api_key or (
            _env("ANTHROPIC_AUTH_TOKEN") or _env("ANTHROPIC_API_KEY") or ""
        )
        if not llm.model:
            llm.model = DEFAULT_MODEL
        return cfg


def load_config() -> AuditConfig:
    """Build the configuration from the environment."""
    return AuditConfig.from_env()
