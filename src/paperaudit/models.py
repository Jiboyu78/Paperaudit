"""Core data structures shared across every PaperAudit stage.

Design rules enforced here (see docs/methodology.md):

* Every conclusion must be attachable to at least one piece of evidence.
* Degraded paths are *explicitly* modelled (``unverifiable`` / ``not_found``),
  never silently collapsed into a negative result.
* The claim set is immutable after :func:`paperaudit.claims.freeze.freeze_claims`
  runs; ``Stage 2+`` only ever reads the frozen artefact.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

# --------------------------------------------------------------------------------------
# Enumerations
# --------------------------------------------------------------------------------------


class ClaimKind(StrEnum):
    """The four categories of falsifiable claim PaperAudit extracts."""

    EQUATION = "equation"
    """A formula or algorithmic step."""

    PARAMETER = "parameter"
    """A hyperparameter, setting, or threshold value."""

    DATAFLOW = "dataflow"
    """A data-processing or preprocessing step."""

    EXPERIMENT = "experiment"
    """An experimental setup, protocol, or reported result."""


class MatchStatus(StrEnum):
    """Outcome of comparing one claim against the repository."""

    VERIFIED = "verified"
    """Found an implementation consistent with the claim."""

    PARTIAL = "partial"
    """Found a related implementation, but not fully consistent."""

    CONTRADICTED = "contradicted"
    """Found an implementation that conflicts with the claim."""

    NOT_FOUND = "not_found"
    """No corresponding implementation was located."""

    UNVERIFIABLE = "unverifiable"
    """Cannot be decided statically (dynamic dispatch, external service, ...)."""


class Reachability(StrEnum):
    """Whether an implementation is actually *used*, not merely defined."""

    REACHABLE = "reachable"
    DEFINED_ONLY = "defined_only"
    UNVERIFIABLE = "unverifiable"


class FileCategory(StrEnum):
    """Deterministic classification of a repository file."""

    ENTRYPOINT = "entrypoint"
    CONFIG = "config"
    RESULT = "result"
    DATASET = "dataset"
    NOTEBOOK = "notebook"
    TEST = "test"
    DOC = "doc"
    SOURCE = "source"
    OTHER = "other"


class Severity(StrEnum):
    """Severity for a reproducibility health-check finding."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


class ReproGrade(StrEnum):
    """Grade describing the state of the *public materials* only.

    This is deliberately not a verdict about the paper's quality. See
    ``docs/limits.md`` — the tool never asserts misconduct.
    """

    REPRODUCIBLE = "reproducible"
    CONDITIONALLY_REPRO = "conditionally_reproducible"
    NOT_REPRODUCIBLE = "not_reproducible"
    UNDETERMINED = "undetermined"


# --------------------------------------------------------------------------------------
# Evidence
# --------------------------------------------------------------------------------------


class Evidence(BaseModel):
    """Atomic unit of an evidence chain.

    Every conclusion PaperAudit draws must hang off at least one ``Evidence``.
    When nothing was found, an ``Evidence`` of kind ``"absence"`` is recorded so
    that "we looked and did not find it" is distinguishable from "we did not look".
    """

    kind: Literal["code", "config", "result_file", "log", "notebook", "absence", "paper"]
    path: str
    line_start: int | None = None
    line_end: int | None = None
    snippet: str = ""
    via: str = ""
    """How this evidence was located, e.g. ``"symbol:batch_size"``."""
    note: str = ""

    @property
    def location(self) -> str:
        """Human-readable ``path:line`` locator."""
        if self.line_start is None:
            return self.path
        if self.line_end is not None and self.line_end != self.line_start:
            return f"{self.path}:{self.line_start}-{self.line_end}"
        return f"{self.path}:{self.line_start}"


# --------------------------------------------------------------------------------------
# Claims
# --------------------------------------------------------------------------------------


class Claim(BaseModel):
    """A single falsifiable claim extracted from the paper."""

    id: str
    kind: ClaimKind
    text: str
    """Normalised statement of the claim."""

    quote: str
    """Verbatim quotation from the PDF. Must appear in the source paragraph."""

    page: int
    locator: dict[str, Any] = Field(default_factory=dict)
    """e.g. ``{"section": "3.2", "paragraph": 4}``."""

    search_keys: list[str] = Field(default_factory=list)
    """Retrieval keys used to locate the implementation in the repository."""

    falsifiable: bool = True

    # -- populated by later stages -------------------------------------------------
    status: MatchStatus | None = None
    confidence: float | None = None
    reachability: Reachability | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    reasoning: str = ""
    """Short, factual explanation of the status. No value judgements."""

    @field_validator("id")
    @classmethod
    def _validate_id(cls, v: str) -> str:
        if not v:
            raise ValueError("claim id must be non-empty")
        return v


class FrozenClaims(BaseModel):
    """The signed, immutable claim set produced by Stage 1.

    This is the boundary between "looking at the paper" and "looking at the
    code". Once written, the file is the single source of truth for Stages 2-4.
    """

    schema_version: str = "1.0"
    paper_sha256: str
    frozen_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    extractor_version: str = "0.1.0"
    paper_title: str = ""
    claims: list[Claim] = Field(default_factory=list)
    signature: str = ""
    """``sha256`` over the canonical JSON of :attr:`claims`."""

    def canonical_payload(self) -> str:
        """Canonical JSON of the claim list — the thing that gets signed."""
        claims = [c.model_dump(mode="json") for c in self.claims]
        if self.schema_version == "1.0":
            return canonical_json(claims)
        return canonical_json(
            {
                "schema": self.schema_version,
                "paper_sha256": self.paper_sha256,
                "paper_title": self.paper_title,
                "extractor": self.extractor_version,
                "claims": claims,
            }
        )

    def compute_signature(self) -> str:
        return hashlib.sha256(self.canonical_payload().encode("utf-8")).hexdigest()

    def verify(self) -> bool:
        """Recompute the signature and compare it with the stored one."""
        return bool(self.signature) and self.compute_signature() == self.signature

    def sign(self) -> str:
        self.signature = self.compute_signature()
        return self.signature


def canonical_json(obj: Any) -> str:
    """Deterministic JSON encoding used for every signature in PaperAudit."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


# --------------------------------------------------------------------------------------
# Repository side
# --------------------------------------------------------------------------------------


class CodeSymbol(BaseModel):
    """A definition located in the repository."""

    name: str
    kind: Literal["function", "class", "variable", "config_key", "method", "import"]
    path: str
    line: int
    end_line: int | None = None
    parent: str | None = None
    docstring: str = ""
    signature: str = ""


class RepoMap(BaseModel):
    """Deterministic repository inventory.

    Contains **no** LLM output whatsoever — this is what makes the code side
    reproducible and auditable.
    """

    repo_url: str = ""
    commit: str = ""
    files: dict[str, FileCategory] = Field(default_factory=dict)
    symbols: list[CodeSymbol] = Field(default_factory=list)
    configs: list[str] = Field(default_factory=list)
    result_files: list[str] = Field(default_factory=list)
    notebooks: list[str] = Field(default_factory=list)
    datasets: list[str] = Field(default_factory=list)
    entrypoints: list[str] = Field(default_factory=list)
    languages: dict[str, int] = Field(default_factory=dict)
    stats: dict[str, int] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
    """Non-fatal problems encountered while mapping (e.g. unreadable files)."""

    def symbols_in(self, path: str) -> list[CodeSymbol]:
        return [s for s in self.symbols if s.path == path]

    def category_of(self, path: str) -> FileCategory:
        return self.files.get(path, FileCategory.OTHER)


# --------------------------------------------------------------------------------------
# Comparison results
# --------------------------------------------------------------------------------------


class Undocumented(BaseModel):
    """A semantically important code unit that no paper claim covers."""

    symbol: CodeSymbol | None = None
    path: str = ""
    line: int = 0
    description: str = ""
    importance: int = 0
    """Deterministic importance score (see ``compare/reverse.py``)."""

    evidence: list[Evidence] = Field(default_factory=list)
    reason: str = "No matching claim found in the paper."


NumericCandidateOrigin = Literal["result_file", "log", "code_default", "config", "paper_table"]
"""Where a numeric value was found."""


class NumericCandidate(BaseModel):
    """A numeric value found somewhere in the repository."""

    value: float
    path: str
    line: int | None = None
    context: str = ""
    origin: NumericCandidateOrigin = "result_file"


class NumericMatch(BaseModel):
    """Outcome of tracing one paper number back to a repository artefact."""

    paper_value: str
    value: float | None = None
    tolerance: float | None = None
    found: bool = False
    scale_adjusted: bool = False
    candidate: NumericCandidate | None = None
    delta: float | None = None
    candidates_considered: int = 0
    note: str = ""


class CheckFinding(BaseModel):
    """One finding from the reproducibility health check."""

    check: str
    severity: Severity
    status: Literal["pass", "warn", "fail", "unknown"]
    title: str
    detail: str = ""
    evidence: list[Evidence] = Field(default_factory=list)
    """When a check *fails*, the evidence that proves it.

    ``status == "unknown"`` means the check could not be decided from the
    available material; this is deliberately distinct from ``pass``.
    """


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------


class LLMCallRecord(BaseModel):
    """Provenance for one LLM invocation.

    Required by the reproducibility policy: any LLM-influenced result must
    record the model, the parameters, the prompt template version and the hash
    of the input.
    """

    purpose: str
    model: str
    temperature: float | None = None
    seed: int | None = None
    top_p: float | None = None
    prompt_version: str = ""
    input_sha256: str = ""
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    output_sha256: str = ""
    endpoint: str = ""


class ReportMeta(BaseModel):
    """Provenance header of an audit run."""

    tool_version: str = "0.1.0"
    started_at: str = ""
    finished_at: str = ""
    duration_seconds: float = 0.0
    paper_path: str = ""
    paper_sha256: str = ""
    paper_title: str = ""
    repo_url: str = ""
    repo_commit: str = ""
    claims_signature: str = ""
    extractor_version: str = ""
    llm_calls: list[LLMCallRecord] = Field(default_factory=list)
    llm_available: bool = False
    notes: list[str] = Field(default_factory=list)


class AuditReport(BaseModel):
    """The complete result of an audit."""

    meta: ReportMeta = Field(default_factory=ReportMeta)
    claims: list[Claim] = Field(default_factory=list)
    undocumented: list[Undocumented] = Field(default_factory=list)
    numeric: list[NumericMatch] = Field(default_factory=list)
    checks: list[CheckFinding] = Field(default_factory=list)
    grade: ReproGrade = ReproGrade.UNDETERMINED
    grade_reason: str = ""
    coverage: dict[str, Any] = Field(default_factory=dict)

    def status_counts(self) -> dict[str, int]:
        counts = {s.value: 0 for s in MatchStatus}
        for claim in self.claims:
            if claim.status is not None:
                counts[claim.status.value] += 1
        return counts


# --------------------------------------------------------------------------------------
# PDF side
# --------------------------------------------------------------------------------------


class TextBlock(BaseModel):
    """A positioned block of text extracted from the PDF."""

    text: str
    bbox: tuple[float, float, float, float]
    page: int
    block_no: int
    font_sizes: list[float] = Field(default_factory=list)
    is_bold: bool = False
    column: int = 0


class Paragraph(BaseModel):
    """A paragraph, reconstructed in reading order."""

    text: str
    page: int
    index: int
    section: str = ""
    block_indices: list[int] = Field(default_factory=list)


class Section(BaseModel):
    """A detected paper section."""

    title: str
    number: str = ""
    level: int = 1
    page: int = 0
    block_index: int = 0


class PaperTable(BaseModel):
    """A reconstructed table."""

    page: int
    rows: list[list[str]] = Field(default_factory=list)
    bbox: tuple[float, float, float, float] | None = None
    parsed: bool = True
    caption: str = ""


class FormulaBlock(BaseModel):
    """A detected formula block and the symbols it introduces."""

    text: str
    page: int
    bbox: tuple[float, float, float, float] | None = None
    symbols: list[str] = Field(default_factory=list)


class ParsedPaper(BaseModel):
    """Full deterministic parse of a PDF."""

    path: str = ""
    sha256: str = ""
    title: str = ""
    n_pages: int = 0
    layout: Literal["single", "two_column"] = "single"
    blocks: list[TextBlock] = Field(default_factory=list)
    paragraphs: list[Paragraph] = Field(default_factory=list)
    sections: list[Section] = Field(default_factory=list)
    tables: list[PaperTable] = Field(default_factory=list)
    formulas: list[FormulaBlock] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    def section_of(self, paragraph: Paragraph) -> str:
        """The section title a paragraph belongs to ("" when unknown)."""
        return paragraph.section

    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.paragraphs)


# --------------------------------------------------------------------------------------
# Numeric tolerance derivation (shared by compare/numeric.py and its tests)
# --------------------------------------------------------------------------------------


class ToleranceSpec(BaseModel):
    """A paper-reported number together with the tolerance it can support."""

    raw: str
    value: float | None = None
    tolerance: float | None = None
    significant_decimals: int = 0
    is_percentage: bool = False
    approximate: bool = False
    relational: bool = False
    """True for ``>95`` / ``<=0.5`` style constraints, which are not equalities."""

    @property
    def usable(self) -> bool:
        return self.value is not None and self.tolerance is not None and not self.relational
