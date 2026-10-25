# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] — 2026-10-25

The first alpha. It implements the complete four-stage pipeline described in
[docs/methodology.md](docs/methodology.md), from PDF parsing to the interactive
report.

### Added

**Stage 1 — the paper side (isolated from the code)**

- Deterministic PDF parsing: block extraction, dual-column detection, reading-order
  reconstruction, section detection, paragraph splitting, table reconstruction
  (with a heuristic fallback when `find_tables()` fails), and formula-block
  detection with symbol extraction.
- LLM-based claim extraction over four kinds — `equation`, `parameter`,
  `dataflow`, `experiment` — with a prompt version recorded per call.
- Rule-based filtering: verbatim-quote verification against the PDF text,
  motivational-language filtering (English and Chinese), de-duplication by
  token-level Jaccard similarity, and rule-based re-classification of the
  claim kind that overrides the model's own guess.
- Claim freezing with a SHA-256 signature over the canonical JSON, plus
  `paperaudit verify-freeze` for third-party verification.

**Stage 2 — the code side (no LLM)**

- Repository cloning with commit pinning, plus a local-path mode.
- Deterministic repo-map: every file classified as entrypoint, config, result,
  dataset, notebook, test, doc, or source.
- Symbol extraction via tree-sitter for Python, JavaScript/TypeScript, Java, Go
  and C/C++, with an alias index so `batch_size` resolves `batchSize` and
  `BATCH_SIZE`.
- Inverted text index for recall-oriented retrieval.
- Result-file scanning that extracts numeric values from logs, CSVs, JSON and
  JSONL, recording the provenance of each value.
- Notebook navigation indexing that never reads embedded images or cell outputs.

**Stage 3 — the comparison**

- Forward comparison: deterministic retrieval → candidate trimming → semantic
  adjudication → reachability verification.
- Reachability verification distinguishing `reachable`, `defined_only`, and
  `unverifiable`; a definition that is never called downgrades `verified` to
  `partial`.
- Reverse comparison (code → claims) with deterministic importance scoring.
- Numeric tracing with tolerances derived from the paper's own stated
  precision, percentage/fraction scale detection, and relational constraints
  excluded from equality checks.

**Stage 4 — health checks and report**

- Four health checks: data availability, random seeds, evaluation procedure,
  and data leakage. Each reports `pass`, `warn`, `fail`, or `unknown`, and a
  failing check always cites the line that triggered it.
- Reproducibility grading over four levels, describing only the state of the
  public materials.
- Single-file, offline, interactive HTML report with a linked claim ↔ evidence
  view; JSON and Markdown outputs.
- A report linter that refuses to emit output containing value-judgement terms
  (造假/欺骗/虚假/伪造/作弊, fraud/fake/falsification/misconduct/cheating).

**Interface**

- `paperaudit audit|extract|compare|numeric|reverse|verify-freeze|bench|review`.
- A composite GitHub Action for auditing a repository against its own paper.
- A benchmark harness with claim-extraction F1, status accuracy, numeric
  recall, false-positive rate, and evidence-chain completeness.

[Unreleased]: https://github.com/paperaudit/paperaudit/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/paperaudit/paperaudit/releases/tag/v0.1.0
