# Contributing to PaperAudit

Thanks for helping. This document covers the ground rules that keep the
project's output trustworthy.

---

## The one rule that is not negotiable

**A conclusion without a citation is a bug.**

Every claim in a report must hang off at least one `Evidence` record with a
`path` and, where applicable, a `line`. A claim that was searched for and not
found must carry an explicit `absence` record saying what was searched and
with which keys. The report builder enforces this
(`report/builder.py::evidence_chain_complete`), and the invariant is covered
by tests.

If you find a code path that can produce an uncited conclusion, that is a
higher-priority bug than almost anything else.

---

## The second rule: no value judgements in output

The report describes the *state of the public materials*. It never characterises
the authors' intent, and it never asserts misconduct.

The forbidden terms are enforced in code by `report/language.py`, and the
renderers call the linter on their own output. If you add a user-facing string,
it will be linted. Do not add an exception to the linter.

The right phrasing for a discrepancy is *"the published code sets the batch
size to 64, while the paper states 32"*, not *"the paper misreports the batch
size"*.

---

## The third rule: the deterministic stages stay deterministic

`repo/`, `compare/numeric.py`, and `checks/` must make **no network calls** and
must not depend on a language model. This is what makes the evidence chain
auditable and the CI offline job possible.

If you need language understanding in one of these modules, it belongs in
`claims/` or `compare/forward.py` instead — and even there, existence
questions must be answered by code, not by a model.

---

## Development setup

```bash
git clone https://github.com/paperaudit/paperaudit
cd paperaudit

python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Or with [uv](https://github.com/astral-sh/uv):

```bash
uv venv && uv pip install -e ".[dev]"
```

### The quality gate

Every pull request must pass:

```bash
mypy                          # strict mode
ruff check src tests
ruff format --check src tests
pytest --cov=paperaudit
```

Coverage targets: **≥ 70%** overall, **≥ 85%** for `claims/` and `compare/`.

### Running the tests offline

The whole suite except the live-LLM tests runs without network access. The
LLM client is exercised through a stubbed HTTP transport
(`tests/test_llm.py`), so no test needs an API key.

```bash
pytest -m "not llm"
```

---

## Adding a new language to the symbol extractor

1. Add the extension → tree-sitter language mapping in `repo/symbols.py`.
2. Add the grammar to the project's dependencies if it is not already pulled in
   by `tree-sitter-language-pack`.
3. Add a fixture file under `tests/fixtures/repos/<language>/`.
4. Add a test asserting that a function and a class are extracted with the
   right `kind`, `line`, and `parent`.

If the grammar is unavailable at runtime, the extractor must **skip the file
and record a note** — it must never raise.

---

## Adding a new health check

1. Create `checks/<name>.py` with a `check_<name>(repo, repo_root) -> list[CheckFinding]`
   function.
2. Register it in `pipeline.py::run_stage4`.
3. Every check must:
   - report `unknown` when the material does not settle the question,
   - attach the evidence that triggered a `fail`,
   - avoid value-judgement wording.
4. Add tests for the `pass`, `fail`, and `unknown` paths.

---

## Adding a prompt

Prompts live in `llm/prompts.py` and carry a **version**. When you change a
prompt's wording in a way that could alter the output, bump the version — the
version is recorded in `LLMCallRecord` and appears in the report's appendix, so
it is how a result is traced back to the prompt that produced it.

Never weaken the quote-verification rule in `claims/filter.py`. It is the
primary defence against hallucinated claims.

---

## Benchmark cases

Benchmark cases live under `bench/cases/<case-id>/`:

```
bench/cases/<case-id>/
    case.json      # metadata + human annotations
    paper.pdf      # the paper
    repo/          # a checkout of the repository
```

`case.json` carries the annotations, including the `expected_status` a correct
audit should reach for each claim. A case that lacks a `paper.pdf` or a `repo/`
is skipped rather than failing the run, so a partially-populated directory
stays usable.

See `docs/methodology.md` for the metric definitions.

---

## Reporting a bug

Please include:

- the paper (or a synthetic reproduction of it) and the repository,
- the exact command you ran,
- the output you got and the output you expected.

If the discrepancy involves a claim whose `quote` is not locatable in the
PDF, that is especially useful — quote-verification failures point directly at
the extraction stage.

---

## Code of conduct

Be precise, be fair, and assume the authors of the paper you are auditing had
reasons you do not know. This project exists to help people reproduce each
other's work, not to grade it.
