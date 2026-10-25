# PaperAudit

**Audit the alignment between a paper's claims and the code that implements them.**

PaperAudit reads a paper (PDF), extracts a *frozen, signed* set of falsifiable claims, then checks
each claim against the official code repository — deterministically where possible, with an LLM
only where semantics are needed — and reports, with an evidence chain for every verdict, exactly
where the paper and the code disagree.

It never asserts misconduct. It reports **what is verifiable, what is missing, and what cannot be
decided from the public materials** — the judgement stays with the reader.

```bash
paperaudit audit --paper paper.pdf --repo ./official-code --out report/
```

> **Status:** v0.1.0 (alpha). Method: [docs/methodology.md](docs/methodology.md) ·
> Capability boundaries: [docs/limits.md](docs/limits.md)

---

## Why

Reproducibility studies report that most published ML results cannot be reproduced from the
paper alone, and that only a minority of papers ship runnable code. Between those two gaps sits
a third, quieter one: papers whose code *is* public but implements something subtly different
from what the paper describes — a different loss, an unmentioned preprocessing step, a config
value that drifted.

Reading the diff by hand is a slog: the reviewer has to hold the claims in mind while wading
the repo. PaperAudit automates the slog, not the judgement.

## What an audit looks like

Running the included synthetic case (`paperaudit audit --paper
bench/cases/synthetic-basic/paper.pdf --repo bench/cases/synthetic-basic/repo`) produces an
interactive HTML report plus JSON/Markdown. The paper says:

> *"The training objective combines a cross-entropy term with an L2 penalty weighted by 0.5.
> We train all models with a batch size of 32 and a learning rate of 3e-4. Images are resized
> to 224×224. The final model reaches 95.3% top-1 accuracy."*

The audit's verdicts (from a real run):

| Claim | Status | Evidence (excerpt) |
|---|---|---|
| batch size 32 | **verified** | `configs/train.yaml:1` → `batch_size: 32` |
| learning rate 3e-4 | **verified** | `configs/train.yaml:2` → `learning_rate: 0.0003` |
| resize 224×224 | **verified** | `src/data.py:15` → `transforms.Resize((224, 224))` |
| 95.3% top-1 | **verified** | `results/main.csv` → `ours, 95.318` (tolerance ±0.05) |
| cross-entropy + 0.5·L2 loss | **not_found** | absence recorded: no loss implementation in the repo |
| evaluated on validation split | **partial** | split located, aggregation method not found |

**Grade: `conditionally_reproducible`** — most claims verified; the loss function the paper
describes is absent from the code, and that absence is the report's headline finding, stated as
a fact with an evidence trail, not as an accusation.

Every claim in the HTML report expands into its full evidence chain — file, line, snippet, the
reasoning, the LLM call record (prompt hash, model, tokens), and the numeric tolerance rule
that was applied.

## The four-stage pipeline

```
┌─ Stage 1 (LLM) ─┐   ┌─ Stage 2 (deterministic) ─┐   ┌─ Stage 3 (hybrid) ─┐   ┌─ Stage 4 ─┐
│ paper → claims  │ → │ repo → map, symbols,      │ → │ claim ↔ code       │ → │ grade +   │
│ quote-verified, │   │ configs, results, aliases │   │ forward + reverse  │   │ report    │
│ frozen + signed │   │ (zero LLM, zero network)  │   │ + numeric tracing  │   │           │
└─────────────────┘   └───────────────────────────┘   └────────────────────┘   └───────────┘
```

The design rules that matter:

1. **Stage 1 never sees the repository.** The claim extractor reads the paper and nothing else,
   so it cannot shape a claim to fit code it has peeked at. The frozen, SHA-256-signed claim
   file (`claims.frozen.json`) is the *only* channel into the later stages; any tampering with
   it after signing is detected and rejected (`paperaudit verify-freeze --claims ...`).
2. **Every claim must quote the paper verbatim.** A claim whose quote cannot be located in the
   PDF text is discarded as a hallucination. This is the primary anti-hallucination gate, and
   the benchmark re-checks it independently (see "Benchmark" below).
3. **Deterministic stages make no network calls and use no LLM.** Repository mapping,
   symbol/call-graph indexing, alias resolution (`batch_size` → `batchSize` → `BATCH_SIZE`),
   numeric comparison and reachability analysis are all static.
4. **Numeric comparison uses the paper's own precision.** A claim of "95.3" is compared with
   tolerance ±0.05 (half a unit in the last digit, ×2 for "≈"); "0.953" vs a log value of
   "95.3" is recognised as a scale difference and flagged `scale_adjusted`, not silently
   matched.
5. **Reachability is part of the verdict.** A config key that exists but is never read does not
   implement a claim — `verified` downgrades to `partial` when the definition has no call path
   from an entrypoint, and becomes `unverifiable` when dispatch is dynamic.
6. **`not_found` and `unverifiable` never collapse.** "The code does not contain it" and "the
   code is there but I cannot statically follow it" are different facts, and the report keeps
   them different.
7. **The reverse direction is audited too.** Semantically important code that *no* claim covers
   (an undocumented regulariser, a silently different preprocessing step) is reported as an
   undocumented implementation — the most reproducibility-relevant class of paper/code drift.
8. **Evidence-chain invariant, enforced in tests.** A claim with a status carries at least one
   evidence item; a `not_found` claim carries an explicit `absence`-kind evidence item.
9. **Banned vocabulary, enforced in code.** The report renderers lint their own output for
   accusation-loaded terms (in EN and ZH) and raise rather than emit them. Untrusted quoted
   material that contains such terms is masked to `[removed]`.

Verdict vocabulary: `verified` · `partial` · `contradicted` · `not_found` · `unverifiable`.
Grades: `reproducible` · `conditionally_reproducible` · `not_reproducible` · `undetermined`.

## Installation

Requires Python 3.11+.

```bash
pip install -e ".[dev]"        # development
pip install .                  # as a tool
```

The wheel ships the report templates; nothing is downloaded at install time.

### LLM configuration

Stage 1 (extraction) and the semantic parts of Stage 3 need an LLM. Both the OpenAI and the
Anthropic wire protocols are supported:

```bash
export PAPERAUDIT_LLM_BASE_URL="https://api.openai.com"   # or any compatible endpoint
export PAPERAUDIT_LLM_API_KEY="sk-..."
export PAPERAUDIT_LLM_MODEL="gpt-5"
# optional: PAPERAUDIT_LLM_PROVIDER=openai|anthropic (auto-detected from the URL otherwise)
```

`ANTHROPIC_BASE_URL` / `ANTHROPIC_AUTH_TOKEN` / `ANTHROPIC_API_KEY` are honoured as fallbacks,
so an existing Claude CLI/SDK setup works with no extra configuration.

**Without an LLM the tool still runs** (`--offline` or simply unconfigured): extraction reports
`degraded`, comparison marks claims `unverifiable` instead of guessing, and the deterministic
stages (repo map, numeric tracing, reachability, health checks, report) work exactly the same.

### Tree-sitter grammars (optional)

Multi-language symbol extraction prefers tree-sitter. Grammar bundles are downloaded on first
use by the `tree-sitter-language-pack` dependency; **PaperAudit itself never triggers that
download** — it uses a grammar only if it is already in the local cache and otherwise falls
back to the Python `ast` (for Python files) or a conservative regex scan, recording a note in
the repo map. To pre-fetch the grammars for full multi-language accuracy, run once in a shell:

```bash
python -c "from tree_sitter_language_pack import get_parser; get_parser('python')"
```

Set `PAPERAUDIT_ALLOW_GRAMMAR_DOWNLOAD=1` to let PaperAudit fetch a missing grammar itself.

## Usage

```bash
# full audit (paper + local repo or git URL)
paperaudit audit --paper paper.pdf --repo ./code --out report/

# Stage 1 alone: extract and freeze claims (never touches the repo)
paperaudit extract --paper paper.pdf --out claims.frozen.json

# re-run comparison against an existing frozen claim set (deterministic re-check)
paperaudit compare --claims claims.frozen.json --repo ./code --out report/

# numeric tracing only: paper numbers -> result artefacts
paperaudit numeric --claims claims.frozen.json --repo ./code

# reverse scan only: important code no claim covers
paperaudit reverse --claims claims.frozen.json --repo ./code

# signature check on a frozen claim set
paperaudit verify-freeze --claims claims.frozen.json

# self-evaluation on the bundled benchmark
paperaudit bench --subset all --report bench-report.html

# human-readable summary draft for a reviewer
paperaudit review --paper paper.pdf --repo ./code
```

`audit` exits `0` normally and `2` when the grade is `not_reproducible`, so it can gate CI.

### Environment variables

| Variable | Meaning | Default |
|---|---|---|
| `PAPERAUDIT_LLM_BASE_URL` | LLM endpoint root (`/v1` appended if absent) | — |
| `PAPERAUDIT_LLM_API_KEY` | bearer token | — |
| `PAPERAUDIT_LLM_MODEL` | model name | — |
| `PAPERAUDIT_LLM_PROVIDER` | `openai` or `anthropic` wire protocol | auto |
| `PAPERAUDIT_LLM_TIMEOUT` | per-request timeout (seconds) | `120` |
| `PAPERAUDIT_LLM_MAX_RETRIES` | retries with backoff | `3` |
| `PAPERAUDIT_ALLOW_GRAMMAR_DOWNLOAD` | allow grammar fetch at runtime | off |

### As a GitHub Action

```yaml
- uses: paperaudit/action@v0.1
  with:
    paper: paper/main.pdf
    repo: .
    output: audit-report/
```

See [action.yml](action.yml). The composite action runs the audit and publishes the HTML
report as an artifact — useful as a paper/code drift check in the repository's own CI.

## Health checks (Stage 4, all deterministic)

Four canonical checks run against the repo map, each returning `pass` / `warn` / `fail` /
`unknown` with severity:

| Check | Question |
|---|---|
| `data_availability` | Is the dataset referenced, versioned/checksummed, split, and obtainable? |
| `seed_control` | Is a seed set, and does it reach the random stages? |
| `evaluation_script` | Is there an evaluation entrypoint, metric computation, aggregation? |
| `data_leakage` | Any scaler-before-split, test-set selection, full-dataset statistics? |

The grade combines claim outcomes and health-check failures by fixed, published rules
([docs/methodology.md](docs/methodology.md)); a `severity=high` failure forces
`not_reproducible`, and >20% `not_found` claims do too.

## Benchmark

The project ships its own evaluation set and grades itself against it
(`bench/cases/synthetic-basic`, generated deterministically by
`paperaudit.bench.generate`, so anyone can reproduce the fixture exactly):

```bash
paperaudit bench --subset all --report bench-report.html
```

Latest run (single synthetic case, live LLM):

| Metric | Result | Target |
|---|---|---|
| claim extraction F1 | 1.0 | ≥ 0.85 |
| claim extraction precision | 1.0 | — |
| claim extraction recall | 1.0 | — |
| status accuracy | 1.0 | ≥ 0.85 |
| numeric recall | 1.0 | ≥ 0.70 |
| false-positive rate | 0.0 | ≤ 0.15 |
| evidence chain complete | yes | required |

Two evaluation-design notes worth stating openly:

- **Matching uses quotes, not paraphrases.** The annotated claim text and the model's extracted
  text can describe the same paper sentence in different words; the verbatim quote is what both
  share, so quote-vs-quote similarity is the primary matching signal.
- **Precision punishes hallucination, not thoroughness.** Annotations are a sample, not a
  census: extracting additional *real* claims is a success. What precision counts as errors are
  extractions whose quote cannot be located in the paper — re-checked by an independent
  re-parse of the PDF inside the evaluator, so a bug in the pipeline's own quote gate cannot
  hide itself.

A single synthetic case is a smoke benchmark, not a scientific result; the format
(`case.json` + `paper.pdf` + `repo/`) is the point — more cases can be added by dropping
directories into `bench/cases/`.

## Costs

A full audit of a small paper/repo pair makes ~10–20 LLM calls (extraction batches + one
matching call per claim + reverse-scan calls for uncovered units), typically tens of thousands
of tokens. The deterministic stages are milliseconds-to-seconds. Everything else (PDF parsing,
symbol indexing, numeric tracing, checks, rendering) is free and offline.

## Project layout

```
src/paperaudit/
  pdf/       PDF → blocks/sections/tables/formulas (pymupdf; columns, reading order)
  claims/    extraction, quote-verified filtering, freeze + signature
  repo/      clone/map, tree-sitter or ast symbols, alias + call index, result numbers
  llm/       provider-agnostic client (openai/anthropic wire), provenance records
  compare/   forward matching, reverse scan, numeric tracing, reachability, coverage
  checks/    data / seeds / evaluation / leakage health checks
  report/    grade rules, HTML/JSON/Markdown renderers, banned-word lint
  bench/     dataset, generator, evaluator
  pipeline.py  stage orchestration
```

## Development

```bash
uv pip install -e ".[dev]"
pytest                    # 314 tests, no network
ruff check src tests && ruff format --check src tests
mypy                      # strict, 50 files
```

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs the same gates plus a
deterministic-stages job (proving those tests need no network) and the benchmark job.

- [CHANGELOG.md](CHANGELOG.md)
- [CONTRIBUTING.md](CONTRIBUTING.md)
- [docs/methodology.md](docs/methodology.md) — the full method, grade rules, tolerances
- [docs/limits.md](docs/limits.md) — what this tool explicitly does *not* claim

## License

MIT — see [LICENSE](LICENSE).
