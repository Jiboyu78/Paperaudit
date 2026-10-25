# Methodology

This document describes how PaperAudit reaches its conclusions, and — just as
importantly — how it avoids reaching conclusions it cannot support.

The short version: **PaperAudit separates what the paper *says* from what the
code *does*, and never lets the second influence the first.**

---

## 1. The problem

A reader who wants to reproduce a paper has to reconcile three artefacts:

1. the **paper** — what the authors claim they did,
2. the **code** — what the implementation actually does,
3. the **results** — the numbers the code produced.

Most existing tools take a shortcut: they put the paper and the code into one
context window and ask a language model to "find the discrepancies". That
produces fluent, plausible, and frequently wrong output, for three reasons:

- **Confirmation bias is symmetric.** Once the model has seen both sides, it
  adjusts its reading of one to fit the other. A method described as "resizes
  images to 224×224" and code that resizes to 256 will be reported as
  consistent, because the model wants the story to cohere.
- **Existence and meaning are conflated.** A language model asked "is this
  implemented?" will happily confirm that a variable it saw defined is
  implemented — even when nothing ever reads it.
- **Absence is indistinguishable from oversight.** "I did not find it" and
  "it is not there" produce the same sentence, so a report cannot be audited.

PaperAudit is built to remove each of these failure modes.

---

## 2. The four stages

```
                        ┌───────────────────────────────────────────┐
   paper.pdf  ─────────▶│ Stage 1 — PAPER SIDE (sees no code)       │
                        │  parse → extract claims → filter → FREEZE  │
                        └───────────────────┬───────────────────────┘
                                            │  claims.frozen.json
                                            │  (signed, immutable)
                        ┌───────────────────▼───────────────────────┐
   repository  ────────▶│ Stage 2 — CODE SIDE (no LLM at all)      │
                        │  clone → repo-map → symbol index          │
                        └───────────────────┬───────────────────────┘
                                            │
                        ┌───────────────────▼───────────────────────┐
                        │ Stage 3 — COMPARISON                     │
                        │  forward · reachability · reverse · numeric│
                        └───────────────────┬───────────────────────┘
                                            │
                        ┌───────────────────▼───────────────────────┐
                        │ Stage 4 — HEALTH CHECKS & REPORT          │
                        │  data · seeds · evaluation · leakage       │
                        └───────────────────────────────────────────┘
```

### Stage 1 — the paper side, in isolation

The extractor receives the parsed paper and **nothing else**. It cannot see the
repository, so it cannot bend a claim to match the code.

Its output is a *frozen* claim set:

```json
{
  "paper_sha256": "…",
  "frozen_at": "2026-10-25T10:00:00+00:00",
  "extractor_version": "0.1.0",
  "claims": [
    {
      "id": "C-042",
      "kind": "parameter",
      "text": "batch size is set to 32",
      "quote": "We train all models with a batch size of 32.",
      "page": 5,
      "locator": {"section": "3.2", "paragraph": 4},
      "search_keys": ["batch_size", "batch size", "32"],
      "falsifiable": true
    }
  ],
  "signature": "sha256 over the canonical JSON of `claims`"
}
```

The signature makes the artefact **verifiable by a third party**: anyone can
re-run `paperaudit verify-freeze` to confirm that a report was produced from
exactly this claim set, and confirm that the claim set still matches the paper
by comparing `paper_sha256`.

#### Why the claim set is frozen

Freezing is not a formality — it is the mechanism that makes the audit
trustworthy. If the same agent extracted claims and judged the code, the
result would be "self-consistent" by construction, whatever the evidence. The
freeze converts the audit from a conversation into an **experiment**: the claim
set is a measurement of the paper, taken once, before any code was seen.

#### The quote requirement

Every extracted claim carries a `quote` that must appear **verbatim** in the
paper text (after whitespace normalisation). Claims whose quote cannot be
located in the PDF are discarded.

This is the single most effective defence against hallucinated claims. The
model's characteristic failure is to *summarise* — rewriting "32" as "a batch
size of thirty-two", or merging two sentences. Such a summary is unfalsifiable
against the source, so requiring the exact string removes it from the pipeline
before it can influence any conclusion.

#### What is and is not extracted

| Extracted | Not extracted |
|---|---|
| "batch size is set to 32" | "we propose a novel framework" |
| "we use AdamW with lr 3e-4" | "our method significantly outperforms baselines" |
| "the loss is L1 + 0.5·L2" | "the results are compelling" |
| "images are resized to 224×224" | "extensive experiments demonstrate effectiveness" |
| "we split the dataset 8:1:1" | "the model is lightweight" |

The right-hand column consists of statements that **no code can refute**. They
are filtered out by a rule-based matcher (motivational-language patterns in
English and Chinese) so that the claim budget is spent on checkable statements.

### Stage 2 — the code side, with no LLM

Everything in this stage is deterministic. Given the same repository it
produces byte-identical output, which is what allows the report's evidence
chain to be checked.

It produces:

- a **repo-map**: every file classified as `entrypoint`, `config`, `result`,
  `dataset`, `notebook`, `test`, `doc`, or `source`;
- a **symbol index**: functions, classes, methods, module-level variables and
  configuration keys, extracted with tree-sitter grammars (not regular
  expressions), with an **alias index** so that `batch_size` also resolves
  `batchSize` and `BATCH_SIZE`;
- a **text index** over source lines, used as the recall-oriented fallback
  when no symbol matches;
- **result-file scans** that pull numeric values out of logs, CSVs and JSON
  outputs, recording where each value came from;
- a **notebook index** that reads only headings and definitions — never the
  embedded base64 images or the stored cell outputs, which would otherwise
  dominate the context.

### Stage 3 — the comparison

#### 3a. Forward: claim → code

```
claim
  ├─ retrieve (deterministic): symbol index ∪ alias index ∪ config keys ∪ text search ∪ result files
  ├─ trim: rank by kind-match and path-match, keep the top N (default 12)
  ├─ adjudicate (LLM): does this candidate MEAN the same thing as the claim?
  └─ verify (deterministic): is the matched symbol actually reachable from an entrypoint?
```

The retrieval step is deliberately high-recall and low-precision; the trimming
step is what bounds the cost, so a 2 000-file repository does not turn into
hundreds of thousands of tokens.

The adjudication step is the **only** place a language model is asked for a
judgement in the whole pipeline, and it is asked a narrow question: *does this
code mean the same thing as this sentence?* It is never asked whether code
exists, because that is already settled.

#### 3b. Reachability: defined ≠ implemented

A symbol that is defined but never called does not implement the paper's
claim. PaperAudit walks the call graph upward from the matched symbol and
reports one of three outcomes:

| Outcome | Meaning | Effect on the status |
|---|---|---|
| `reachable` | A call path from an entrypoint reaches it | none |
| `defined_only` | Defined, but nothing calls it | `verified` → `partial` |
| `unverifiable` | Possibly dispatched dynamically (reflection, plugin registry) | → `unverifiable` |

Without this step, "the constant exists" would be reported as "the behaviour is
implemented" — the most common way a naive audit overstates its findings.

#### 3c. Reverse: code → claims

The forward direction asks whether the code does what the paper says. The
reverse direction asks what the code does **that the paper never mentions**.

This is the direction that catches the discrepancies most likely to break a
reproduction:

- the paper describes an L1 loss, but the code adds an undocumented regulariser;
- the paper says images are resized to 224×224, but training also performs a
  random crop;
- the paper claims no external data, but the code loads pretrained weights.

Importance is scored deterministically (configuration keys +3, preprocessing
functions +3, loss/optimizer logic +2, custom training-loop logic +2,
evaluation metric code +2, utilities +0), so the ordering of the findings does
not depend on the model.

#### 3d. Numeric tracing: paper number → result artefact

The tolerance is **derived from the paper's own precision** rather than being a
hard-coded constant:

| Paper writes | Value | Tolerance | Reasoning |
|---|---|---|---|
| `95.3` | 95.3 | ±0.05 | three significant figures, last one uncertain |
| `0.953` | 0.953 | ±0.0005 | three decimals |
| `95.3%` | 0.953 | ±0.0005 | percentage converted to a fraction |
| `0.9530` | 0.953 | ±0.00005 | four decimals |
| `≈95` | 95 | ±1.0 | approximation widens the bound twofold |
| `>95` | — | — | a relational constraint, not an equality |

The tolerance acknowledges that the paper's *stated precision* is limited; it
never widens a conclusion. When nothing matches, the result is `not_found` —
a tolerance is never used to rescue a missing value. A scale difference
between a fraction and a percentage (×100 or ÷100) is detected and flagged as
`scale_adjusted` rather than being silently applied.

### Stage 4 — health checks and report

Five deterministic checks cover the factors that the SCORE study identified as
decisive for reproduction:

| Check | Looks for |
|---|---|
| Data availability | dataset reference, split declaration, pinned revision, bundled data |
| Random seeds | seed set at all, seed reaching each random stage, consistent values |
| Evaluation script | evaluation entrypoint, metric defined, aggregation stated, separate split |
| Data leakage | scaler fitted before the split, model selected on the test set, statistics over the full dataset |
| Environment | dependency pinning, interpreter and CUDA versions |

Each check reports `pass`, `warn`, `fail`, or `unknown`. **`unknown` is
distinct from `pass`**: "we could not tell from the public materials" is
reported as such rather than being rounded to either pole. A failing check
always carries the line that triggered it.

---

## 3. The five states, and what they mean

| State | Meaning |
|---|---|
| `verified` | A consistent implementation was found, and it is reachable from an entrypoint. |
| `partial` | A related implementation was found, but it differs in some material way, or it is defined but never called. |
| `contradicted` | A specific, cited implementation conflicts with the claim. |
| `not_found` | The repository was searched and no corresponding implementation was located. |
| `unverifiable` | The question could not be decided statically (dynamic dispatch, missing LLM, external dependency). |

`not_found` and `unverifiable` are deliberately different. Collapsing them —
which is what most tools do — turns "we did not check" into "it is absent",
and that is how false accusations are manufactured.

Every claim carries **at least one evidence record**. A claim that was not
found carries an explicit `absence` record describing what was searched and
with which keys. The report's *evidence-chain completeness* is a hard
invariant: the tool refuses to emit a conclusion that has no citation.

---

## 4. Reproducibility of the tool itself

Every language-model call records:

- the model name,
- the sampling parameters (temperature, seed, top-p),
- the **prompt template version**,
- the SHA-256 of the prompt (the input),
- the SHA-256 of the output,
- token counts.

The report's appendix contains this log, so a reader can tell exactly which
model and which prompt produced which conclusion. The frozen claim set is
signed, and the whole report is emitted as HTML, JSON and Markdown, so the
artefacts can be diffed across runs.

The deterministic stages (`repo/`, `compare/numeric.py`, `checks/`) make **no
network calls at all** and are covered by an offline test job in CI.

---

## 5. Limitations, stated plainly

PaperAudit can only find discrepancies it is pointed at. In particular:

- It does **not** run the experiments. It compares a *static* code
  repository with a *static* paper. Behaviour that only appears at runtime,
  behind a flag, or in a checkpoint file, is invisible to it.
- It does **not** understand that a formula was implemented *differently but
  equivalently*. Equation claims are checked for the presence of the relevant
  symbols and code, not for algebraic equivalence.
- It does **not** judge whether a paper's results are correct — only whether
  the code appears to match the description.
- It cannot see what is **missing from the repository entirely** when the
  missing thing has no name to search for. `not_found` means "not located
  under the keys derived from this claim", not "definitively absent".
- Its claim extraction depends on a language model, so it inherits that
  model's blind spots. The quote-verification rule bounds but does not
  eliminate this.
- Coverage is English- and Chinese-language aware, but a paper in another
  language will be extracted with reduced quality.

See [limits.md](limits.md) for the ethical and interpretive boundaries.

---

## 6. Reproducing a published audit

```bash
# 1. Extract and freeze the claims (this never touches the repository).
paperaudit extract --paper paper.pdf --out claims.frozen.json

# 2. Verify the freeze.
paperaudit verify-freeze --claims claims.frozen.json

# 3. Compare against the repository.
paperaudit compare --claims claims.frozen.json --repo https://github.com/owner/repo --out ./audit-out

# Or run everything in one pass:
paperaudit audit --paper paper.pdf --repo https://github.com/owner/repo --out ./audit-out
```

Because stage 1 and stage 2 are independent, a third party can re-extract the
claims from the same PDF and check that the signature still matches. That is
the point of the freeze: the audit is a claim about *a specific reading of a
specific paper*, and that reading can be checked rather than taken on trust.
