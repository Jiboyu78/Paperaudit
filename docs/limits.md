# Limits, and what this tool does not claim

PaperAudit examines the relationship between a published paper and the code
published alongside it. It is a **consistency-checking instrument**, and it is
easy to misread the output of such an instrument. This document states the
boundaries explicitly so that a report produced by this tool cannot reasonably
be read as an accusation.

---

## 1. The one-sentence version

> PaperAudit reports **the state of the public materials** — what a reader
> following the paper and the repository exactly as published would encounter.
> It does not assess the quality, honesty, or correctness of the research.

---

## 2. What the grades mean

| Grade | Meaning |
|---|---|
| `reproducible` | Data and code appear present, the key claims were all verified, and no check failed. |
| `conditionally_reproducible` | The core path is intact, but some data or code is partially missing. |
| `not_reproducible` | A key claim conflicts with the code, or key implementation details are absent from the public materials. |
| `undetermined` | There was not enough material to reach a conclusion. |

Read `not_reproducible` as **"not reproducible from the public materials"**,
never as "not reproducible" in the absolute, and never as a statement about
the authors. A repository that was never intended to be the full implementation,
a supplementary repository that points elsewhere, a paper with a private data
licence — all of these produce the same grade, and all of them are ordinary,
legitimate situations.

---

## 3. Words the tool will not use

The report renderers run a **lint** over their own output and refuse to
produce a report containing any of the following:

- 造假 · 欺骗 · 虚假 · 伪造 · 作弊
- fraud · fraudulent · fake · falsification · misconduct · cheating · plagiarism

This is enforced in code (`paperaudit/report/language.py`), not by convention,
and there is a test that fails the build if the ban is lifted.

The tool has five states (`verified`, `partial`, `contradicted`, `not_found`,
`unverifiable`), a confidence value, and a mandatory evidence chain. There is
deliberately no "one-click accusation" feature and no scoring system that
would rank papers by suspected misconduct.

---

## 4. Known limitations

### 4.1 It is a static analyser

PaperAudit never runs the experiments. It compares a static repository with a
static paper. Anything that only manifests at runtime is out of scope:

- behaviour behind a command-line flag that defaults to off,
- logic that depends on a trained checkpoint,
- a preprocessing step that only runs on a specific hardware path,
- a bug that only appears on a particular data distribution.

### 4.2 `not_found` is not `absent`

`not_found` means: *no implementation was located using the retrieval keys
derived from this claim*. It does not mean the implementation is absent. The
retrieval keys come from the claim's own wording, so a claim that describes a
behaviour without naming it in code terms can be missed. Every `not_found`
verdict carries the keys that were searched, so a reader can judge for
themselves.

### 4.3 Equation claims are checked shallowly

Equation claims are verified by looking for the relevant symbols and the code
that manipulates them. PaperAudit does **not** check algebraic equivalence: a
reimplementation that is mathematically identical but written differently will
be reported as `partial` or `not_found`.

### 4.4 Numeric tolerance reflects stated precision, not true precision

The tolerance is derived from how many digits the paper prints. A paper that
rounds to two decimals and a log that stores full precision will match. But a
paper that prints a number it computed at full precision and merely *displays*
it rounded will also match — which is the desired behaviour, but it means the
tolerance is a statement about the paper's wording, not about its computation.

### 4.5 The model can still be wrong

Claim extraction uses a language model. The quote-verification rule removes
hallucinated *quotes*, and the filter removes motivational statements, but a
model can still:

- mis-classify a claim's kind (mitigated by rule-based re-classification),
- miss a checkable claim entirely (a recall limitation),
- split one claim into two, or merge two into one.

The rule-based filter corrects the kind and rejects unlocatable quotes, but it
cannot recover a claim the model never produced.

### 4.6 Language coverage

The motivational-language filter and the claim-kind rules cover English and
Chinese. A paper in another language will still be processed, but with reduced
filtering quality and a higher rate of false motivational classifications.

### 4.7 The health checks are heuristics

The data, seed, evaluation and leakage checks are **pattern-based heuristics**
over source code. They are tuned to be conservative — a check reports `unknown`
rather than guessing — but they will miss a leak expressed in an unusual way,
and they can fire on code that looks like a leak but is not. Every failing
check cites the exact line so a reader can adjudicate it.

### 4.8 The repository may not be the one used

The audit reads whatever repository the user points it at. A repository that
was rewritten after publication, a fork, or a partial copy will produce
findings that describe *that* repository, not the original work. The report
records the commit it inspected.

---

## 5. How to use the output responsibly

**Do:**

- read the evidence chain before acting on any finding;
- treat `unverifiable` and `unknown` as open questions, not as clean bills of
  health;
- check the tool's own limits against the specific paper — a theoretical
  paper with no repository is outside its scope;
- consider that the authors may have published a deliberately partial
  repository with a pointer to the rest;
- give the authors a chance to respond. Most discrepancies have an innocent
  explanation (an ablation that was removed, a preprocessing step that lives
  in a notebook, a default that was overridden in the shell).

**Do not:**

- use a `not_reproducible` grade as a headline;
- quote a finding without its file:line citation;
- treat the tool's output as a review decision — it is one input to a human
  judgement, alongside reading the paper and the code;
- assume the absence of a discrepancy means the work is correct — it means the
  tool did not find one, which is a much weaker statement.

---

## 6. A note on intended users

The tool is built for three groups, and the report's framing differs slightly
for each:

| User | What they want | Where to look |
|---|---|---|
| Graduate students | Which papers can I actually reproduce? | The grade, the `not_found` list, the data/seed checks |
| Reviewers | Is the method implemented as described? | The claim ↔ evidence table, the reachability column |
| Reproducibility researchers | Where do papers and code drift apart? | The reverse scan, the numeric trace table |

None of these uses requires the tool to make a judgement about the authors,
and none of them is served by one.
