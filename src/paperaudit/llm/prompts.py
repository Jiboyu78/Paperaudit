"""Prompt templates.

Every template carries a **version**. The version is recorded in
:class:`~paperaudit.models.LLMCallRecord` so a result can be traced back to the
exact prompt that produced it. Bump the version whenever the wording changes in
a way that could alter the output.

Design constraints baked into the templates:

* The extraction prompt asks for a *verbatim quote* which is later verified
  against the PDF text. This is the primary defence against hallucinated claims.
* The matching prompt is only ever shown a claim and a bounded set of code
  candidates. It is asked to judge *semantic equivalence*, never existence —
  existence is decided by the deterministic retrieval stage.
* No template asks the model for a value judgement about the paper.
"""

from __future__ import annotations

import json
from typing import Any

EXTRACT_VERSION = "extract-v1"
MATCH_VERSION = "match-v1"
REVERSE_VERSION = "reverse-v1"

EXTRACT_SYSTEM = """\
You extract falsifiable claims from machine-learning research papers.

You are given the paper's text section by section. For each sentence that
states a concrete method, parameter, data-processing step, or experimental
setup, produce one claim.

Hard rules:
1. Every claim MUST include a `quote` that appears VERBATIM in the text you were
   given. Do not paraphrase, re-order, translate, normalise units, or fix
   spelling inside the quote. If you cannot copy it exactly, drop the claim.
2. Extract only claims that code could refute: a reader with the repository
   could check "is this what the code does?".
3. Do NOT extract motivational or summary statements ("we propose a novel
   framework", "extensive experiments demonstrate effectiveness", "our method is
   lightweight"). They cannot be checked.
4. Keep numbers exactly as written, including units and percentages.
5. If one sentence states several checkable facts, split it into several claims.
6. `search_keys` should be short strings that would plausibly appear as
   identifiers, config keys, or literals in the implementation (e.g. "batch_size",
   "32", "AdamW", "0.9", "momentum").

Output strict JSON only, no prose, in exactly this shape:
{"claims": [{"text": "...", "quote": "...", "kind": "parameter", "falsifiable": true, "search_keys": ["..."]}]}

`kind` must be one of: "equation", "parameter", "dataflow", "experiment".
Use:
- "parameter" for hyperparameter and setting values;
- "dataflow" for preprocessing / dataset construction / augmentation steps;
- "experiment" for experimental protocol, baselines, metrics, reported results;
- "equation" for an explicit formula, objective, or algorithmic update rule.
"""

MATCH_SYSTEM = """\
You compare a claim from a research paper against candidate code snippets from
the repository that implements it.

You judge SEMANTIC AGREEMENT between the claim and the code — you do not decide
whether code exists (the candidates are already the retrieved candidates, and
whether they exist is decided elsewhere).

Status definitions:
- "verified": the code implements the claim consistently (same value, same
  behaviour, same named quantity). If the claim states a value, the code must
  show that value.
- "partial": the code relates to the claim but differs in some material way
  (different value, weaker guarantee, only part of the described behaviour), or
  it implements the claim only in part.
- "contradicted": the code implements something incompatible with the claim
  (a different value or a genuinely different procedure).
- "not_found": none of the candidates relate to the claim.
- "unverifiable": the candidates cannot be judged because the behaviour depends
  on runtime state, an external service, hardware, or a trained checkpoint that
  is not in the candidates.

Rules:
- Cite evidence by its `index` (the number shown in the candidate list).
- Never invent a file path, line number, or snippet that is not in the candidates.
- Prefer "partial" over "contradicted" when you are not certain; reserve
  "contradicted" for a clear, specific conflict you can point at.
- The `reasoning` field states what the code does, factually. Never characterise
  the authors' intent, and never use words implying misconduct.

Output strict JSON only:
{"status": "verified", "confidence": 0.9, "reasoning": "...", "evidence_indexes": [0, 2]}
`confidence` is between 0 and 1. `evidence_indexes` may be empty only when the
status is "not_found" or "unverifiable".
"""

REVERSE_SYSTEM = """\
You check whether a piece of code is described anywhere in a research paper.

You are given the paper's claims (each with a short statement of what the paper
says) and one code unit. Decide whether the code unit is covered by any claim.

Answer "covered" only if a claim describes the same behaviour, purpose, or
configuration as the code unit. A claim about a different aspect of the same
file does not cover it. Answer "uncovered" when no claim describes it.

Be conservative: when the code unit is trivial (a logger call, a formatting
helper, an import shim) answer "covered" even if no claim mentions it, so that
it does not show up as an undocumented implementation.

Output strict JSON only:
{"covered": false, "best_claim_id": null, "confidence": 0.8, "reason": "..."}
"""


def build_extract_prompt(section_title: str, paragraphs: list[dict[str, Any]]) -> str:
    """Prompt for extracting claims from one section of the paper."""
    body = "\n\n".join(
        f"[paragraph {i + 1} | page {p.get('page', '?')}]\n{p.get('text', '')}"
        for i, p in enumerate(paragraphs)
    )
    return (
        f"Section: {section_title or '(untitled section)'}\n"
        f"Number of paragraphs: {len(paragraphs)}\n\n"
        f"--- PAPER TEXT ---\n{body}\n--- END PAPER TEXT ---\n\n"
        "Extract the falsifiable claims from this section. "
        'Return strict JSON of the form {"claims": [...]}.'
    )


def build_match_prompt(
    claim_text: str,
    claim_quote: str,
    claim_kind: str,
    candidates: list[dict[str, Any]],
) -> str:
    """Prompt for matching one claim against retrieved code candidates."""
    rendered: list[str] = []
    for i, cand in enumerate(candidates):
        rendered.append(
            f"[{i}] file: {cand.get('path', '')}\n"
            f"    line: {cand.get('line', '')}\n"
            f"    via: {cand.get('via', '')}\n"
            f"    snippet:\n" + _indent(str(cand.get("snippet", "")))
        )
    candidates_block = "\n".join(rendered) if rendered else "(no candidates retrieved)"
    return (
        f"CLAIM KIND: {claim_kind}\n"
        f"CLAIM: {claim_text}\n"
        f"PAPER QUOTE: {claim_quote}\n\n"
        f"--- CANDIDATE CODE ({len(candidates)}) ---\n"
        f"{candidates_block}\n"
        "--- END CANDIDATE CODE ---\n\n"
        "Judge the semantic agreement. Return strict JSON with keys "
        "status, confidence, reasoning, evidence_indexes."
    )


def build_reverse_prompt(code_unit: str, claims: list[dict[str, Any]]) -> str:
    """Prompt for the reverse (code -> claims) direction."""
    rendered = "\n".join(
        f"- [{c.get('id', '')}] ({c.get('kind', '')}) {c.get('text', '')}" for c in claims
    )
    return (
        f"--- CODE UNIT ---\n{code_unit}\n--- END CODE UNIT ---\n\n"
        f"--- PAPER CLAIMS ({len(claims)}) ---\n"
        f"{rendered or '(no claims)'}\n"
        "--- END PAPER CLAIMS ---\n\n"
        "Is this code unit described by any claim? Return strict JSON with keys "
        "covered, best_claim_id, confidence, reason."
    )


def _indent(text: str, prefix: str = "    ") -> str:
    return "\n".join(prefix + line for line in text.splitlines())


def dump_payload(payload: Any) -> str:
    """Stable JSON dump used inside prompts."""
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)
