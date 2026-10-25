"""Output-language policy for PaperAudit.

PaperAudit is an academic-integrity *tool*, not an accusation machine.  Every
artefact it produces describes **the state of the public materials** — the
paper and the public code repository that implements it — and nothing else.
The wording used in the report is therefore restricted to a small, explicit
vocabulary.

Forbidden terms
---------------
The terms below must never appear in user-facing output (HTML, Markdown, or
any other human-readable artefact).  They would turn a description of the
public materials into an accusation about the authors, which PaperAudit is
never in a position to make.

The permitted framing is:

* "与公开材料不一致" / "not consistent with the public materials"
* "未在公开材料中找到" / "not found in the public materials"
* "公开材料的状态" / "the state of the public materials"

Note that ``falsifiable`` — the term PaperAudit uses for the claims it
extracts — is *not* a substring of ``falsification`` and is therefore
unaffected.
"""

from __future__ import annotations

import re

__all__ = [
    "FORBIDDEN_TERMS",
    "PLACEHOLDER",
    "lint_report_text",
    "sanitize_text",
    "scan_forbidden_terms",
]


FORBIDDEN_TERMS: list[str] = [
    # Chinese
    "造假",
    "欺骗",
    "虚假",
    "伪造",
    "作弊",
    # English
    "fraud",
    "fraudulent",
    "fake",
    "falsification",
    "misconduct",
    "cheating",
    "plagiarism",
]
"""Terms that must never appear in user-facing output.

The list is deliberately a *closed* vocabulary: adding a term changes the
output contract of every renderer, so it is done on purpose, in one place.
"""


PLACEHOLDER: str = "[removed]"
"""Marker used when a forbidden term has to be masked out of quoted material."""


_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (term, re.compile(re.escape(term), re.IGNORECASE)) for term in FORBIDDEN_TERMS
]


def _found_terms(text: str) -> set[str]:
    """Return every forbidden term occurring in ``text`` (case-insensitive)."""
    if not text:
        return set()
    return {term for term, pattern in _PATTERNS if pattern.search(text)}


def scan_forbidden_terms(text: str) -> list[str]:
    """Scan ``text`` for forbidden terms.

    Returns the distinct terms that occur in ``text``, ordered as in
    :data:`FORBIDDEN_TERMS`.  When a matched term is a substring of another
    matched term (``fraud`` inside ``fraudulent``) only the longer, more
    specific term is reported.

    The match is case-insensitive and does not use word boundaries: an
    occurrence anywhere in the text counts, which is the strictest reading of
    "must never appear in user-facing output".
    """
    found = _found_terms(text)
    return [
        term
        for term in FORBIDDEN_TERMS
        if term in found and not any(other != term and term in other for other in found)
    ]


def lint_report_text(text: str) -> list[str]:
    """Lint a rendered artefact and return the forbidden terms it contains.

    This is the function every renderer calls on its own output; a non-empty
    result means the artefact must not be shipped.
    """
    return scan_forbidden_terms(text)


def sanitize_text(text: str, placeholder: str = PLACEHOLDER) -> str:
    """Mask forbidden terms inside (untrusted) quoted material.

    Papers and repositories are untrusted input: a dataset may legitimately be
    named after one of the forbidden terms.  Such an occurrence is replaced by
    ``placeholder`` instead of being echoed verbatim, so that the rendered
    artefact can never contain a forbidden term while the *surrounding*
    material stays intact.

    The case of the matched text is preserved so that the reader can still see
    that *something* was masked.
    """
    if not text:
        return text

    def _replace(match: re.Match[str]) -> str:
        original = match.group(0)
        if original.isupper():
            return placeholder.upper()
        if original[:1].isupper():
            return placeholder[:1].upper() + placeholder[1:]
        return placeholder

    for term in FORBIDDEN_TERMS:
        text = re.sub(re.escape(term), _replace, text, flags=re.IGNORECASE)
    return text
