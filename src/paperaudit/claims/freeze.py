"""Freezing and signing the claim set.

The frozen file is the contract between Stage 1 and Stages 2-4. It contains:

* the SHA-256 of the paper the claims came from,
* the extractor version that produced them,
* a timestamp, and
* a signature over the canonical JSON of the claim list.

A third party can re-run ``paperaudit verify-freeze`` to confirm that a report
was produced from exactly this claim set, and can confirm the claims still
match the paper by re-extracting and comparing hashes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from paperaudit.models import Claim, FrozenClaims


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file's bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def freeze_claims(
    claims: list[Claim],
    *,
    paper_sha256: str,
    paper_title: str = "",
    extractor_version: str = "0.1.0",
) -> FrozenClaims:
    """Build a signed, immutable claim set."""
    frozen = FrozenClaims(
        schema_version="1.1",
        paper_sha256=paper_sha256,
        paper_title=paper_title,
        extractor_version=extractor_version,
        claims=list(claims),
    )
    frozen.sign()
    return frozen


def save_frozen(frozen: FrozenClaims, path: str | Path) -> Path:
    """Write the frozen claim set to disk (pretty-printed, stable ordering)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = frozen.model_dump(mode="json")
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    return target


def load_frozen(path: str | Path) -> FrozenClaims:
    """Load a frozen claim set, verifying its signature on the way in.

    Raises :class:`ValueError` when the signature does not match, because a
    tampered claim set must never silently flow into the comparison stages.
    """
    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    frozen = FrozenClaims.model_validate(payload)
    if not frozen.signature:
        raise ValueError(f"{source}: frozen claim set has no signature")
    if not frozen.verify():
        raise ValueError(
            f"{source}: signature mismatch — the frozen claim set has been modified "
            f"after it was signed (expected {frozen.compute_signature()}, "
            f"found {frozen.signature})"
        )
    return frozen


def verify_frozen_file(path: str | Path) -> tuple[bool, str]:
    """Check a frozen file's signature without raising.

    Returns ``(ok, message)`` so the CLI can report the outcome directly.
    """
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"cannot read {source}: {exc}"

    try:
        frozen = FrozenClaims.model_validate(payload)
    except Exception as exc:
        return False, f"{source}: invalid frozen claim set: {exc}"

    if not frozen.signature:
        return False, f"{source}: frozen claim set has no signature"

    expected = frozen.compute_signature()
    if expected != frozen.signature:
        return (
            False,
            f"{source}: signature mismatch (expected {expected}, found {frozen.signature})",
        )

    return (
        True,
        f"{source}: signature OK ({frozen.signature[:16]}…, "
        f"{len(frozen.claims)} claims, paper {frozen.paper_sha256[:16]}…)",
    )


def paper_fingerprint(path: str | Path) -> str:
    """Hash of the paper file, used to bind a frozen set to its source."""
    return file_sha256(path)
