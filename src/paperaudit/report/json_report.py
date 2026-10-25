"""Stage 4d — the machine-readable report.

The JSON artefact is the raw, lossless dump of the :class:`AuditReport`
model.  It is meant for other programs (and for re-running the analysis), not
for human eyes, so it is *not* filtered through the wording policy of
:mod:`paperaudit.report.language` — it reproduces the audited material
exactly, including the wording of the paper and of the repository.
"""

from __future__ import annotations

from pathlib import Path

from paperaudit.models import AuditReport

__all__ = ["render_json", "write_json"]


def render_json(report: AuditReport) -> str:
    """Render ``report`` as pretty-printed JSON."""
    return report.model_dump_json(indent=2)


def write_json(report: AuditReport, path: str | Path) -> Path:
    """Render ``report`` and write the JSON dump to ``path`` (UTF-8)."""
    target = Path(path)
    if target.parent and not target.parent.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_json(report), encoding="utf-8")
    return target
