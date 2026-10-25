"""Repository acquisition.

PaperAudit needs a checkout of the *official* repository before it can say
anything about "the code".  This module obtains that checkout in the most
conservative way possible:

* A **local directory** is used in place.  Nothing is copied, nothing is
  modified — the caller's working tree stays exactly as it was.
* A **remote URL** is cloned with ``git clone --depth 1``.  The network is
  unreliable in practice, so *nothing here ever raises*: a failed clone is
  reported as a :class:`CloneResult` with ``ok=False`` and a human readable
  ``error``.

The resulting commit hash is recorded so a report can be tied to an exact
revision of the code.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

__all__ = ["CloneResult", "clone_repo", "current_commit", "git_remote"]

GIT_TIMEOUT_SECONDS = 300
"""Upper bound (seconds) for a single ``git`` invocation."""


@dataclass(slots=True)
class CloneResult:
    """Outcome of acquiring a repository.

    Attributes:
        path: Absolute or relative path of the checkout that is now usable.
        url: The source that was requested (a URL, or the local directory).
        commit: The resolved commit hash, or ``""`` when it is unknown.
        ok: ``True`` when a usable checkout is available at :attr:`path`.
        error: Human readable description of what went wrong (empty on success).
        is_local: ``True`` when the source was an existing local directory.
    """

    path: str
    url: str
    commit: str
    ok: bool
    error: str = ""
    is_local: bool = False


def _run_git(args: list[str], cwd: str | Path | None = None) -> tuple[int, str, str]:
    """Run ``git`` with *args* and return ``(returncode, stdout, stderr)``.

    Never raises: a missing ``git`` binary or a timeout is reported through the
    return code.
    """
    git = shutil.which("git")
    if git is None:
        return 127, "", "git executable not found on PATH"
    try:
        proc = subprocess.run(  # fixed argv, no shell
            [git, *args],
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return 124, "", f"git {' '.join(args)} timed out after {GIT_TIMEOUT_SECONDS}s"
    except OSError as exc:  # pragma: no cover - platform dependent
        return 1, "", f"git {' '.join(args)} failed: {exc}"
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def current_commit(path: str | Path) -> str:
    """Return the ``HEAD`` commit of the git checkout at *path*.

    Returns an empty string when *path* is not a git repository, when ``git``
    is unavailable, or when the command fails for any other reason.  This
    function never raises.
    """
    code, out, _err = _run_git(["rev-parse", "HEAD"], cwd=path)
    if code != 0:
        return ""
    return out.strip()


def git_remote(path: str | Path) -> str:
    """Return the ``origin`` remote URL of the checkout at *path*.

    Returns an empty string when the directory is not a git checkout or when
    it has no ``origin`` remote.  This function never raises.
    """
    code, out, _err = _run_git(["remote", "get-url", "origin"], cwd=path)
    if code != 0:
        return ""
    return out.strip()


def clone_repo(source: str, dest: str | Path, *, commit: str | None = None) -> CloneResult:
    """Obtain a checkout of *source* at *dest*.

    Args:
        source: Either an existing local directory or a git URL.
        dest: Where the checkout should live.  Ignored for local sources,
            which are used in place.
        commit: Optional commit to check out after cloning.

    Returns:
        A :class:`CloneResult`.  Network and git failures are reported through
        ``ok=False`` and ``error``; this function does not raise.
    """
    src = Path(source).expanduser()
    if src.is_dir():
        head = current_commit(src)
        error = ""
        if commit and head and head != commit:
            error = (
                f"requested commit {commit} differs from local HEAD {head}; "
                "using the local checkout unchanged"
            )
        return CloneResult(
            path=str(src),
            url=str(src),
            commit=head,
            ok=True,
            error=error,
            is_local=True,
        )

    dest_path = Path(dest).expanduser()
    try:
        if dest_path.exists() and any(dest_path.iterdir()):
            return CloneResult(
                path=str(dest_path),
                url=source,
                commit="",
                ok=False,
                error=f"destination {dest_path} already exists and is not empty",
            )
        dest_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return CloneResult(
            path=str(dest_path),
            url=source,
            commit="",
            ok=False,
            error=f"cannot prepare destination {dest_path}: {exc}",
        )

    code, _out, err = _run_git(["clone", "--depth", "1", source, str(dest_path)])
    if code != 0:
        return CloneResult(
            path=str(dest_path),
            url=source,
            commit="",
            ok=False,
            error=f"git clone failed: {err or 'unknown error'}",
        )

    if commit:
        fetch_code, _fout, ferr = _run_git(
            ["fetch", "--depth", "1", "origin", commit], cwd=dest_path
        )
        if fetch_code != 0:
            checkout_code, _cout, cerr = _run_git(["checkout", commit], cwd=dest_path)
            if checkout_code != 0:
                return CloneResult(
                    path=str(dest_path),
                    url=source,
                    commit=current_commit(dest_path),
                    ok=False,
                    error=f"cannot check out commit {commit}: {cerr or ferr}",
                )
        else:
            checkout_code, _cout, cerr = _run_git(["checkout", "FETCH_HEAD"], cwd=dest_path)
            if checkout_code != 0:
                return CloneResult(
                    path=str(dest_path),
                    url=source,
                    commit=current_commit(dest_path),
                    ok=False,
                    error=f"cannot check out commit {commit}: {cerr}",
                )

    return CloneResult(
        path=str(dest_path),
        url=source,
        commit=current_commit(dest_path),
        ok=True,
        error="",
        is_local=False,
    )
