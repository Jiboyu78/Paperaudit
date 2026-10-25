"""Tests for reachability verification.

Reachability is what separates PaperAudit from tools that treat *any*
definition as evidence of implementation: a config key that exists but is
never read does not implement a paper claim, and a definition that is
dispatched dynamically cannot be judged statically.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from paperaudit.compare.reachability import (
    apply_reachability_to_status,
    reaches_entrypoint,
    verify_reachability,
)
from paperaudit.models import CodeSymbol, Reachability, RepoMap
from paperaudit.repo.index import SymbolIndex
from paperaudit.repo.mapper import build_repo_map


@pytest.fixture()
def repo_tree(tmp_path: Path) -> Path:
    """A repo with a wired entrypoint, an orphan, and a registry user."""
    src = tmp_path / "src"
    src.mkdir(parents=True)
    (src / "train.py").write_text(
        "def main():\n"
        "    model = build_model()\n"
        "    train(model)\n"
        "\n"
        "def train(model):\n"
        "    loss = compute_loss(model)\n"
        "    return loss\n"
        "\n"
        "def compute_loss(model):\n"
        "    return 0.0\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )
    (src / "orphan.py").write_text(
        "def unused_helper():\n"
        "    return 42\n"
        "\n"
        "def another_orphan():\n"
        "    return unused_helper()\n",
        encoding="utf-8",
    )
    (src / "plugin_impl.py").write_text(
        "def load_module():\n    registry = {}\n    registry['a'] = 1\n    return registry\n",
        encoding="utf-8",
    )
    return tmp_path


def _index_for(root: Path) -> tuple[RepoMap, SymbolIndex, str]:
    repo_map = build_repo_map(str(root))
    index = SymbolIndex.from_symbols(repo_map.symbols)
    return repo_map, index, str(root)


def _symbol(repo_map: RepoMap, name: str) -> CodeSymbol:
    matches = [s for s in repo_map.symbols if s.name == name]
    assert matches, f"symbol {name!r} not found in repo map"
    return matches[0]


def test_leaf_called_from_entrypoint_is_reachable(repo_tree: Path) -> None:
    repo_map, index, root = _index_for(repo_tree)
    loss = _symbol(repo_map, "compute_loss")
    assert verify_reachability(loss, repo_map, index, root) is Reachability.REACHABLE


def test_entrypoint_function_itself_is_reachable(repo_tree: Path) -> None:
    repo_map, index, root = _index_for(repo_tree)
    train = _symbol(repo_map, "train")
    assert verify_reachability(train, repo_map, index, root) is Reachability.REACHABLE


def test_uncalled_symbol_is_defined_only(repo_tree: Path) -> None:
    repo_map, index, root = _index_for(repo_tree)
    orphan = _symbol(repo_map, "another_orphan")
    # another_orphan is called by nobody, so it is only defined.
    assert verify_reachability(orphan, repo_map, index, root) is Reachability.DEFINED_ONLY


def test_symbol_with_dynamic_marker_is_unverifiable(repo_tree: Path) -> None:
    repo_map, index, root = _index_for(repo_tree)
    loader = _symbol(repo_map, "load_module")
    assert verify_reachability(loader, repo_map, index, root) is Reachability.UNVERIFIABLE


def test_caller_chain_below_an_entrypoint_is_reachable(repo_tree: Path) -> None:
    repo_map, index, root = _index_for(repo_tree)
    helper = _symbol(repo_map, "unused_helper")
    # unused_helper is called by another_orphan, which never reaches an
    # entrypoint: still defined_only, not reachable.
    assert verify_reachability(helper, repo_map, index, root) is Reachability.DEFINED_ONLY


def test_reaches_entrypoint_short_circuits_on_entrypoint_file(repo_tree: Path) -> None:
    repo_map, index, root = _index_for(repo_tree)
    main = _symbol(repo_map, "main")
    assert reaches_entrypoint(main, repo_map, index, root) is True


def test_reaches_entrypoint_false_for_detached_symbols(repo_tree: Path) -> None:
    repo_map, index, root = _index_for(repo_tree)
    orphan = _symbol(repo_map, "another_orphan")
    assert reaches_entrypoint(orphan, repo_map, index, root) is False


def test_reaches_entrypoint_handles_cycles(repo_tree: Path) -> None:
    # A repo where two functions call each other must not loop forever.
    cyclic = repo_tree / "src" / "cyclic.py"
    cyclic.write_text(
        "def ping():\n    return pong()\n\ndef pong():\n    return ping()\n",
        encoding="utf-8",
    )
    repo_map, index, root = _index_for(repo_tree)
    ping = _symbol(repo_map, "ping")
    assert reaches_entrypoint(ping, repo_map, index, root, max_depth=6) is False


def test_reaches_entrypoint_depth_limit_stops_deep_chains(repo_tree: Path) -> None:
    repo_map, index, root = _index_for(repo_tree)
    orphan = _symbol(repo_map, "another_orphan")
    assert reaches_entrypoint(orphan, repo_map, index, root, max_depth=1) is False


# --------------------------------------------------------------------------------------
# apply_reachability_to_status
# --------------------------------------------------------------------------------------


def test_none_reachability_never_downgrades() -> None:
    """Evidence that is not a code symbol (e.g. a results file) is not judged."""
    status, note = apply_reachability_to_status("verified", None)
    assert status == "verified"
    assert note == ""


def test_defined_only_downgrades_verified_to_partial() -> None:
    status, note = apply_reachability_to_status("verified", Reachability.DEFINED_ONLY)
    assert status == "partial"
    assert note


def test_defined_only_keeps_partial_untouched() -> None:
    status, _ = apply_reachability_to_status("partial", Reachability.DEFINED_ONLY)
    assert status == "partial"


def test_defined_only_keeps_not_found() -> None:
    status, _ = apply_reachability_to_status("not_found", Reachability.DEFINED_ONLY)
    assert status == "not_found"


def test_unverifiable_downgrades_verified() -> None:
    status, note = apply_reachability_to_status("verified", Reachability.UNVERIFIABLE)
    assert status == "unverifiable"
    assert note


def test_unverifiable_downgrades_partial() -> None:
    status, _ = apply_reachability_to_status("partial", Reachability.UNVERIFIABLE)
    assert status == "unverifiable"


def test_unverifiable_keeps_not_found() -> None:
    status, _ = apply_reachability_to_status("not_found", Reachability.UNVERIFIABLE)
    assert status == "not_found"


def test_reachable_keeps_verified() -> None:
    status, note = apply_reachability_to_status("verified", Reachability.REACHABLE)
    assert status == "verified"
    assert note == ""
