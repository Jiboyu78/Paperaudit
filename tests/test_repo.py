"""Tests for the deterministic repository mapper (Stage 2).

Every test builds its own synthetic repository inside ``tmp_path`` — nothing
here touches the network, and no real repository is required.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from paperaudit.models import FileCategory
from paperaudit.repo import (
    NUMBER_PATTERN,
    RESULT_EXTENSIONS,
    SUPPORTED_LANGUAGES,
    build_alias_index,
    build_repo_map,
    build_text_index,
    classify_file,
    clone_repo,
    current_commit,
    detect_language,
    extract_config_keys,
    extract_config_numbers,
    extract_numbers,
    extract_symbols,
    extract_symbols_from_source,
    find_callers,
    find_result_files,
    has_dynamic_usage,
    index_notebook,
    index_notebooks,
    is_source_file,
    normalize,
)
from paperaudit.repo.index import SymbolIndex

# --------------------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------------------

PYTHON_SOURCE = '''"""Module docstring."""

import os

# The batch size used for training.
BATCH_SIZE = 32
LEARNING_RATE = 0.001


def encode(text, batch_size=BATCH_SIZE):
    """Encode a batch of text."""
    return text


class Encoder:
    """The encoder."""

    def forward(self, x):
        """Run one forward pass."""
        return encode(x)
'''

JAVASCRIPT_SOURCE = """// Training entry point.
export const batchSize = 64;

export function runTraining(config) {
  return batchSize;
}

export class Trainer {
  train() {
    return runTraining({});
  }
}
"""

YAML_CONFIG = """trainer:
  batch_size: 32
  epochs: 10
seed: 42
"""

TOML_CONFIG = """[model]
width = 512
depth = 12

[optim]
lr = 0.001
"""

JSON_CONFIG = """{
  "trainer": {"batch_size": 32},
  "seed": 42
}
"""

CSV_RESULTS = """epoch,acc,loss
1,0.912,0.35
2,0.942,0.21
"""

LOG_OUTPUT = """2024-01-01 INFO accuracy=0.942 loss=0.21
"""

BASE64_IMAGE = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="

NOTEBOOK = {
    "cells": [
        {
            "cell_type": "markdown",
            "source": ["# Results\n", "\n", "## Accuracy\n"],
            "metadata": {},
        },
        {
            "cell_type": "code",
            "source": [
                "import numpy as np\n",
                "\n",
                "def compute(x):\n",
                "    return x * 2\n",
                "\n",
                "print('Final accuracy: 0.942')\n",
            ],
            "outputs": [
                {
                    "output_type": "display_data",
                    "data": {"image/png": BASE64_IMAGE},
                    "metadata": {},
                }
            ],
            "execution_count": 1,
            "metadata": {},
        },
        {
            "cell_type": "code",
            "source": ["class Model:\n", "    def step(self):\n", "        return 1\n"],
            "outputs": [],
            "execution_count": 2,
            "metadata": {},
        },
    ],
    "metadata": {},
    "nbformat": 4,
    "nbformat_minor": 5,
}


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    """Build a small but representative synthetic repository."""
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "config").mkdir()
    (root / "results").mkdir()
    (root / "tests").mkdir()
    (root / "docs").mkdir()

    (root / "src" / "model.py").write_text(PYTHON_SOURCE, encoding="utf-8")
    (root / "src" / "app.js").write_text(JAVASCRIPT_SOURCE, encoding="utf-8")
    (root / "config" / "exp.yaml").write_text(YAML_CONFIG, encoding="utf-8")
    (root / "config" / "exp.toml").write_text(TOML_CONFIG, encoding="utf-8")
    (root / "config" / "exp.json").write_text(JSON_CONFIG, encoding="utf-8")
    (root / "results" / "metrics.csv").write_text(CSV_RESULTS, encoding="utf-8")
    (root / "results" / "run.log").write_text(LOG_OUTPUT, encoding="utf-8")
    (root / "results" / "metrics.json").write_text(
        json.dumps({"final": {"acc": 0.942, "epoch": 2}}, indent=2), encoding="utf-8"
    )
    (root / "tests" / "test_model.py").write_text(
        "def test_x():\n    assert True\n", encoding="utf-8"
    )
    (root / "docs" / "guide.md").write_text("# Guide\n", encoding="utf-8")
    (root / "README.md").write_text("# Demo\n", encoding="utf-8")
    (root / "main.py").write_text("from src.model import encode\n", encoding="utf-8")
    (root / "notebooks").mkdir()
    (root / "notebooks" / "analysis.ipynb").write_text(
        json.dumps(NOTEBOOK, indent=1), encoding="utf-8"
    )
    return root


# --------------------------------------------------------------------------------------
# Classification
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("main.py", FileCategory.ENTRYPOINT),
        ("train.py", FileCategory.ENTRYPOINT),
        ("run_experiment.py", FileCategory.ENTRYPOINT),
        ("scripts/setup.sh", FileCategory.ENTRYPOINT),
        ("Makefile", FileCategory.ENTRYPOINT),
        ("config/exp.yaml", FileCategory.CONFIG),
        ("configs/exp.yml", FileCategory.CONFIG),
        ("pyproject.toml", FileCategory.CONFIG),
        ("package.json", FileCategory.CONFIG),
        ("results/metrics.csv", FileCategory.RESULT),
        ("logs/train.log", FileCategory.RESULT),
        ("outputs/run.jsonl", FileCategory.RESULT),
        ("data/table.csv", FileCategory.DATASET),
        ("datasets/corpus.jsonl", FileCategory.DATASET),
        ("src/my_dataset.py", FileCategory.DATASET),
        ("notebooks/analysis.ipynb", FileCategory.NOTEBOOK),
        ("tests/test_model.py", FileCategory.TEST),
        ("test_model.py", FileCategory.TEST),
        ("README.md", FileCategory.DOC),
        ("docs/guide.md", FileCategory.DOC),
        ("src/model.py", FileCategory.SOURCE),
        ("src/app.js", FileCategory.SOURCE),
        ("LICENSE", FileCategory.OTHER),
    ],
)
def test_classify_file(path: str, expected: FileCategory) -> None:
    """Every rule of the classification table behaves as documented."""
    assert classify_file(path) is expected


def test_classification_is_deterministic() -> None:
    """The classifier is a pure function of the path."""
    assert classify_file("src/model.py") == classify_file("src/model.py")
    assert classify_file("src\\model.py") is FileCategory.SOURCE


def test_detect_language_and_source_detection() -> None:
    """Language detection covers code and data files."""
    assert detect_language("src/model.py") == "python"
    assert detect_language("src/app.js") == "javascript"
    assert detect_language("src/Main.java") == "java"
    assert detect_language("config/exp.yaml") == "yaml"
    assert detect_language("mystery.zzz") == "unknown"
    assert is_source_file("src/model.py")
    assert not is_source_file("config/exp.yaml")
    assert not is_source_file("README.md")


# --------------------------------------------------------------------------------------
# Repository map
# --------------------------------------------------------------------------------------


def test_build_repo_map_inventory(repo: Path) -> None:
    """The map classifies the tree and counts the important artefacts."""
    repo_map = build_repo_map(repo)

    assert repo_map.category_of("src/model.py") is FileCategory.SOURCE
    assert repo_map.category_of("config/exp.yaml") is FileCategory.CONFIG
    assert repo_map.category_of("results/metrics.csv") is FileCategory.RESULT
    assert repo_map.category_of("notebooks/analysis.ipynb") is FileCategory.NOTEBOOK
    assert repo_map.category_of("tests/test_model.py") is FileCategory.TEST
    assert repo_map.category_of("docs/guide.md") is FileCategory.DOC
    assert repo_map.category_of("main.py") is FileCategory.ENTRYPOINT

    assert repo_map.configs == ["config/exp.json", "config/exp.toml", "config/exp.yaml"]
    assert "results/metrics.csv" in repo_map.result_files
    assert repo_map.notebooks == ["notebooks/analysis.ipynb"]
    assert repo_map.entrypoints == ["main.py"]

    assert repo_map.stats["file_count"] == len(repo_map.files)
    assert repo_map.stats["file_count"] > 0
    assert repo_map.stats["config_count"] == 3
    assert repo_map.stats["result_file_count"] >= 2
    assert repo_map.stats["symbol_count"] == len(repo_map.symbols)
    assert repo_map.stats["code_lines"] > 0

    assert repo_map.languages["python"] >= 2
    assert repo_map.languages["javascript"] == 1

    # Configuration keys are part of the symbol inventory: a hyper-parameter
    # that only appears in a YAML file must still be findable.
    config_keys = [symbol for symbol in repo_map.symbols if symbol.kind == "config_key"]
    assert {symbol.name for symbol in config_keys} >= {"batch_size", "seed", "width"}


def test_build_repo_map_is_deterministic(repo: Path) -> None:
    """Two builds of the same checkout produce the same map."""
    first = build_repo_map(repo)
    second = build_repo_map(repo)
    assert first.files == second.files
    assert first.stats == second.stats
    assert [s.model_dump() for s in first.symbols] == [s.model_dump() for s in second.symbols]


def test_build_repo_map_skips_vcs_and_venv_dirs(repo: Path) -> None:
    """Noise directories are never walked into."""
    (repo / ".git").mkdir()
    (repo / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (repo / "node_modules").mkdir()
    (repo / "node_modules" / "dep.js").write_text("const x = 1;\n", encoding="utf-8")
    (repo / "__pycache__").mkdir()
    (repo / "__pycache__" / "model.cpython-312.pyc").write_bytes(b"\x00")

    repo_map = build_repo_map(repo)
    assert ".git/config" not in repo_map.files
    assert "node_modules/dep.js" not in repo_map.files
    assert not any(path.startswith("__pycache__/") for path in repo_map.files)


def test_build_repo_map_notes_oversized_file(tmp_path: Path) -> None:
    """An oversized file is noted, not raised."""
    root = tmp_path / "big"
    root.mkdir()
    (root / "small.py").write_text("x = 1\n", encoding="utf-8")
    (root / "huge.py").write_text("# padding\n" * 500, encoding="utf-8")

    repo_map = build_repo_map(root, max_file_bytes=100)

    assert "huge.py" not in repo_map.files
    assert any("oversized" in note and "huge.py" in note for note in repo_map.notes)
    assert "small.py" in repo_map.files


def test_build_repo_map_on_missing_directory(tmp_path: Path) -> None:
    """A missing repository yields an empty map with a note."""
    repo_map = build_repo_map(tmp_path / "does-not-exist")
    assert repo_map.files == {}
    assert repo_map.notes


# --------------------------------------------------------------------------------------
# Symbols
# --------------------------------------------------------------------------------------


def test_extract_python_symbols() -> None:
    """Functions, classes, methods and module variables are found."""
    symbols = extract_symbols_from_source(PYTHON_SOURCE, "python", "src/model.py")
    by_name = {symbol.name: symbol for symbol in symbols}

    assert by_name["encode"].kind == "function"
    assert by_name["encode"].line == 10
    assert "batch_size" in by_name["encode"].signature
    assert by_name["encode"].docstring == "Encode a batch of text."

    assert by_name["Encoder"].kind == "class"
    assert by_name["Encoder"].line == 15
    assert by_name["Encoder"].parent is None

    assert by_name["forward"].kind == "method"
    assert by_name["forward"].parent == "Encoder"
    assert by_name["forward"].docstring == "Run one forward pass."

    assert by_name["BATCH_SIZE"].kind == "variable"
    assert by_name["BATCH_SIZE"].line == 6
    assert by_name["BATCH_SIZE"].parent is None
    assert "batch size" in by_name["BATCH_SIZE"].docstring.lower()


def test_extract_symbols_uses_the_python_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """The pure-Python fallback finds the same definitions as tree-sitter."""
    from paperaudit.repo import symbols as symbols_module

    monkeypatch.setattr(symbols_module, "_get_parser", lambda language: None)
    symbols = extract_symbols_from_source(PYTHON_SOURCE, "python", "src/model.py")
    by_name = {symbol.name: symbol for symbol in symbols}

    assert by_name["encode"].kind == "function"
    assert by_name["Encoder"].kind == "class"
    assert by_name["forward"].kind == "method"
    assert by_name["forward"].parent == "Encoder"
    assert by_name["BATCH_SIZE"].kind == "variable"


def test_extract_javascript_symbols() -> None:
    """JavaScript declarations are found as well."""
    symbols = extract_symbols_from_source(JAVASCRIPT_SOURCE, "javascript", "src/app.js")
    by_name = {symbol.name: symbol for symbol in symbols}

    assert by_name["batchSize"].kind == "variable"
    assert by_name["runTraining"].kind == "function"
    assert by_name["Trainer"].kind == "class"
    assert by_name["train"].kind == "method"
    assert by_name["train"].parent == "Trainer"


def test_extract_symbols_for_unknown_language_is_safe() -> None:
    """An unsupported language yields nothing instead of raising."""
    assert extract_symbols_from_source("???", "brainfuck", "a.bf") == []
    assert extract_symbols_from_source("def broken(", "python", "broken.py") == []


def test_extract_symbols_in_java_go_and_c() -> None:
    """The non-Python grammars are wired up as well."""
    java = extract_symbols_from_source(
        "public class Model {\n"
        "    private int batchSize = 32;\n"
        "    public int run(int x) { return x; }\n"
        "}\n",
        "java",
        "Model.java",
    )
    java_by_name = {symbol.name: symbol for symbol in java}
    assert java_by_name["Model"].kind == "class"
    assert java_by_name["run"].kind == "method"
    assert java_by_name["run"].parent == "Model"
    assert java_by_name["batchSize"].kind == "variable"

    go = extract_symbols_from_source(
        "package main\n"
        "const BatchSize = 32\n"
        "type Model struct { X int }\n"
        "func Run(a int) error { return nil }\n"
        "func (m *Model) Step() {}\n",
        "go",
        "main.go",
    )
    go_by_name = {symbol.name: symbol for symbol in go}
    assert go_by_name["Run"].kind == "function"
    assert go_by_name["Step"].kind == "method"
    assert go_by_name["Model"].kind == "class"
    assert go_by_name["BatchSize"].kind == "variable"

    c_source = extract_symbols_from_source(
        "int batch_size = 32;\nint add(int a, int b) { return a + b; }\nstruct Model { int x; };\n",
        "c",
        "model.c",
    )
    c_by_name = {symbol.name: symbol for symbol in c_source}
    assert c_by_name["add"].kind == "function"
    assert c_by_name["batch_size"].kind == "variable"
    assert c_by_name["Model"].kind == "class"


def test_missing_grammar_is_reported_as_a_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A language without a grammar is noted, not raised."""
    from paperaudit.repo import symbols as symbols_module

    monkeypatch.setattr(symbols_module, "_grammar_available", lambda language: False)
    root = tmp_path / "nogrammar"
    root.mkdir()
    (root / "a.py").write_text("def f():\n    return 1\n", encoding="utf-8")

    notes: list[str] = []
    symbols = extract_symbols(root, ["a.py"], notes=notes)

    assert [symbol.name for symbol in symbols] == ["f"]
    assert any("no tree-sitter grammar" in note for note in notes)


def test_extract_symbols_over_repository(repo: Path) -> None:
    """Symbols are collected for every supported file of a repository."""
    repo_map = build_repo_map(repo)
    symbols = extract_symbols(repo, repo_map.files)

    names = {symbol.name for symbol in symbols}
    assert {"encode", "Encoder", "forward", "batchSize", "runTraining"} <= names
    assert all(symbol.path in repo_map.files for symbol in symbols)


def test_supported_languages_cover_the_required_set() -> None:
    """The languages required by the plan are supported."""
    languages = set(SUPPORTED_LANGUAGES.values())
    assert {"python", "javascript", "typescript", "java", "go", "c", "cpp"} <= languages


# --------------------------------------------------------------------------------------
# Configuration keys
# --------------------------------------------------------------------------------------


def test_extract_config_keys_from_yaml(repo: Path) -> None:
    """YAML leaf keys are recorded with their line and container."""
    keys = extract_config_keys(repo, ["config/exp.yaml"])
    by_name = {key.name: key for key in keys}

    assert by_name["batch_size"].kind == "config_key"
    assert by_name["batch_size"].path == "config/exp.yaml"
    assert by_name["batch_size"].line == 2
    assert by_name["batch_size"].parent == "trainer"
    assert by_name["batch_size"].signature == "32"
    assert by_name["seed"].parent is None


def test_extract_config_keys_from_toml(repo: Path) -> None:
    """TOML leaf keys are recorded with their table as parent."""
    keys = extract_config_keys(repo, ["config/exp.toml"])
    by_name = {key.name: key for key in keys}

    assert by_name["width"].line == 2
    assert by_name["width"].parent == "model"
    assert by_name["lr"].parent == "optim"
    assert by_name["lr"].signature == "0.001"


def test_extract_config_keys_from_json(repo: Path) -> None:
    """JSON leaf keys are recorded with their dotted path."""
    keys = extract_config_keys(repo, ["config/exp.json"])
    by_name = {key.name: key for key in keys}

    assert by_name["batch_size"].line == 2
    assert by_name["batch_size"].parent == "trainer"
    assert by_name["seed"].parent is None


def test_extract_config_keys_from_mini_yaml_parser(monkeypatch: pytest.MonkeyPatch) -> None:
    """The hand-rolled YAML parser is used when PyYAML is missing."""
    import builtins

    from paperaudit.repo import symbols as symbols_module

    real_import = builtins.__import__

    def fake_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "yaml":
            raise ImportError("no yaml")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    keys = symbols_module._mini_yaml_keys(YAML_CONFIG)
    by_name = {key.name: key for key in keys}

    assert by_name["batch_size"].line == 2
    assert by_name["batch_size"].parent == "trainer"
    assert not by_name["seed"].parent


# --------------------------------------------------------------------------------------
# Alias index
# --------------------------------------------------------------------------------------


def test_normalize_strips_case_and_separators() -> None:
    """Normalisation collapses spelling variants."""
    assert normalize("batch_size") == "batchsize"
    assert normalize("batchSize") == "batchsize"
    assert normalize("BATCH SIZE") == "batchsize"
    assert normalize("BATCH-SIZE") == "batchsize"


def test_alias_index_resolves_spelling_variants(repo: Path) -> None:
    """``batch_size`` resolves to ``batchSize`` and ``BATCH_SIZE``."""
    repo_map = build_repo_map(repo)
    index = SymbolIndex.from_symbols(repo_map.symbols)

    found = {symbol.name for symbol in index.lookup("batch_size")}
    assert {"batchSize", "BATCH_SIZE"} <= found

    # Every spelling of the key reaches the same set of symbols.
    assert {s.name for s in index.lookup("batchsize")} == found
    assert {s.name for s in index.lookup("BATCH_SIZE")} == found
    assert index.lookup("definitely_absent") == []

    aliases = build_alias_index(repo_map.symbols)
    assert {s.name for s in aliases["batchsize"]} == found


def test_symbol_index_lookup_all_and_in_file(repo: Path) -> None:
    """``lookup_all`` merges several keys without duplicates."""
    repo_map = build_repo_map(repo)
    index = SymbolIndex.from_symbols(repo_map.symbols)

    names = [symbol.name for symbol in index.lookup_all(["encode", "batch_size"])]
    assert names.count("BATCH_SIZE") == 1
    assert "encode" in names

    assert {s.name for s in index.in_file("src/model.py")} >= {"encode", "Encoder"}


# --------------------------------------------------------------------------------------
# Callers and dynamic usage
# --------------------------------------------------------------------------------------


def test_find_callers(repo: Path) -> None:
    """The caller of a function is found."""
    repo_map = build_repo_map(repo)
    index = SymbolIndex.from_symbols(repo_map.symbols)
    encode = next(s for s in repo_map.symbols if s.name == "encode")

    callers = find_callers(encode, index, str(repo))
    assert any(caller.name == "forward" for caller in callers)


def test_has_dynamic_usage_detects_getattr(tmp_path: Path) -> None:
    """Reflection inside a function is detected."""
    root = tmp_path / "dyn"
    root.mkdir()
    (root / "plugin.py").write_text(
        "def resolve(module, name):\n"
        "    return getattr(module, name)\n"
        "\n"
        "def plain(value):\n"
        "    return value\n",
        encoding="utf-8",
    )
    symbols = extract_symbols(root, ["plugin.py"])
    by_name = {symbol.name: symbol for symbol in symbols}

    assert has_dynamic_usage(by_name["resolve"], str(root)) is True
    assert has_dynamic_usage(by_name["plain"], str(root)) is False


def test_has_dynamic_usage_detects_plugin_registration(tmp_path: Path) -> None:
    """A registry style decorator counts as dynamic usage."""
    root = tmp_path / "plug"
    root.mkdir()
    (root / "registry.py").write_text(
        "@register\ndef handler():\n    return 1\n",
        encoding="utf-8",
    )
    symbols = extract_symbols(root, ["registry.py"])
    handler = next(symbol for symbol in symbols if symbol.name == "handler")
    assert has_dynamic_usage(handler, str(root)) is True


# --------------------------------------------------------------------------------------
# Text index
# --------------------------------------------------------------------------------------


def test_text_index_search(repo: Path) -> None:
    """The text index finds the lines that mention a keyword."""
    repo_map = build_repo_map(repo)
    text_index = build_text_index(repo, repo_map.files)

    hits = text_index.search(["batch_size"], limit=10)
    assert hits
    assert any(hit.path == "src/model.py" for hit in hits)
    assert all(hit.score > 0 for hit in hits)

    assert text_index.search(["totally_absent_token"]) == []
    assert text_index.search([]) == []

    ranked = text_index.search(["encode", "encoder"], limit=10)
    assert ranked
    assert ranked[0].score >= ranked[-1].score


# --------------------------------------------------------------------------------------
# Numbers
# --------------------------------------------------------------------------------------


def test_number_pattern_matches_the_usual_shapes() -> None:
    """The numeric pattern covers integers, floats, percentages and exponents."""
    found = NUMBER_PATTERN.findall("acc=94.2%, n=42, e=1.5e-3, x=.5")
    assert "94.2%" in found
    assert "42" in found
    assert "1.5e-3" in found
    assert ".5" in found


def test_extract_numbers_from_csv(repo: Path) -> None:
    """CSV cells are reported with their column header as context."""
    candidates = extract_numbers(repo / "results" / "metrics.csv")

    values = {candidate.value for candidate in candidates}
    assert 0.942 in values
    assert 0.912 in values

    by_value = {candidate.value: candidate for candidate in candidates}
    assert by_value[0.942].origin == "result_file"
    assert "acc" in by_value[0.942].context
    assert by_value[0.942].line == 3


def test_extract_numbers_from_json(repo: Path) -> None:
    """JSON numbers are reported with their JSON path as context."""
    candidates = extract_numbers(repo / "results" / "metrics.json")

    by_value = {candidate.value: candidate for candidate in candidates}
    assert 0.942 in by_value
    assert by_value[0.942].origin == "result_file"
    assert "final.acc" in by_value[0.942].context
    assert by_value[0.942].line == 3


def test_extract_numbers_from_log_has_log_origin(repo: Path) -> None:
    """Log files are reported with the ``log`` origin."""
    candidates = extract_numbers(repo / "results" / "run.log")
    assert candidates
    assert all(candidate.origin == "log" for candidate in candidates)
    assert any(candidate.value == 0.942 for candidate in candidates)


def test_extract_config_numbers(repo: Path) -> None:
    """Config numbers and code defaults have distinct origins."""
    config_numbers = extract_config_numbers(repo / "config" / "exp.yaml")
    assert any(candidate.value == 32.0 for candidate in config_numbers)
    assert all(candidate.origin == "config" for candidate in config_numbers)

    code_numbers = extract_config_numbers(repo / "src" / "model.py")
    assert any(candidate.value == 32.0 for candidate in code_numbers)
    assert any(candidate.value == 0.001 for candidate in code_numbers)
    assert all(candidate.origin == "code_default" for candidate in code_numbers)


def test_find_result_files(repo: Path) -> None:
    """Result files are discovered by extension."""
    found = find_result_files(repo)
    assert "results/metrics.csv" in found
    assert "results/run.log" in found
    assert "results/metrics.json" in found
    assert found == sorted(found)
    assert ".csv" in RESULT_EXTENSIONS


# --------------------------------------------------------------------------------------
# Notebooks
# --------------------------------------------------------------------------------------


def test_index_notebook_ignores_outputs(repo: Path) -> None:
    """Notebook outputs (and their base64 images) are never read."""
    path = repo / "notebooks" / "analysis.ipynb"
    symbols = index_notebook(path)

    names = {symbol.name for symbol in symbols}
    assert "Results" in names
    assert "Accuracy" in names
    assert "compute" in names
    assert "Model" in names
    assert "Final accuracy: 0.942" in names

    blob = json.dumps([symbol.model_dump() for symbol in symbols])
    assert BASE64_IMAGE not in blob
    assert "iVBORw0KGgo" not in blob


def test_index_notebooks_reports_output_presence(repo: Path) -> None:
    """``has_outputs`` is a flag, not a payload."""
    indexes = index_notebooks(repo, ["notebooks/analysis.ipynb"])
    assert len(indexes) == 1

    notebook = indexes[0]
    assert notebook.path == "notebooks/analysis.ipynb"
    assert notebook.cell_count == 3
    assert notebook.code_cell_count == 2
    assert notebook.has_outputs is True
    assert notebook.headings == ["Results", "Accuracy"]
    assert BASE64_IMAGE not in json.dumps([s.model_dump() for s in notebook.symbols])


# --------------------------------------------------------------------------------------
# Cloning
# --------------------------------------------------------------------------------------


def test_clone_repo_uses_a_local_directory(tmp_path: Path) -> None:
    """A local directory is used in place and reported as local."""
    source = tmp_path / "local"
    source.mkdir()
    (source / "a.py").write_text("x = 1\n", encoding="utf-8")

    result = clone_repo(str(source), str(tmp_path / "dest"))

    assert result.ok is True
    assert result.is_local is True
    assert Path(result.path) == source
    assert result.error == ""
    assert result.commit == current_commit(source)
    assert not (tmp_path / "dest").exists()


def test_current_commit_of_a_non_git_directory(tmp_path: Path) -> None:
    """A directory that is not a checkout has no commit."""
    plain = tmp_path / "plain"
    plain.mkdir()
    assert current_commit(plain) == ""


def test_clone_repo_reports_failure_without_raising(tmp_path: Path) -> None:
    """A failing clone is reported, never raised."""
    result = clone_repo(str(tmp_path / "missing-repository"), str(tmp_path / "dest"))

    assert result.ok is False
    assert result.error
    assert result.is_local is False
