"""Stage 2 — deterministic repository mapping.

This package turns a code repository into a machine-checkable inventory:
a :class:`~paperaudit.models.RepoMap`, a list of
:class:`~paperaudit.models.CodeSymbol`, an inverted symbol index, the numeric
values found in result files, and a navigation-only index of the notebooks.

Everything in here is **deterministic and offline**.  No language model is
involved, no network call is made during analysis, and every iteration order
that could otherwise depend on the filesystem is sorted explicitly.  That is
what makes the "does this symbol exist?" answers auditable: the same checkout
always produces the same map.
"""

from __future__ import annotations

from paperaudit.repo.cloner import CloneResult, clone_repo, current_commit
from paperaudit.repo.index import (
    SymbolIndex,
    TextHit,
    TextIndex,
    build_alias_index,
    build_text_index,
    find_callers,
    has_dynamic_usage,
    normalize,
)
from paperaudit.repo.mapper import (
    FILE_CATEGORY_RULES,
    build_repo_map,
    classify_file,
    detect_language,
    is_source_file,
)
from paperaudit.repo.notebooks import NotebookIndex, index_notebook, index_notebooks
from paperaudit.repo.results import (
    NUMBER_PATTERN,
    RESULT_EXTENSIONS,
    extract_config_numbers,
    extract_numbers,
    find_result_files,
)
from paperaudit.repo.symbols import (
    SUPPORTED_LANGUAGES,
    extract_config_keys,
    extract_symbols,
    extract_symbols_from_source,
)

__all__ = [
    "FILE_CATEGORY_RULES",
    "NUMBER_PATTERN",
    "RESULT_EXTENSIONS",
    "SUPPORTED_LANGUAGES",
    "CloneResult",
    "NotebookIndex",
    "SymbolIndex",
    "TextHit",
    "TextIndex",
    "build_alias_index",
    "build_repo_map",
    "build_text_index",
    "classify_file",
    "clone_repo",
    "current_commit",
    "detect_language",
    "extract_config_keys",
    "extract_config_numbers",
    "extract_numbers",
    "extract_symbols",
    "extract_symbols_from_source",
    "find_callers",
    "find_result_files",
    "has_dynamic_usage",
    "index_notebook",
    "index_notebooks",
    "is_source_file",
    "normalize",
]
