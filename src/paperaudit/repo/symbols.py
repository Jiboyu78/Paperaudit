"""Symbol extraction.

PaperAudit needs to answer "does the repository define *X*?" — and the answer
has to be reproducible on a machine with no network.  This module extracts
definitions with **tree-sitter** when the grammar is available locally, and
degrades to a deterministic pure-Python analysis when it is not:

* Python falls back to the standard library :mod:`ast` module.
* Other languages fall back to a conservative regular-expression scan.

A grammar that cannot be loaded is *never* an error: the file is skipped and
a note is recorded, so a repository in an exotic language still yields a
partial (and honest) map.

The same module also extracts **configuration keys** (YAML / TOML / JSON).
Config keys matter because a paper's hyper-parameter is frequently only
mentioned in ``config.yaml`` and nowhere else.
"""

from __future__ import annotations

import ast
import io
import os
import re
import tokenize
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from paperaudit.models import CodeSymbol, FileCategory

__all__ = [
    "SUPPORTED_LANGUAGES",
    "extract_config_keys",
    "extract_symbols",
    "extract_symbols_from_source",
]

#: File extension -> tree-sitter language name.
SUPPORTED_LANGUAGES: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".mts": "typescript",
    ".cts": "typescript",
    ".java": "java",
    ".go": "go",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".hxx": "cpp",
}

#: Aliases accepted by :func:`extract_symbols_from_source`.
LANGUAGE_ALIASES: dict[str, str] = {
    "py": "python",
    "python3": "python",
    "js": "javascript",
    "node": "javascript",
    "ts": "typescript",
    "golang": "go",
    "c++": "cpp",
    "cplusplus": "cpp",
}

#: Extensions whose content is configuration (parsed for config keys).
CONFIG_EXTENSIONS: frozenset[str] = frozenset({".yaml", ".yml", ".toml", ".json"})

_MAX_SIGNATURE_CHARS = 400
_MAX_DOCSTRING_CHARS = 2000


# --------------------------------------------------------------------------------------
# Language specifications
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _LangSpec:
    """How to read definitions out of one language's tree-sitter grammar.

    Attributes:
        functions: Node types that introduce a function.
        classes: Node types that introduce a class / type.
        methods: Node types that introduce a method.
        variables: Node types that introduce a module-level variable.
        scoped_variables: Node types that introduce a variable at any scope
            (class fields in Java / C++).
        wrappers: Node types that merely wrap a definition (``export_statement``).
        identifiers: Node types that may carry a name.
        name_fields: Field names searched for the definition name.
        comment_prefixes: Line prefixes that start a comment.
        declarator: ``True`` for C/C++, where the name lives in a declarator chain.
    """

    functions: frozenset[str] = frozenset()
    classes: frozenset[str] = frozenset()
    methods: frozenset[str] = frozenset()
    variables: frozenset[str] = frozenset()
    scoped_variables: frozenset[str] = frozenset()
    wrappers: frozenset[str] = frozenset()
    identifiers: frozenset[str] = frozenset({"identifier"})
    name_fields: tuple[str, ...] = ("name",)
    comment_prefixes: tuple[str, ...] = ("#",)
    declarator: bool = False


_C_LIKE_COMMENTS = ("//", "/*", "*")

_LANG_SPECS: dict[str, _LangSpec] = {
    "python": _LangSpec(
        functions=frozenset({"function_definition"}),
        classes=frozenset({"class_definition"}),
        variables=frozenset({"assignment"}),
        identifiers=frozenset({"identifier"}),
        name_fields=("name", "left"),
        comment_prefixes=("#",),
    ),
    "javascript": _LangSpec(
        functions=frozenset({"function_declaration", "generator_function_declaration"}),
        classes=frozenset({"class_declaration"}),
        methods=frozenset({"method_definition"}),
        variables=frozenset({"lexical_declaration", "variable_declaration"}),
        wrappers=frozenset({"export_statement"}),
        identifiers=frozenset({"identifier", "property_identifier", "type_identifier"}),
        comment_prefixes=_C_LIKE_COMMENTS,
    ),
    "java": _LangSpec(
        classes=frozenset(
            {
                "class_declaration",
                "interface_declaration",
                "enum_declaration",
                "record_declaration",
                "annotation_type_declaration",
            }
        ),
        methods=frozenset(
            {"method_declaration", "constructor_declaration", "compact_constructor_declaration"}
        ),
        scoped_variables=frozenset({"field_declaration"}),
        identifiers=frozenset({"identifier"}),
        comment_prefixes=_C_LIKE_COMMENTS,
    ),
    "go": _LangSpec(
        functions=frozenset({"function_declaration"}),
        methods=frozenset({"method_declaration"}),
        classes=frozenset({"type_spec"}),
        variables=frozenset({"const_spec", "var_spec"}),
        wrappers=frozenset({"type_declaration"}),
        identifiers=frozenset({"identifier", "type_identifier", "field_identifier"}),
        comment_prefixes=_C_LIKE_COMMENTS,
    ),
    "c": _LangSpec(
        functions=frozenset({"function_definition"}),
        classes=frozenset({"struct_specifier", "union_specifier", "enum_specifier"}),
        variables=frozenset({"declaration"}),
        identifiers=frozenset({"identifier", "field_identifier", "type_identifier"}),
        comment_prefixes=_C_LIKE_COMMENTS,
        declarator=True,
    ),
    "cpp": _LangSpec(
        functions=frozenset({"function_definition"}),
        classes=frozenset({"class_specifier", "struct_specifier", "union_specifier"}),
        variables=frozenset({"declaration"}),
        scoped_variables=frozenset({"field_declaration"}),
        identifiers=frozenset({"identifier", "field_identifier", "type_identifier"}),
        comment_prefixes=_C_LIKE_COMMENTS,
        declarator=True,
    ),
}
_LANG_SPECS["typescript"] = _LANG_SPECS["javascript"]
_LANG_SPECS["tsx"] = _LANG_SPECS["javascript"]


# --------------------------------------------------------------------------------------
# Tree-sitter plumbing
# --------------------------------------------------------------------------------------

_PARSER_CACHE: dict[str, Any] = {}
_UNAVAILABLE: set[str] = set()


def _allow_download() -> bool:
    """Return ``True`` when downloading a missing grammar is permitted."""
    return os.environ.get("PAPERAUDIT_ALLOW_GRAMMAR_DOWNLOAD", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _grammar_available(language: str) -> bool:
    """Return ``True`` when *language* can be loaded without network access."""
    try:
        from tree_sitter_language_pack import downloaded_languages
    except Exception:  # pragma: no cover - the package is a hard dependency
        return False
    try:
        available = set(downloaded_languages())
    except Exception:  # pragma: no cover - defensive
        return False
    return language in available


def _get_parser(language: str) -> Any | None:
    """Return a tree-sitter parser for *language*, or ``None``.

    The grammar is only loaded when it is already present in the local cache,
    which keeps this module strictly offline.  Setting
    ``PAPERAUDIT_ALLOW_GRAMMAR_DOWNLOAD=1`` opts into fetching a missing
    grammar once.
    """
    if language in _PARSER_CACHE:
        return _PARSER_CACHE[language]
    if language in _UNAVAILABLE:
        return None
    if not _grammar_available(language) and not _allow_download():
        _UNAVAILABLE.add(language)
        return None
    try:
        from tree_sitter_language_pack import get_parser
    except Exception:  # pragma: no cover - defensive
        _UNAVAILABLE.add(language)
        return None
    try:
        parser = get_parser(language)
    except Exception:
        _UNAVAILABLE.add(language)
        return None
    _PARSER_CACHE[language] = parser
    return parser


def _normalize_language(language: str) -> str:
    """Map a language name or alias to its canonical name."""
    lowered = language.strip().lower()
    lowered = LANGUAGE_ALIASES.get(lowered, lowered)
    if lowered in ("ts", "typescript"):
        return "typescript"
    if lowered == "tsx":
        return "tsx"
    return lowered


def _text(node: Any) -> str:
    """Return the source text of a tree-sitter node."""
    raw = node.text
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", "replace")
    return str(raw)


# --------------------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------------------


def _collapse(text: str) -> str:
    """Collapse whitespace runs into single spaces and strip the result."""
    return re.sub(r"\s+", " ", text).strip()


def _leading_comment(lines: list[str], start_line: int, prefixes: tuple[str, ...]) -> str:
    """Return the contiguous comment block directly above *start_line*.

    Args:
        lines: The source split into lines.
        start_line: 1-based line of the definition.
        prefixes: Comment prefixes of the language.

    Returns:
        The comment text (prefixes removed), or ``""`` when there is none.
    """
    collected: list[str] = []
    index = start_line - 2  # 0-based index of the line above the definition
    while index >= 0:
        stripped = lines[index].strip()
        if not stripped:
            break
        if not stripped.startswith(prefixes):
            break
        text = stripped
        for prefix in prefixes:
            if text.startswith(prefix):
                text = text[len(prefix) :]
                break
        text = text.strip().rstrip("*/").strip()
        collected.append(text)
        index -= 1
    collected.reverse()
    return _collapse(" ".join(collected))[:_MAX_DOCSTRING_CHARS]


def _resolve_declarator(node: Any) -> str:
    """Resolve a C/C++ declarator chain down to the declared name."""
    seen = 0
    current = node
    while current is not None and seen < 16:
        seen += 1
        kind = current.type
        if kind in ("identifier", "field_identifier", "type_identifier", "operator_name"):
            return _text(current)
        if kind in (
            "init_declarator",
            "pointer_declarator",
            "reference_declarator",
            "array_declarator",
            "parenthesized_declarator",
            "function_declarator",
            "qualified_identifier",
        ):
            current = current.child_by_field_name("declarator")
            continue
        for child in current.named_children:
            if child.type in ("identifier", "field_identifier", "type_identifier"):
                return _text(child)
        return ""
    return ""


def _is_function_declarator(node: Any) -> bool:
    """Return ``True`` when *node* is a C/C++ function declarator."""
    current = node
    seen = 0
    while current is not None and seen < 16:
        seen += 1
        if current.type == "function_declarator":
            return True
        if current.type in (
            "init_declarator",
            "pointer_declarator",
            "reference_declarator",
            "parenthesized_declarator",
        ):
            current = current.child_by_field_name("declarator")
            continue
        return False
    return False


def _resolve_name(node: Any, spec: _LangSpec) -> str:
    """Return the declared name of *node* ("" when it has none)."""
    for field in spec.name_fields:
        child = node.child_by_field_name(field)
        if child is not None:
            text = _text(child).strip()
            if text:
                return text
    if spec.declarator:
        declarator = node.child_by_field_name("declarator")
        if declarator is not None:
            resolved = _resolve_declarator(declarator)
            if resolved:
                return resolved
    for child in node.named_children:
        if child.type in spec.identifiers:
            return _text(child).strip()
        for field in spec.name_fields:
            sub = child.child_by_field_name(field)
            if sub is not None:
                text = _text(sub).strip()
                if text:
                    return text
    return ""


def _signature(node: Any, source: bytes, spec: _LangSpec) -> str:
    """Return the declaration header of *node* (without the body)."""
    body = node.child_by_field_name("body")
    end = body.start_byte if body is not None else node.end_byte
    raw = source[node.start_byte : end]
    text = _collapse(raw.decode("utf-8", "replace"))
    if text.endswith(":"):
        text = text[:-1].rstrip()
    if len(text) > _MAX_SIGNATURE_CHARS:
        text = text[:_MAX_SIGNATURE_CHARS].rstrip()
    return text


def _python_docstring(node: Any) -> str:
    """Return the docstring of a Python definition node ("" when absent)."""
    body = node.child_by_field_name("body")
    if body is None:
        return ""
    children = body.named_children
    if not children:
        return ""
    first = children[0]
    if first.type == "expression_statement":
        inner = [c for c in first.named_children if c.type == "string"]
        first = inner[0] if inner else None
        if first is None:
            return ""
    if first.type != "string":
        return ""
    for child in first.named_children:
        if child.type == "string_content":
            return _collapse(_text(child))[:_MAX_DOCSTRING_CHARS]
    text = _text(first)
    return _collapse(text.strip("\"'"))[:_MAX_DOCSTRING_CHARS]


# --------------------------------------------------------------------------------------
# Tree-sitter extraction
# --------------------------------------------------------------------------------------


def _unwrap(node: Any, spec: _LangSpec) -> Any:
    """Unwrap wrapper nodes (``export_statement``) to the wrapped definition."""
    current = node
    for _ in range(8):
        if current.type not in spec.wrappers:
            return current
        inner = current.child_by_field_name("declaration")
        if inner is None:
            candidates = [
                child
                for child in current.named_children
                if child.type in spec.functions
                or child.type in spec.classes
                or child.type in spec.methods
                or child.type in spec.variables
                or child.type in spec.scoped_variables
            ]
            inner = candidates[0] if candidates else None
        if inner is None:
            return current
        current = inner
    return current


def _extract_with_tree_sitter(source: str, language: str, path: str) -> list[CodeSymbol]:
    """Extract symbols from *source* using the tree-sitter grammar of *language*."""
    parser = _get_parser(language)
    if parser is None:
        return []
    spec = _LANG_SPECS[language]
    data = source.encode("utf-8", "replace")
    tree = parser.parse(data)
    root = tree.root_node
    lines = source.splitlines()

    symbols: list[CodeSymbol] = []
    # Each stack item is (node, scope chain, parent node type).
    stack: list[tuple[Any, tuple[tuple[str, str], ...], str]] = [(root, (), "")]

    while stack:
        node, scope, parent_type = stack.pop()
        target = _unwrap(node, spec)
        if target is not node:
            stack.append((target, scope, parent_type))
            continue

        kind = _definition_kind(target, spec, scope, parent_type)
        name = ""
        if kind is not None:
            name = _resolve_name(target, spec)
            if not name:
                kind = None

        if kind is not None:
            start_line = target.start_point[0] + 1
            end_line = target.end_point[0] + 1
            parent = scope[-1][1] if scope else None
            docstring = _leading_comment(lines, start_line, spec.comment_prefixes)
            if not docstring and language == "python":
                docstring = _python_docstring(target)
            symbols.append(
                CodeSymbol(
                    name=name,
                    kind=kind,
                    path=path,
                    line=start_line,
                    end_line=end_line,
                    parent=parent,
                    docstring=docstring,
                    signature=_signature(target, data, spec),
                )
            )
            if kind in ("class", "function", "method"):
                scope = (*scope, (kind, name))

        for child in reversed(target.named_children):
            stack.append((child, scope, target.type))

    return symbols


def _definition_kind(
    node: Any, spec: _LangSpec, scope: tuple[tuple[str, str], ...], parent_type: str
) -> str | None:
    """Classify *node* as a definition (or ``None`` when it is not one)."""
    kind = node.type
    if kind in spec.classes:
        return "class"
    if kind in spec.methods:
        return "method"
    if kind in spec.functions:
        return "method" if scope and scope[-1][0] == "class" else "function"
    if kind in spec.scoped_variables:
        return "variable"
    if kind in spec.variables:
        if spec.declarator:
            declarator = node.child_by_field_name("declarator")
            if declarator is not None and _is_function_declarator(declarator):
                return "function"
        if scope:
            return None
        return "variable"
    return None


# --------------------------------------------------------------------------------------
# Python fallback (standard library ``ast``)
# --------------------------------------------------------------------------------------


def _python_header(source: str) -> dict[tuple[int, int], tuple[int, int]]:
    """Map ``(line, col)`` of a ``def``/``class`` keyword to its header end.

    The header end is the position of the ``:`` that terminates the signature,
    found with :mod:`tokenize` so that multi-line signatures work.
    """
    headers: dict[tuple[int, int], tuple[int, int]] = {}
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return headers
    depth = 0
    pending: list[tuple[int, int]] = []
    for token in tokens:
        if token.type == tokenize.OP:
            if token.string in "([{":
                depth += 1
            elif token.string in ")]}":
                depth -= 1
            elif token.string in ("def", "class") and depth == 0:
                pending.append((token.start[0], token.start[1]))
            elif token.string == ":" and depth == 0 and pending:
                key = pending.pop()
                headers[key] = token.end
        elif token.type == tokenize.NL:
            pending.clear()
    return headers


def _python_signature(
    source: str, node: ast.AST, headers: dict[tuple[int, int], tuple[int, int]]
) -> str:
    """Return the ``def``/``class`` header of a Python definition."""
    lineno = getattr(node, "lineno", 0)
    col = getattr(node, "col_offset", 0)
    end = headers.get((lineno, col))
    lines = source.splitlines()
    if end is None:
        return ""
    end_row, end_col = end
    if end_row - 1 >= len(lines):
        return ""
    if end_row == lineno:
        text = lines[lineno - 1][col:end_col]
    else:
        chunk = [lines[lineno - 1][col:]]
        chunk.extend(lines[lineno : end_row - 1])
        chunk.append(lines[end_row - 1][:end_col])
        text = " ".join(part.strip() for part in chunk)
    text = _collapse(text)
    if len(text) > _MAX_SIGNATURE_CHARS:
        text = text[:_MAX_SIGNATURE_CHARS].rstrip()
    return text


def _extract_python_with_ast(source: str, path: str) -> list[CodeSymbol]:
    """Extract symbols from Python source using the standard library."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    lines = source.splitlines()
    headers = _python_header(source)
    symbols: list[CodeSymbol] = []

    def visit(node: ast.AST, scope: tuple[tuple[str, str], ...]) -> None:
        for child in ast.iter_child_nodes(node):
            kind: str | None = None
            name = ""
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                kind = "method" if scope and scope[-1][0] == "class" else "function"
                name = child.name
            elif isinstance(child, ast.ClassDef):
                kind = "class"
                name = child.name
            elif isinstance(child, (ast.Assign, ast.AnnAssign)) and not scope:
                kind = "variable"
                name = _python_assignment_name(child)
            if kind is not None and name:
                start_line = getattr(child, "lineno", 0)
                end_line = getattr(child, "end_lineno", start_line) or start_line
                docstring = _leading_comment(lines, start_line, ("#",))
                if not docstring and isinstance(
                    child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                ):
                    docstring = _collapse(ast.get_docstring(child) or "")[:_MAX_DOCSTRING_CHARS]
                symbols.append(
                    CodeSymbol(
                        name=name,
                        kind=kind,
                        path=path,
                        line=start_line,
                        end_line=end_line,
                        parent=scope[-1][1] if scope else None,
                        docstring=docstring,
                        signature=_python_signature(source, child, headers),
                    )
                )
                if kind in ("class", "function", "method"):
                    visit(child, (*scope, (kind, name)))
                    continue
            visit(child, scope)

    visit(tree, ())
    return symbols


def _python_assignment_name(node: ast.Assign | ast.AnnAssign) -> str:
    """Return the name assigned by a Python assignment statement."""
    targets: list[ast.expr]
    if isinstance(node, ast.Assign):
        targets = list(node.targets)
    else:
        targets = [node.target]
    for target in targets:
        if isinstance(target, ast.Name):
            return target.id
    return ""


# --------------------------------------------------------------------------------------
# Regular-expression fallback (non-Python languages)
# --------------------------------------------------------------------------------------

_FALLBACK_PATTERNS: dict[str, tuple[tuple[str, str], ...]] = {
    "javascript": (
        (r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*(\w+)", "function"),
        (r"^\s*(?:export\s+)?(?:default\s+)?class\s+(\w+)", "class"),
        (r"^\s*(?:export\s+)?(?:const|let|var)\s+(\w+)\s*[:=]", "variable"),
    ),
    "typescript": (
        (r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*(\w+)", "function"),
        (r"^\s*(?:export\s+)?(?:default\s+)?class\s+(\w+)", "class"),
        (r"^\s*(?:export\s+)?(?:const|let|var)\s+(\w+)\s*[:=]", "variable"),
    ),
    "java": (
        (
            r"^\s*(?:public\s+|private\s+|protected\s+|static\s+|final\s+|abstract\s+)*"
            r"(?:class|interface|enum|record)\s+(\w+)",
            "class",
        ),
        (
            r"^\s*(?:public\s+|private\s+|protected\s+|static\s+|final\s+|synchronized\s+)*"
            r"[\w<>\[\],.?\s]+\s+(\w+)\s*\([^;]*\)\s*\{",
            "method",
        ),
    ),
    "go": (
        (r"^\s*func\s+\([^)]*\)\s*(\w+)", "method"),
        (r"^\s*func\s+(\w+)", "function"),
        (r"^\s*type\s+(\w+)", "class"),
        (r"^\s*(?:const|var)\s+(\w+)", "variable"),
    ),
    "c": (
        (r"^\s*(?:[A-Za-z_][\w\s*]*?)\s+\**(\w+)\s*\([^;]*\)\s*\{", "function"),
        (r"^\s*(?:struct|union|enum)\s+(\w+)", "class"),
    ),
}
_FALLBACK_PATTERNS["tsx"] = _FALLBACK_PATTERNS["javascript"]
_FALLBACK_PATTERNS["cpp"] = (
    (r"^\s*(?:class|struct)\s+(\w+)", "class"),
    (r"^\s*(?:[A-Za-z_][\w\s*:<>,]*?)\s+\**(\w+)\s*\([^;]*\)\s*\{", "function"),
)


def _extract_with_regex(source: str, language: str, path: str) -> list[CodeSymbol]:
    """Extract symbols with a conservative regular-expression scan."""
    patterns = _FALLBACK_PATTERNS.get(language, ())
    if not patterns:
        return []
    lines = source.splitlines()
    symbols: list[CodeSymbol] = []
    class_stack: list[tuple[int, str]] = []
    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", "//")):
            continue
        for pattern, kind in patterns:
            match = re.match(pattern, line)
            if match is None:
                continue
            name = match.group(1)
            if not name:
                continue
            parent = class_stack[-1][1] if class_stack else None
            if kind == "method" and parent is None:
                kind = "function"
            symbols.append(
                CodeSymbol(
                    name=name,
                    kind=kind,
                    path=path,
                    line=index + 1,
                    end_line=index + 1,
                    parent=parent,
                    docstring=_leading_comment(lines, index + 1, ("#", "//", "*")),
                    signature=_collapse(stripped)[:_MAX_SIGNATURE_CHARS],
                )
            )
            if kind == "class":
                class_stack.append((index + 1, name))
            break
    return symbols


# --------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------


def extract_symbols_from_source(source: str, language: str, path: str) -> list[CodeSymbol]:
    """Extract the definitions found in *source*.

    Args:
        source: The file content.
        language: The language name (``"python"``, ``"javascript"``, ...) or an
            alias thereof.
        path: The repository-relative path, recorded on every symbol.

    Returns:
        The symbols found, ordered by position in the file.  An unreadable
        language yields an empty list rather than an exception.
    """
    canonical = _normalize_language(language)
    if canonical not in _LANG_SPECS:
        return []
    try:
        symbols = _extract_with_tree_sitter(source, canonical, path)
    except Exception:
        symbols = []
    if symbols:
        return symbols
    try:
        if canonical == "python":
            return _extract_python_with_ast(source, path)
        return _extract_with_regex(source, canonical, path)
    except Exception:
        return []


def _normalise_file_list(files: dict[str, FileCategory] | list[str]) -> list[str]:
    """Return the sorted list of repository-relative paths in *files*."""
    if isinstance(files, dict):
        return sorted(files)
    return sorted(files)


def extract_symbols(
    repo_path: str | Path,
    files: dict[str, FileCategory] | list[str],
    *,
    max_files: int = 20_000,
    max_file_bytes: int = 4_000_000,
    notes: list[str] | None = None,
) -> list[CodeSymbol]:
    """Extract the symbols of every supported source file in a repository.

    Args:
        repo_path: Root of the checkout.
        files: Either a mapping of path -> category or a plain list of paths.
        max_files: Maximum number of files to read.
        max_file_bytes: Files larger than this are skipped.
        notes: Optional list that receives non-fatal problems.

    Returns:
        All symbols found, sorted by ``(path, line, name)``.
    """
    root = Path(repo_path).expanduser()
    problems = notes if notes is not None else []
    symbols: list[CodeSymbol] = []
    candidates = _normalise_file_list(files)
    if len(candidates) > max_files:
        problems.append(f"symbol extraction limited to the first {max_files} files")
        candidates = candidates[:max_files]

    degraded: set[str] = set()
    for rel in candidates:
        language = SUPPORTED_LANGUAGES.get(Path(rel).suffix.lower())
        if language is None:
            continue
        full = root / rel
        try:
            size = full.stat().st_size
        except OSError as exc:
            problems.append(f"could not stat {rel}: {exc}")
            continue
        if size > max_file_bytes:
            problems.append(f"oversized file skipped for symbols: {rel} ({size} bytes)")
            continue
        try:
            source = full.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            problems.append(f"could not read {rel}: {exc}")
            continue
        if not _grammar_available(language) and not _allow_download():
            degraded.add(language)
        found = extract_symbols_from_source(source, language, rel)
        if not found:
            problems.append(f"no symbols extracted from {rel}")
        symbols.extend(found)

    for language in sorted(degraded):
        problems.append(
            f"no tree-sitter grammar available offline for {language}; "
            "the built-in fallback was used instead"
        )

    symbols.sort(key=lambda item: (item.path, item.line, item.name, item.kind))
    return symbols


# --------------------------------------------------------------------------------------
# Configuration keys
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _ConfigKey:
    """One configuration key found in a configuration file."""

    parent: str
    name: str
    line: int
    value: str


def _yaml_keys(text: str) -> list[_ConfigKey]:
    """Return the leaf keys of a YAML document."""
    try:
        import yaml
    except Exception:
        return _mini_yaml_keys(text)
    try:
        root = yaml.compose(text)
    except Exception:
        return []
    if root is None:
        return []
    keys: list[_ConfigKey] = []
    _walk_yaml(root, (), keys)
    return keys


def _walk_yaml(node: Any, path: tuple[str, ...], out: list[_ConfigKey]) -> None:
    """Walk a composed YAML node tree and collect its leaf keys."""
    import yaml

    if isinstance(node, yaml.MappingNode):
        for key_node, value_node in node.value:
            key = str(key_node.value)
            line = key_node.start_mark.line + 1
            if isinstance(value_node, yaml.ScalarNode):
                out.append(
                    _ConfigKey(
                        parent=".".join(path),
                        name=key,
                        line=line,
                        value=str(value_node.value),
                    )
                )
            elif isinstance(value_node, yaml.MappingNode):
                _walk_yaml(value_node, (*path, key), out)
            elif isinstance(value_node, yaml.SequenceNode):
                for item in value_node.value:
                    if isinstance(item, yaml.MappingNode):
                        _walk_yaml(item, (*path, key), out)
    elif isinstance(node, yaml.SequenceNode):
        for item in node.value:
            if isinstance(item, yaml.MappingNode):
                _walk_yaml(item, path, out)


def _mini_yaml_keys(text: str) -> list[_ConfigKey]:
    """Return the leaf keys of a YAML document using a tiny hand-rolled parser."""
    keys: list[_ConfigKey] = []
    stack: list[tuple[int, str]] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.split(" #", 1)[0].rstrip()
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("- "):
            continue
        match = re.match(r"^([A-Za-z0-9_.\-]+)\s*:\s*(.*)$", stripped)
        if match is None:
            continue
        key = match.group(1)
        value = match.group(2).strip()
        indent = len(line) - len(line.lstrip())
        while stack and stack[-1][0] >= indent:
            stack.pop()
        parent = ".".join(item[1] for item in stack)
        if value == "":
            stack.append((indent, key))
        else:
            keys.append(_ConfigKey(parent=parent, name=key, line=lineno, value=value))
    return keys


def _toml_keys(text: str) -> list[_ConfigKey]:
    """Return the leaf keys of a TOML document."""
    keys: list[_ConfigKey] = []
    path: list[str] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            header = line.strip("[]").strip()
            path = [part.strip().strip("\"'") for part in header.split(".")]
            continue
        match = re.match(r"^([A-Za-z0-9_\-.\"']+)\s*=\s*(.*)$", line)
        if match is None:
            continue
        key = match.group(1).strip("\"'")
        value = match.group(2)
        value = re.sub(r"\s+#.*$", "", value).strip()
        if not value:
            continue
        keys.append(_ConfigKey(parent=".".join(path), name=key, line=lineno, value=value))
    return keys


def _json_keys(text: str) -> list[_ConfigKey]:
    """Return the leaf keys of a JSON document."""
    from paperaudit.repo._jsonpos import scan_json_leaves

    try:
        leaves = scan_json_leaves(text)
    except ValueError:
        return []
    keys: list[_ConfigKey] = []
    for leaf in leaves:
        if not leaf.path:
            continue
        index = leaf.path.rfind(".")
        if index == -1:
            parent, name = "", leaf.path
        else:
            parent, name = leaf.path[:index], leaf.path[index + 1 :]
        keys.append(_ConfigKey(parent=parent, name=name, line=leaf.line, value=leaf.value))
    return keys


def extract_config_keys(
    repo_path: str | Path,
    files: dict[str, FileCategory] | list[str],
    *,
    max_file_bytes: int = 4_000_000,
    notes: list[str] | None = None,
) -> list[CodeSymbol]:
    """Extract the configuration keys of every configuration file.

    Args:
        repo_path: Root of the checkout.
        files: Either a mapping of path -> category or a plain list of paths.
        max_file_bytes: Files larger than this are skipped.
        notes: Optional list that receives non-fatal problems.

    Returns:
        One ``config_key`` symbol per leaf key, sorted by
        ``(path, line, name)``.  The dotted path of the containing table is
        stored in ``parent``; the raw value is stored in ``signature``.
    """
    root = Path(repo_path).expanduser()
    problems = notes if notes is not None else []
    symbols: list[CodeSymbol] = []

    for rel in _normalise_file_list(files):
        extension = Path(rel).suffix.lower()
        if extension not in CONFIG_EXTENSIONS:
            continue
        full = root / rel
        try:
            size = full.stat().st_size
        except OSError as exc:
            problems.append(f"could not stat {rel}: {exc}")
            continue
        if size > max_file_bytes:
            problems.append(f"oversized config skipped: {rel} ({size} bytes)")
            continue
        try:
            text = full.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            problems.append(f"could not read {rel}: {exc}")
            continue

        if extension in (".yaml", ".yml"):
            keys = _yaml_keys(text)
        elif extension == ".toml":
            keys = _toml_keys(text)
            try:
                import tomllib

                tomllib.loads(text)
            except Exception as exc:
                problems.append(f"could not parse TOML config {rel}: {exc}")
                continue
        else:
            keys = _json_keys(text)

        for key in keys:
            symbols.append(
                CodeSymbol(
                    name=key.name,
                    kind="config_key",
                    path=rel,
                    line=key.line,
                    end_line=key.line,
                    parent=key.parent or None,
                    docstring="",
                    signature=key.value[:_MAX_SIGNATURE_CHARS],
                )
            )

    symbols.sort(key=lambda item: (item.path, item.line, item.name))
    return symbols
