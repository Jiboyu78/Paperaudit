"""Line-accurate JSON scanning (private helper).

``json.loads`` discards source positions, but PaperAudit has to be able to
point at the *exact* line where a number was found — a number without a line
number cannot be cited as evidence.

This tiny recursive-descent scanner walks a JSON document and reports every
scalar leaf together with the line it starts on.  It is deliberately small
and dependency free; it never executes anything from the document.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["JsonLeaf", "scan_json_leaves"]


@dataclass(frozen=True, slots=True)
class JsonLeaf:
    """One scalar leaf of a JSON document.

    Attributes:
        path: Dotted path of the leaf (``"results.0.acc"``; ``""`` at the root).
        value: The raw source text of the scalar.
        line: 1-based line on which the scalar starts.
        is_number: ``True`` when the scalar is a JSON number.
    """

    path: str
    value: str
    line: int
    is_number: bool


_ESCAPES = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}

_NUMBER_CHARS = frozenset("0123456789+-.eE")


class _Scanner:
    """Mutable scanner state (one instance per document)."""

    __slots__ = ("leaves", "line", "pos", "text")

    def __init__(self, text: str, start_line: int = 1) -> None:
        self.text = text
        self.pos = 0
        self.line = start_line
        self.leaves: list[JsonLeaf] = []

    # -- low level -----------------------------------------------------------------
    def _bump(self) -> str:
        char = self.text[self.pos]
        self.pos += 1
        if char == "\n":
            self.line += 1
        return char

    def _peek(self) -> str:
        return self.text[self.pos] if self.pos < len(self.text) else ""

    def _error(self, message: str) -> ValueError:
        return ValueError(f"{message} at line {self.line}")

    def _skip_ws(self) -> None:
        while self.pos < len(self.text) and self.text[self.pos] in " \t\r\n":
            self._bump()

    # -- grammar -------------------------------------------------------------------
    def parse(self) -> list[JsonLeaf]:
        """Parse the whole document and return its leaves."""
        self._skip_ws()
        if self.pos >= len(self.text):
            raise self._error("empty document")
        self._parse_value("")
        self._skip_ws()
        if self.pos != len(self.text):
            raise self._error("trailing data")
        return self.leaves

    def _parse_value(self, path: str) -> None:
        self._skip_ws()
        if self.pos >= len(self.text):
            raise self._error("unexpected end of document")
        char = self.text[self.pos]
        if char == "{":
            self._parse_object(path)
        elif char == "[":
            self._parse_array(path)
        elif char == '"':
            self._parse_string(path)
        else:
            self._parse_literal(path)

    def _parse_object(self, path: str) -> None:
        self._bump()  # '{'
        self._skip_ws()
        if self._peek() == "}":
            self._bump()
            return
        while True:
            self._skip_ws()
            if self._peek() != '"':
                raise self._error("expected object key")
            key = self._read_string()
            self._skip_ws()
            if self._peek() != ":":
                raise self._error("expected ':'")
            self._bump()
            child_path = f"{path}.{key}" if path else key
            self._parse_value(child_path)
            self._skip_ws()
            char = self._peek()
            if char == ",":
                self._bump()
                continue
            if char == "}":
                self._bump()
                return
            raise self._error("expected ',' or '}'")

    def _parse_array(self, path: str) -> None:
        self._bump()  # '['
        self._skip_ws()
        if self._peek() == "]":
            self._bump()
            return
        index = 0
        while True:
            child_path = f"{path}[{index}]" if path else f"[{index}]"
            self._parse_value(child_path)
            index += 1
            self._skip_ws()
            char = self._peek()
            if char == ",":
                self._bump()
                continue
            if char == "]":
                self._bump()
                return
            raise self._error("expected ',' or ']'")

    def _parse_string(self, path: str) -> None:
        line = self.line
        raw = self._read_string()
        self.leaves.append(JsonLeaf(path=path, value=raw, line=line, is_number=False))

    def _parse_literal(self, path: str) -> None:
        line = self.line
        start = self.pos
        while self.pos < len(self.text) and self.text[self.pos] in _NUMBER_CHARS:
            self._bump()
        raw = self.text[start : self.pos]
        if raw in ("true", "false", "null"):
            self.leaves.append(JsonLeaf(path=path, value=raw, line=line, is_number=False))
            return
        if not raw:
            raise self._error("invalid value")
        try:
            float(raw)
        except ValueError as exc:
            raise self._error(f"invalid literal {raw!r}") from exc
        self.leaves.append(JsonLeaf(path=path, value=raw, line=line, is_number=True))

    def _read_string(self) -> str:
        """Consume a quoted string and return its decoded content."""
        self._bump()  # opening quote
        out: list[str] = []
        while True:
            if self.pos >= len(self.text):
                raise self._error("unterminated string")
            char = self._bump()
            if char == '"':
                return "".join(out)
            if char != "\\":
                out.append(char)
                continue
            if self.pos >= len(self.text):
                raise self._error("unterminated escape")
            esc = self._bump()
            if esc == "u":
                digits = ""
                for _ in range(4):
                    if self.pos >= len(self.text):
                        raise self._error("truncated unicode escape")
                    digits += self._bump()
                try:
                    out.append(chr(int(digits, 16)))
                except ValueError as exc:
                    raise self._error("invalid unicode escape") from exc
            else:
                out.append(_ESCAPES.get(esc, esc))


def scan_json_leaves(text: str, *, start_line: int = 1) -> list[JsonLeaf]:
    """Scan a JSON document and return every scalar leaf with its line.

    Args:
        text: The JSON source.
        start_line: 1-based line number of the first line of *text* (used when
            scanning a single line of a JSON-lines file).

    Returns:
        The leaves in document order.

    Raises:
        ValueError: When the document is not valid JSON.
    """
    return _Scanner(text, start_line=start_line).parse()
