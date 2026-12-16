"""Shared span-tracked lexer for C, C++, Rust, and JavaScript frontends."""

from __future__ import annotations

from dataclasses import dataclass

from ir.errors import LexError, SourceSpan


@dataclass(frozen=True)
class Token:
    kind: str  # IDENT, INT, FLOAT, STR, CHAR, OP, PUNCT, EOF
    value: str
    span: SourceSpan


class Lexer:
    """Configurable C-family / JS / Rust tokenizer with line/col spans."""

    def __init__(
        self,
        source: str,
        filename: str = "<input>",
        *,
        hash_comments: bool = False,
        rust_raw_strings: bool = False,
        single_quote_strings: bool = False,
        triple_ops: tuple[str, ...] = ("===", "!=="),
        double_ops: tuple[str, ...] = (
            "==", "!=", "<=", ">=", "&&", "||", "->", "=>", "..=", "..", "::",
            "+=", "-=", "*=", "/=", "%=", "++", "--", "<<", ">>",
        ),
    ) -> None:
        self.src = source
        self.filename = filename
        self.hash_comments = hash_comments
        self.rust_raw_strings = rust_raw_strings
        self.single_quote_strings = single_quote_strings
        self.triple_ops = triple_ops
        self.double_ops = double_ops
        self.pos = 0
        self.line = 1
        self.col = 1

    def _span(self) -> SourceSpan:
        return SourceSpan(self.line, self.col, self.filename)

    def _peek(self, offset: int = 0) -> str:
        idx = self.pos + offset
        return self.src[idx] if idx < len(self.src) else ""

    def _advance(self, n: int = 1) -> str:
        chunk = self.src[self.pos : self.pos + n]
        for ch in chunk:
            if ch == "\n":
                self.line += 1
                self.col = 1
            else:
                self.col += 1
        self.pos += n
        return chunk

    def tokenize(self) -> list[Token]:
        tokens: list[Token] = []
        n = len(self.src)
        while self.pos < n:
            ch = self._peek()
            if ch in " \t\r\n":
                self._advance()
                continue
            # Line comments
            if ch == "/" and self._peek(1) == "/":
                while self.pos < n and self._peek() != "\n":
                    self._advance()
                continue
            # Block comments (supports nesting for Rust if needed; safe non-nested works too)
            if ch == "/" and self._peek(1) == "*":
                sp = self._span()
                self._advance(2)
                while self.pos < n and not (self._peek() == "*" and self._peek(1) == "/"):
                    self._advance()
                if self.pos >= n:
                    raise LexError("Unterminated block comment", sp)
                self._advance(2)
                continue
            if self.hash_comments and ch == "#":
                while self.pos < n and self._peek() != "\n":
                    self._advance()
                continue

            sp = self._span()

            # Strings
            if ch == '"' or (self.single_quote_strings and ch == "'"):
                tokens.append(self._lex_string(ch, sp))
                continue

            # Char literal (C / C++ / Rust)
            if not self.single_quote_strings and ch == "'":
                tokens.append(self._lex_char_or_lifetime(sp))
                continue

            # Numbers
            if ch.isdigit():
                tokens.append(self._lex_number(sp))
                continue

            # Identifiers
            if ch.isalpha() or ch == "_":
                buf = []
                while self.pos < n and (self._peek().isalnum() or self._peek() == "_"):
                    buf.append(self._advance())
                tokens.append(Token("IDENT", "".join(buf), sp))
                continue

            # Multi-char operators
            matched = False
            for op in self.triple_ops:
                if self.src.startswith(op, self.pos):
                    self._advance(len(op))
                    tokens.append(Token("OP", op, sp))
                    matched = True
                    break
            if matched:
                continue
            for op in self.double_ops:
                if self.src.startswith(op, self.pos):
                    self._advance(len(op))
                    tokens.append(Token("OP", op, sp))
                    matched = True
                    break
            if matched:
                continue

            # Single-char punctuators / operators
            if ch in "(){}[],;:.?@#":
                self._advance()
                tokens.append(Token("PUNCT", ch, sp))
                continue
            if ch in "+-*/%<>=!&|^~":
                self._advance()
                tokens.append(Token("OP", ch, sp))
                continue

            raise LexError(f"Unexpected character {ch!r}", sp)

        tokens.append(Token("EOF", "", self._span()))
        return tokens

    def _lex_string(self, quote: str, sp: SourceSpan) -> Token:
        self._advance()  # opening quote
        chars: list[str] = []
        n = len(self.src)
        while self.pos < n:
            c = self._peek()
            if c == quote:
                self._advance()
                return Token("STR", "".join(chars), sp)
            if c == "\\":
                self._advance()
                if self.pos >= n:
                    raise LexError("Unterminated escape in string literal", sp)
                esc = self._advance()
                esc_map = {"n": "\n", "r": "\r", "t": "\t", "\\": "\\", '"': '"', "'": "'", "0": "\0"}
                if esc in esc_map:
                    chars.append(esc_map[esc])
                elif esc == "x":
                    hx = self._advance(2)
                    chars.append(chr(int(hx, 16)))
                elif esc == "u":
                    if self._peek() == "{":
                        self._advance()
                        hx = []
                        while self.pos < n and self._peek() != "}":
                            hx.append(self._advance())
                        self._advance()
                        chars.append(chr(int("".join(hx), 16)))
                    else:
                        hx = self._advance(4)
                        chars.append(chr(int(hx, 16)))
                else:
                    chars.append(esc)
            else:
                chars.append(self._advance())
        raise LexError("Unterminated string literal", sp)

    def _lex_char_or_lifetime(self, sp: SourceSpan) -> Token:
        self._advance()  # '
        if self._peek() == "\\":
            self._advance()
            esc = self._advance()
            esc_map = {"n": "\n", "r": "\r", "t": "\t", "\\": "\\", "'": "'", "0": "\0"}
            ch = esc_map.get(esc, esc)
            if self._peek() == "'":
                self._advance()
            return Token("CHAR", ch, sp)
        ch = self._advance()
        if self._peek() == "'":
            self._advance()
            return Token("CHAR", ch, sp)
        raise LexError("Unsupported lifetime or unterminated char literal", sp)

    def _lex_number(self, sp: SourceSpan) -> Token:
        n = len(self.src)
        buf: list[str] = []
        is_float = False
        while self.pos < n and (self._peek().isdigit() or self._peek() == "_"):
            c = self._advance()
            if c != "_":
                buf.append(c)
        if self._peek() == "." and self._peek(1).isdigit():
            is_float = True
            buf.append(self._advance())  # .
            while self.pos < n and (self._peek().isdigit() or self._peek() == "_"):
                c = self._advance()
                if c != "_":
                    buf.append(c)
        if self._peek() in ("e", "E"):
            is_float = True
            buf.append(self._advance())
            if self._peek() in ("+", "-"):
                buf.append(self._advance())
            while self.pos < n and self._peek().isdigit():
                buf.append(self._advance())
        # Strip Rust numeric type suffixes like _i64, i64, f64, usize
        if self._peek() in ("i", "u", "f") and self.src[self.pos : self.pos + 3] in ("i64", "i32", "u64", "u32", "f64", "f32"):
            is_float = self._peek() == "f" or is_float
            self._advance(3)
        elif self.src.startswith("usize", self.pos):
            self._advance(5)
        elif self.src.startswith("LL", self.pos) or self.src.startswith("ll", self.pos):
            self._advance(2)
        return Token("FLOAT" if is_float else "INT", "".join(buf), sp)


class TokenStream:
    """Cursor over a token list for recursive-descent parsers."""

    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.idx = 0

    def peek(self, offset: int = 0) -> Token:
        i = self.idx + offset
        if i >= len(self.tokens):
            return self.tokens[-1]
        return self.tokens[i]

    def at(self, kind: str, value: str | None = None) -> bool:
        t = self.peek()
        if t.kind != kind:
            return False
        return value is None or t.value == value

    def advance(self) -> Token:
        t = self.peek()
        if self.idx < len(self.tokens) - 1:
            self.idx += 1
        return t

    def match(self, kind: str, value: str | None = None) -> Token | None:
        if self.at(kind, value):
            return self.advance()
        return None

    def expect(self, kind: str, value: str | None = None, msg: str | None = None) -> Token:
        from ir.errors import ParseError

        t = self.peek()
        if not self.at(kind, value):
            want = f"{kind}({value!r})" if value is not None else kind
            detail = msg or f"Expected {want}, got {t.kind}({t.value!r})"
            raise ParseError(detail, t.span)
        return self.advance()
