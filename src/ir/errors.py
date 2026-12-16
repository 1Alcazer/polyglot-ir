"""Structured compiler diagnostics for Polyglot-IR."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SourceSpan:
    """Source location span for error reporting."""

    line: int = 1
    col: int = 1
    source: str = "<input>"

    def __str__(self) -> str:
        return f"{self.source}:{self.line}:{self.col}"


class PolyglotError(Exception):
    """Base class for all compiler errors."""

    def __init__(self, message: str, span: SourceSpan | None = None, stage: str = "compiler") -> None:
        self.message = message
        self.span = span
        self.stage = stage
        loc = f"[{span}] " if span else ""
        super().__init__(f"{stage} error: {loc}{message}")


class LexError(PolyglotError):
    """Lexical analysis failure."""

    def __init__(self, message: str, span: SourceSpan | None = None) -> None:
        super().__init__(message, span, stage="lexer")


class ParseError(PolyglotError):
    """Syntax / parsing failure."""

    def __init__(self, message: str, span: SourceSpan | None = None) -> None:
        super().__init__(message, span, stage="parser")


class UnsupportedFeatureError(PolyglotError):
    """Explicit rejection of an unsupported construct (never silently ignored)."""

    def __init__(self, message: str, span: SourceSpan | None = None) -> None:
        super().__init__(message, span, stage="unsupported")


class TypeCheckError(PolyglotError):
    """Type or semantic validation failure."""

    def __init__(self, message: str, span: SourceSpan | None = None) -> None:
        super().__init__(message, span, stage="typecheck")


class CodegenError(PolyglotError):
    """Code generation failure."""

    def __init__(self, message: str, span: SourceSpan | None = None) -> None:
        super().__init__(message, span, stage="codegen")
