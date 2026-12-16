"""Frontend registry for parsing all 5 languages + VibeLang into checked IR."""

from __future__ import annotations

from backends.registry import normalize_target
from frontends.c_frontend import parse_c
from frontends.cpp_frontend import parse_cpp
from frontends.js_frontend import parse_js
from frontends.python_frontend import parse_python
from frontends.rust_frontend import parse_rust
from ir.errors import UnsupportedFeatureError
from ir.nodes import Program
from ir.typecheck import typecheck


def parse_source(source: str, lang: str, filename: str | None = None, check: bool = True) -> Program:
    key = lang.strip().lower()
    if key in ("vibe", "vibelang", "english"):
        from vibe.vibe_frontend import parse_vibe

        prog = parse_vibe(source, filename or "<vibe>")
    else:
        norm = normalize_target(key)
        fname = filename or f"<{norm}>"
        if norm == "python":
            prog = parse_python(source, fname)
        elif norm == "js":
            prog = parse_js(source, fname)
        elif norm == "rust":
            prog = parse_rust(source, fname)
        elif norm == "cpp":
            prog = parse_cpp(source, fname)
        elif norm == "c":
            prog = parse_c(source, fname)
        else:
            raise UnsupportedFeatureError(f"Unknown source language '{lang}'")

    return typecheck(prog) if check else prog
