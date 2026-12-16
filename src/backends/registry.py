"""Backend registry for emitting code in all 5 target languages."""

from __future__ import annotations

from backends.c_backend import CBackend
from backends.cpp_backend import CppBackend
from backends.js_backend import JSBackend
from backends.python_backend import PythonBackend
from backends.rust_backend import RustBackend
from ir.errors import UnsupportedFeatureError
from ir.nodes import Program

SUPPORTED_TARGETS = ("python", "js", "c", "cpp", "rust")

TARGET_ALIASES = {
    "py": "python",
    "python": "python",
    "python3": "python",
    "js": "js",
    "javascript": "js",
    "node": "js",
    "c": "c",
    "c11": "c",
    "cpp": "cpp",
    "c++": "cpp",
    "cxx": "cpp",
    "rs": "rust",
    "rust": "rust",
}


def normalize_target(lang: str) -> str:
    key = lang.strip().lower()
    if key not in TARGET_ALIASES:
        raise UnsupportedFeatureError(f"Unknown target language '{lang}'. Supported: {SUPPORTED_TARGETS}")
    return TARGET_ALIASES[key]


def emit_target(program: Program, lang: str) -> str:
    target = normalize_target(lang)
    if target == "python":
        return PythonBackend(program).emit()
    if target == "js":
        return JSBackend(program).emit()
    if target == "rust":
        return RustBackend(program).emit()
    if target == "cpp":
        return CppBackend(program).emit()
    if target == "c":
        return CBackend(program).emit()
    raise AssertionError(f"Unreachable target: {target}")
