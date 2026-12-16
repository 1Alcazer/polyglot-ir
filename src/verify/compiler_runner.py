"""Real compiler & execution runner for all 5 targets (Python, JS, Rust, C++, C)."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field

from backends.registry import SUPPORTED_TARGETS, emit_target
from frontends.registry import parse_source
from ir.errors import PolyglotError
from ir.nodes import Program


@dataclass
class TargetRunResult:
    lang: str
    source: str
    compiled: bool
    ran: bool
    stdout: str
    stderr: str
    elapsed_ms: float
    error: str | None = None


@dataclass
class MatrixResult:
    ir: Program
    results: dict[str, TargetRunResult]
    all_passed: bool
    outputs_match: bool
    canonical_stdout: str | None = None
    diagnostics: list[str] = field(default_factory=list)


def _find_tool(name: str) -> str:
    env_path = os.environ.get("PATH", "")
    usr_bin = "/data/user/0/com.agy/files/usr/bin"
    if usr_bin not in env_path.split(":"):
        env_path = f"{usr_bin}:{env_path}" if env_path else usr_bin
    found = shutil.which(name, path=env_path)
    return found or name


def compile_and_run_target(
    source: str,
    lang: str,
    timeout_s: float = 45.0,
    strict: bool = True,
) -> TargetRunResult:
    """Compile (if compiled language) and execute target source in an isolated temp dir."""
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as td:
        ext_map = {"python": "py", "js": "js", "rust": "rs", "cpp": "cpp", "c": "c"}
        ext = ext_map[lang]
        src_path = os.path.join(td, f"main.{ext}")
        with open(src_path, "w", encoding="utf-8") as f:
            f.write(source)

        try:
            if lang == "python":
                proc = subprocess.run(
                    [_find_tool("python3"), src_path],
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
                dt = (time.monotonic() - t0) * 1000.0
                ok = proc.returncode == 0
                return TargetRunResult(
                    lang=lang,
                    source=source,
                    compiled=True,
                    ran=ok,
                    stdout=proc.stdout,
                    stderr=proc.stderr,
                    elapsed_ms=dt,
                    error=None if ok else f"runtime exit {proc.returncode}: {proc.stderr.strip()}",
                )

            if lang == "js":
                proc = subprocess.run(
                    [_find_tool("node"), src_path],
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
                dt = (time.monotonic() - t0) * 1000.0
                ok = proc.returncode == 0
                return TargetRunResult(
                    lang=lang,
                    source=source,
                    compiled=True,
                    ran=ok,
                    stdout=proc.stdout,
                    stderr=proc.stderr,
                    elapsed_ms=dt,
                    error=None if ok else f"runtime exit {proc.returncode}: {proc.stderr.strip()}",
                )

            bin_path = os.path.join(td, "prog_bin")
            if lang == "rust":
                cmd = [_find_tool("rustc")]
                if strict:
                    cmd.extend(["-D", "warnings"])
                cmd.extend([src_path, "-o", bin_path])
            elif lang == "cpp":
                cmd = [_find_tool("clang++"), "-std=c++20"]
                if strict:
                    cmd.extend(["-Wall", "-Wextra", "-Werror"])
                cmd.extend([src_path, "-o", bin_path])
            elif lang == "c":
                cmd = [_find_tool("clang"), "-std=c11"]
                if strict:
                    cmd.extend(["-Wall", "-Wextra", "-Werror"])
                cmd.extend([src_path, "-lm", "-o", bin_path])
            else:
                raise ValueError(f"Unsupported lang: {lang}")

            cproc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
            if cproc.returncode != 0:
                dt = (time.monotonic() - t0) * 1000.0
                return TargetRunResult(
                    lang=lang,
                    source=source,
                    compiled=False,
                    ran=False,
                    stdout="",
                    stderr=cproc.stderr,
                    elapsed_ms=dt,
                    error=f"compile failed ({cproc.returncode}): {cproc.stderr.strip()}",
                )

            rproc = subprocess.run([bin_path], capture_output=True, text=True, timeout=timeout_s)
            dt = (time.monotonic() - t0) * 1000.0
            ok = rproc.returncode == 0
            return TargetRunResult(
                lang=lang,
                source=source,
                compiled=True,
                ran=ok,
                stdout=rproc.stdout,
                stderr=rproc.stderr,
                elapsed_ms=dt,
                error=None if ok else f"runtime exit {rproc.returncode}: {rproc.stderr.strip()}",
            )
        except subprocess.TimeoutExpired:
            dt = (time.monotonic() - t0) * 1000.0
            return TargetRunResult(
                lang=lang,
                source=source,
                compiled=False,
                ran=False,
                stdout="",
                stderr="",
                elapsed_ms=dt,
                error=f"timeout after {timeout_s}s",
            )


def compile_and_verify_program(
    program: Program,
    targets: tuple[str, ...] = SUPPORTED_TARGETS,
    timeout_s: float = 45.0,
) -> MatrixResult:
    """Emit, compile, execute, and compare stdout across all requested targets."""
    results: dict[str, TargetRunResult] = {}
    diagnostics: list[str] = []

    for lang in targets:
        code = emit_target(program, lang)
        res = compile_and_run_target(code, lang, timeout_s=timeout_s)
        results[lang] = res
        if not (res.compiled and res.ran):
            diagnostics.append(f"[{lang}] {res.error}")

    all_ok = all(r.compiled and r.ran for r in results.values())
    stdouts = {lang: r.stdout for lang, r in results.items() if r.compiled and r.ran}
    outputs_match = all_ok and len(set(stdouts.values())) == 1
    canonical = next(iter(stdouts.values())) if outputs_match else None
    if all_ok and not outputs_match:
        diagnostics.append(f"Stdout mismatch across targets: {stdouts}")

    return MatrixResult(
        ir=program,
        results=results,
        all_passed=all_ok and outputs_match,
        outputs_match=outputs_match,
        canonical_stdout=canonical,
        diagnostics=diagnostics,
    )


def translate_and_verify(
    source: str,
    src_lang: str,
    targets: tuple[str, ...] = SUPPORTED_TARGETS,
    timeout_s: float = 45.0,
) -> MatrixResult:
    """Parse source -> typecheck IR -> emit, compile, run, and verify all targets."""
    ir = parse_source(source, src_lang)
    return compile_and_verify_program(ir, targets=targets, timeout_s=timeout_s)
