"""Multi-hop round-trip and full 5x5 matrix verification harness."""

from __future__ import annotations

from dataclasses import dataclass, field

from backends.registry import SUPPORTED_TARGETS, emit_target
from frontends.registry import parse_source
from ir.errors import PolyglotError
from ir.nodes import Program
from verify.compiler_runner import TargetRunResult, compile_and_run_target


DEFAULT_CHAIN = ("vibe", "python", "rust", "cpp", "js", "c")


@dataclass
class HopRecord:
    hop_index: int
    lang: str
    source: str
    run_result: TargetRunResult | None  # None for VibeLang (compiled via targets)


@dataclass
class RoundTripReport:
    chain: tuple[str, ...]
    hops: list[HopRecord]
    passed: bool
    canonical_stdout: str | None
    error: str | None = None


def run_multihop_roundtrip(
    initial_source: str,
    initial_lang: str = "vibe",
    chain: tuple[str, ...] = DEFAULT_CHAIN,
    timeout_s: float = 45.0,
) -> RoundTripReport:
    """Execute a multi-hop round-trip translation chain and verify identical output at every hop."""
    if chain[0] != initial_lang:
        chain = (initial_lang,) + tuple(chain)

    hops: list[HopRecord] = []
    cur_source = initial_source
    stdouts: list[tuple[str, str]] = []

    for idx, lang in enumerate(chain):
        try:
            ir: Program = parse_source(cur_source, lang)
        except PolyglotError as exc:
            return RoundTripReport(
                chain=chain,
                hops=hops,
                passed=False,
                canonical_stdout=None,
                error=f"Hop {idx} ({lang}) parse/typecheck failed: {exc}",
            )

        run_res: TargetRunResult | None = None
        if lang in SUPPORTED_TARGETS:
            run_res = compile_and_run_target(cur_source, lang, timeout_s=timeout_s)
            hops.append(HopRecord(idx, lang, cur_source, run_res))
            if not (run_res.compiled and run_res.ran):
                return RoundTripReport(
                    chain=chain,
                    hops=hops,
                    passed=False,
                    canonical_stdout=None,
                    error=f"Hop {idx} ({lang}) compile/run failed: {run_res.error}",
                )
            stdouts.append((lang, run_res.stdout))
        else:
            hops.append(HopRecord(idx, lang, cur_source, None))

        if idx + 1 < len(chain):
            next_lang = chain[idx + 1]
            cur_source = emit_target(ir, next_lang)

    unique = {out for _, out in stdouts}
    if len(unique) != 1:
        return RoundTripReport(
            chain=chain,
            hops=hops,
            passed=False,
            canonical_stdout=None,
            error=f"Output mismatch across hops: {stdouts}",
        )

    return RoundTripReport(
        chain=chain,
        hops=hops,
        passed=True,
        canonical_stdout=next(iter(unique)),
    )


def verify_pairwise_matrix(
    program: Program,
    timeout_s: float = 45.0,
) -> tuple[bool, list[str]]:
    """Verify every A -> B pair (25 pairs) across Python, JS, Rust, C++, and C."""
    errors: list[str] = []
    baseline_outputs: dict[str, str] = {}
    emitted: dict[str, str] = {}

    for lang in SUPPORTED_TARGETS:
        src = emit_target(program, lang)
        emitted[lang] = src
        res = compile_and_run_target(src, lang, timeout_s=timeout_s)
        if not (res.compiled and res.ran):
            errors.append(f"Baseline {lang} failed: {res.error}")
            return False, errors
        baseline_outputs[lang] = res.stdout

    if len(set(baseline_outputs.values())) != 1:
        errors.append(f"Baseline stdout mismatch: {baseline_outputs}")
        return False, errors
    expected = next(iter(baseline_outputs.values()))

    for src_lang in SUPPORTED_TARGETS:
        try:
            reparsed = parse_source(emitted[src_lang], src_lang)
        except PolyglotError as exc:
            errors.append(f"Reparse {src_lang} failed: {exc}")
            continue
        for dst_lang in SUPPORTED_TARGETS:
            dst_src = emit_target(reparsed, dst_lang)
            res = compile_and_run_target(dst_src, dst_lang, timeout_s=timeout_s)
            if not (res.compiled and res.ran):
                errors.append(f"Pair {src_lang} -> {dst_lang} failed: {res.error}")
            elif res.stdout != expected:
                errors.append(
                    f"Pair {src_lang} -> {dst_lang} stdout mismatch:\n"
                    f"expected={expected!r}\ngot={res.stdout!r}"
                )

    return len(errors) == 0, errors
