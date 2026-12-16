"""CLI entrypoint for Polyglot-IR compiler, VibeLang, verifier, and fuzzer."""

from __future__ import annotations

import argparse
import sys

from backends.registry import SUPPORTED_TARGETS, emit_target
from frontends.registry import parse_source
from verify.compiler_runner import translate_and_verify
from verify.fuzzer import run_differential_fuzz
from verify.roundtrip import DEFAULT_CHAIN, run_multihop_roundtrip


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="polyglot-ir", description="Universal Typed IR cross-compiler")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("translate", help="Translate source code between languages")
    p_tr.add_argument("--from", dest="src_lang", required=True)
    p_tr.add_argument("--to", dest="dst_lang", required=True)
    p_tr.add_argument("file", help="Input file path (or '-' for stdin)")

    p_ver = sub.add_parser("verify", help="Translate and verify across all 5 compilers")
    p_ver.add_argument("--from", dest="src_lang", required=True)
    p_ver.add_argument("file")

    p_rt = sub.add_parser("roundtrip", help="Run multi-hop round-trip verification")
    p_rt.add_argument("--from", dest="src_lang", default="vibe")
    p_rt.add_argument("--chain", default=",".join(DEFAULT_CHAIN))
    p_rt.add_argument("file")

    p_fz = sub.add_parser("fuzz", help="Run differential fuzzer across all 5 languages")
    p_fz.add_argument("--seeds", type=int, default=10)
    p_fz.add_argument("--start-seed", type=int, default=1)
    p_fz.add_argument("--roundtrip-every", type=int, default=2)

    args = parser.parse_args(argv)

    if args.cmd == "fuzz":
        summary = run_differential_fuzz(
            num_seeds=args.seeds,
            start_seed=args.start_seed,
            roundtrip_every=args.roundtrip_every,
        )
        print(f"Fuzz summary: {summary.passed_seeds}/{summary.total_seeds} passed")
        for seed, err in summary.failed_seeds:
            print(f"  SEED {seed} FAILED: {err}", file=sys.stderr)
        return 0 if not summary.failed_seeds else 1

    src = sys.stdin.read() if args.file == "-" else open(args.file, encoding="utf-8").read()
    fname = "<stdin>" if args.file == "-" else args.file

    if args.cmd == "translate":
        ir = parse_source(src, args.src_lang, fname)
        print(emit_target(ir, args.dst_lang), end="")
        return 0

    if args.cmd == "verify":
        res = translate_and_verify(src, args.src_lang, targets=SUPPORTED_TARGETS)
        if not res.all_passed:
            for d in res.diagnostics:
                print(d, file=sys.stderr)
            return 1
        print(res.canonical_stdout, end="")
        return 0

    if args.cmd == "roundtrip":
        chain = tuple(x.strip() for x in args.chain.split(",") if x.strip())
        rep = run_multihop_roundtrip(src, initial_lang=args.src_lang, chain=chain)
        if not rep.passed:
            print(rep.error, file=sys.stderr)
            return 1
        print(f"ROUND-TRIP PASSED ({' -> '.join(rep.chain)})")
        print(rep.canonical_stdout, end="")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
