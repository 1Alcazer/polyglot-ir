"""Comprehensive end-to-end test suite for Polyglot-IR, VibeLang, and 5-language verification."""

from __future__ import annotations

from contextlib import contextmanager

from ir.errors import ParseError, TypeCheckError, UnsupportedFeatureError
from frontends.registry import parse_source
from verify.compiler_runner import translate_and_verify
from verify.fuzzer import generate_random_program, run_differential_fuzz
from verify.roundtrip import run_multihop_roundtrip, verify_pairwise_matrix
from vibe.llm_adapter import CallableLLMBackend, compile_freeform_english


@contextmanager
def _raises(exc_type):
    try:
        yield
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


VIBE_SHOWCASE = """
define a struct Vec2 with x as int and y as int.

define a function dot taking a as Vec2, b as Vec2 returning int:
    return a.x * b.x + a.y * b.y
end

define a function scale_all taking inout items as list of Vec2, factor as int:
    for i from 0 to length of items:
        set items[i].x to items[i].x * factor
        set items[i].y to items[i].y * factor
    end
end

program:
    create an empty list of Vec2 called pts
    append a new Vec2 with x = 2, y = 3 to pts
    append a new Vec2 with x = -4, y = 5 to pts
    set snap to pts
    scale_all(pts, 10)
    print "dot =", dot(pts[0], pts[1])
    print "pts =", pts
    print "snap =", snap
    create an empty map from text to integer called freq
    for each word in split "go,rust,go,py,rust,go" by ",":
        if freq.has(word) then
            add 1 to freq[word]
        else
            set freq[word] to 1
        end
    end
    for each k, v in freq:
        say k, v
    end
end
"""


def test_vibelang_six_hop_roundtrip():
    rep = run_multihop_roundtrip(
        VIBE_SHOWCASE,
        initial_lang="vibe",
        chain=("vibe", "python", "rust", "cpp", "js", "c", "python"),
    )
    assert rep.passed, rep.error
    assert rep.canonical_stdout == (
        "dot = 700\n"
        "pts = [Vec2 { x: 20, y: 30 }, Vec2 { x: -40, y: 50 }]\n"
        "snap = [Vec2 { x: 2, y: 3 }, Vec2 { x: -4, y: 5 }]\n"
        "go 3\n"
        "py 1\n"
        "rust 2\n"
    )


def test_full_5x5_pairwise_matrix():
    ir = parse_source(VIBE_SHOWCASE, "vibe")
    ok, errs = verify_pairwise_matrix(ir)
    assert ok, f"Pairwise 5x5 matrix errors: {errs}"


def test_handwritten_all_five_frontends():
    hand_py = """
def sum_sq(n: int) -> int:
    total: int = 0
    for i in range(1, n + 1):
        total += i * i
    return total

def main() -> None:
    print(sum_sq(5), -9 // 4)
"""
    hand_js = """
function sumSq(n) {
    let total = 0;
    for (let i = 1; i <= n; i++) {
        total += i * i;
    }
    return total;
}
function main() {
    console.log(sumSq(5), Math.trunc(-9 / 4));
}
"""
    hand_rs = """
fn sum_sq(n: i64) -> i64 {
    let mut total: i64 = 0;
    for i in 1..=n {
        total += i * i;
    }
    return total;
}
fn main() {
    println!("{} {}", sum_sq(5), -9_i64 / 4_i64);
}
"""
    hand_cpp = """
#include <cstdint>
#include <iostream>
int64_t sum_sq(int64_t n) {
    int64_t total = 0;
    for (int64_t i = 1; i <= n; i++) {
        total += i * i;
    }
    return total;
}
int main() {
    std::cout << sum_sq(5) << " " << (-9 / 4) << "\\n";
    return 0;
}
"""
    hand_c = """
#include <stdint.h>
#include <stdio.h>
int64_t sum_sq(int64_t n) {
    int64_t total = 0;
    for (int64_t i = 1; i <= n; i++) {
        total += i * i;
    }
    return total;
}
int main(void) {
    printf("%lld %lld\\n", sum_sq(5), (int64_t)(-9) / (int64_t)(4));
    return 0;
}
"""
    r_py = translate_and_verify(hand_py, "python")
    assert r_py.all_passed and r_py.canonical_stdout == "55 -3\n", r_py.diagnostics

    for lang, src in [("js", hand_js), ("rust", hand_rs), ("cpp", hand_cpp), ("c", hand_c)]:
        res = translate_and_verify(src, lang)
        assert res.all_passed, f"{lang} failed: {res.diagnostics}"
        assert res.canonical_stdout == "55 -2\n", f"{lang} got {res.canonical_stdout!r}"


def test_loud_rejections_no_silent_corruption():
    # Python unsupported dynamic eval / try
    with _raises(UnsupportedFeatureError):
        parse_source("def main() -> None:\n    eval('1+1')\n", "python")
    with _raises(UnsupportedFeatureError):
        parse_source("def main() -> None:\n    try:\n        x = 1\n    except Exception:\n        pass\n", "python")

    # Rust unsafe rejected
    with _raises(UnsupportedFeatureError):
        parse_source("fn main() { unsafe { let x = 1; } }", "rust")

    # JS var / eval rejected
    with _raises(UnsupportedFeatureError):
        parse_source("function main() { var x = 1; }", "js")

    # C raw primitive pointer / goto rejected
    with _raises(UnsupportedFeatureError):
        parse_source("void bump(int64_t* x) { *x += 1; }\nint main(void) { return 0; }", "c")
    with _raises(UnsupportedFeatureError):
        parse_source("int main(void) { goto done; done: return 0; }", "c")

    # Typecheck: invalid map key type (float)
    with _raises(TypeCheckError):
        parse_source("def main() -> None:\n    m: dict[float, int] = {1.5: 2}\n", "python")

    # Typecheck: mutating active iterable inside for-each
    with _raises(TypeCheckError):
        parse_source(
            "def main() -> None:\n    xs: list[int] = [1, 2]\n    for x in xs:\n        xs.append(x)\n",
            "python",
        )


def test_llm_repair_loop_adapter():
    # Simulate an LLM that fails twice (syntax error, then missing return path) before emitting valid code
    responses = iter([
        "```vibe\nif x ==\n```",
        "```python\ndef fib(n: int) -> int:\n    if n <= 1:\n        return n\ndef main() -> None:\n    print(fib(6))\n```",
        "```vibe\ndefine a function fib taking n as int returning int:\n    if n is at most 1 then\n        return n\n    end\n    return fib(n - 1) + fib(n - 2)\nend\nprogram:\n    print fib(7)\nend\n```",
    ])
    llm = CallableLLMBackend(lambda _prompt: next(responses))
    res = compile_freeform_english("compute the 7th fibonacci number and print it", llm=llm, max_retries=4)
    assert res.matrix.all_passed
    assert res.matrix.canonical_stdout == "13\n"
    assert len(res.attempts) == 3
    assert not res.attempts[0].succeeded
    assert not res.attempts[1].succeeded
    assert res.attempts[2].succeeded

    # Without LLM backend, genuinely freeform prose rejects loudly
    with _raises(UnsupportedFeatureError):
        compile_freeform_english("build me a distributed consensus engine in plain prose")


def test_differential_fuzz_smoke():
    summary = run_differential_fuzz(num_seeds=5, start_seed=100, roundtrip_every=2)
    assert summary.passed_seeds == 5, summary.failed_seeds
