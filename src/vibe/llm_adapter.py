"""Pluggable LLM repair-loop adapter for freeform natural-English prompts."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Protocol

from backends.registry import emit_target
from frontends.registry import parse_source
from ir.errors import PolyglotError, UnsupportedFeatureError
from ir.nodes import Program
from verify.compiler_runner import MatrixResult, compile_and_verify_program


class LLMBackend(Protocol):
    """Protocol for any LLM completion backend."""

    def generate(self, prompt: str) -> str:
        ...


class CallableLLMBackend:
    """Adapter wrapping a Python callable `(prompt: str) -> str`."""

    def __init__(self, fn: Callable[[str], str]) -> None:
        self.fn = fn

    def generate(self, prompt: str) -> str:
        return self.fn(prompt)


class OpenAICompatibleBackend:
    """Zero-dependency OpenAI-compatible HTTP chat completions backend."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str = "gpt-4o-mini",
        timeout_s: float = 60.0,
    ) -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.model = model
        self.timeout_s = timeout_s

    def generate(self, prompt: str) -> str:
        if not self.api_key:
            raise UnsupportedFeatureError(
                "OPENAI_API_KEY is not set for OpenAICompatibleBackend"
            )
        payload = json.dumps({
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You translate user specifications into clean VibeLang or strictly typed Python 3 "
                        "(using int, float, bool, str, list[T], dict[K,V], @dataclass, def main() -> None). "
                        "Return ONLY the code inside a fenced code block."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]


_SYSTEM_GUIDE = """Write valid VibeLang code (or strictly typed Python 3 if requested) that implements the user's request.
VibeLang syntax rules:
- Structs: `define a struct Point with x as integer and y as integer`
- Functions: `define a function name taking a as integer, b as integer returning integer:` ... `end`
- Variables: `set x to 0` or `create a list of integer called nums = [1, 2, 3]` or `create an empty map from str to int called counts`
- Control flow: `if x <= 1 then` ... `else` ... `end`, `for i from 0 to n:` ... `end`, `for each item in nums:` ... `end`, `while cond:` ... `end`
- Mutations: `append x to nums`, `add 1 to count`, `set counts["k"] to 5`
- Output: `print ...`
- Entry point: top-level statements or `program:` ... `end`
Return ONLY the program code."""


def _extract_code_block(text: str) -> tuple[str, str]:
    """Extract fenced code block and detect language ('vibe' or 'python')."""
    m = re.search(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", text, re.DOTALL)
    if m:
        tag = m.group(1).strip().lower()
        code = m.group(2).strip()
        if tag in ("python", "py"):
            return code, "python"
        if tag in ("js", "javascript"):
            return code, "js"
        if tag in ("rust", "rs"):
            return code, "rust"
        if tag in ("cpp", "c++"):
            return code, "cpp"
        if tag == "c":
            return code, "c"
        return code, "vibe"
    stripped = text.strip()
    if stripped.startswith("def ") or "from dataclasses" in stripped or "def main(" in stripped:
        return stripped, "python"
    return stripped, "vibe"


@dataclass
class RepairAttempt:
    attempt: int
    candidate_lang: str
    candidate_code: str
    succeeded: bool
    error: str | None = None


@dataclass
class VerifiedBuildResult:
    ir: Program
    target_sources: dict[str, str]
    matrix: MatrixResult
    attempts: list[RepairAttempt] = field(default_factory=list)


def compile_freeform_english(
    prompt: str,
    llm: LLMBackend | None = None,
    *,
    max_retries: int = 4,
    verify_all_targets: bool = True,
) -> VerifiedBuildResult:
    """Translate freeform English into verified 5-language code via iterative compiler repair loop."""
    # First: try parsing directly as VibeLang in case the user wrote structured VibeLang
    try:
        ir = parse_source(prompt, "vibe")
        matrix = compile_and_verify_program(ir)
        if matrix.all_passed:
            return VerifiedBuildResult(
                ir=ir,
                target_sources={k: r.source for k, r in matrix.results.items()},
                matrix=matrix,
                attempts=[RepairAttempt(0, "vibe", prompt, True)],
            )
    except PolyglotError:
        pass

    if llm is None:
        raise UnsupportedFeatureError(
            "Freeform English prompt did not parse directly as VibeLang and no LLMBackend was provided. "
            "Supply an LLMBackend (e.g., OpenAICompatibleBackend or CallableLLMBackend) to enable the repair loop."
        )

    attempts: list[RepairAttempt] = []
    cur_prompt = f"{_SYSTEM_GUIDE}\n\nUser request:\n{prompt}"

    for idx in range(1, max_retries + 2):
        raw_reply = llm.generate(cur_prompt)
        cand_code, cand_lang = _extract_code_block(raw_reply)
        try:
            ir = parse_source(cand_code, cand_lang)
            if verify_all_targets:
                matrix = compile_and_verify_program(ir)
                if not matrix.all_passed:
                    err_msg = "; ".join(matrix.diagnostics)
                    attempts.append(RepairAttempt(idx, cand_lang, cand_code, False, err_msg))
                    cur_prompt = (
                        f"Your previous {cand_lang} code failed target compilation/verification:\n"
                        f"Diagnostics: {err_msg}\n\nPrevious code:\n```{cand_lang}\n{cand_code}\n```\n\n"
                        f"Original request: {prompt}\nFix the code and return ONLY the corrected code."
                    )
                    continue
                target_sources = {k: r.source for k, r in matrix.results.items()}
            else:
                target_sources = {
                    lang: emit_target(ir, lang)
                    for lang in ("python", "js", "rust", "cpp", "c")
                }
                matrix = MatrixResult(ir=ir, results={}, all_passed=True, outputs_match=True)
            attempts.append(RepairAttempt(idx, cand_lang, cand_code, True))
            return VerifiedBuildResult(
                ir=ir,
                target_sources=target_sources,
                matrix=matrix,
                attempts=attempts,
            )
        except PolyglotError as exc:
            err_msg = str(exc)
            attempts.append(RepairAttempt(idx, cand_lang, cand_code, False, err_msg))
            cur_prompt = (
                f"Your previous {cand_lang} code failed at stage '{exc.stage}':\n"
                f"Error: {err_msg}\n\nPrevious code:\n```{cand_lang}\n{cand_code}\n```\n\n"
                f"Original request: {prompt}\nFix the error and return ONLY the corrected code."
            )

    last_err = attempts[-1].error if attempts else "unknown error"
    raise UnsupportedFeatureError(
        f"LLM repair loop exhausted {max_retries + 1} attempts without a verified build. Last error: {last_err}"
    )
