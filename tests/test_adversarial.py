"""Adversarial, fuzzing, threading, and RLVR tail-latency safety tests."""

from __future__ import annotations

import concurrent.futures
import time

import pytest

from math_verify_rs import (
    ExprExtractionConfig,
    LatexExtractionConfig,
    parse,
    parse_and_verify_batch,
    verify,
)


ADVERSARIAL_PAYLOADS = [
    # Deeply nested parentheses
    "$" + "(" * 2000 + "1" + ")" * 2000 + "$",
    # Deeply nested fractions
    "$" + r"\frac{1}{" * 400 + "1" + "}" * 400 + "$",
    # Unclosed boxed with repeated tokens
    r"\boxed{" + r"\frac{1}{2} + " * 400,
    # Massive exponent towers (SymPy OOM / hang triggers)
    r"$\boxed{9^{9^{9^{9^{9}}}}}$",
    r"$\boxed{2^{2^{2^{2^{2^{2}}}}}}$",
    r"$\boxed{(10^{100000})!}$",
    # Catastrophic backtracking style strings (many dollar signs, many 'answer' keywords)
    ("The final answer is " + "$ " * 500 + "not closed "),
    ("answer: " * 200 + r"\boxed{1" * 200),
    # Giant CoT with no valid math
    ("Wait, let me reconsider this step carefully. " * 2000),
    # Giant CoT with valid boxed at the very end
    ("Let me check $x = 1$, $y = 2$, " * 500 + r"Finally $\boxed{\frac{3}{4}}$."),
    # Deeply nested square roots
    "$" + r"\sqrt{" * 300 + "2" + "}" * 300 + "$",
    # Malformed matrices
    r"$\begin{pmatrix} " + "1 & " * 300 + r"\\ " * 300 + r"\end{pmatrix}$",
    # Huge factorial / power distinctions (upstream SymPy bug cases)
    r"$\frac{1}{2004!}$",
    r"$\frac{1}{2^{99}}$",
    # Unicode / null bytes / garbage
    "\x00\xff\u200b" * 100 + r"$\boxed{42}$",
    "",
    "   \n\t   ",
]


@pytest.mark.parametrize("payload", ADVERSARIAL_PAYLOADS)
def test_adversarial_never_hangs_or_crashes(payload: str):
    t0 = time.perf_counter()
    gold = parse("$42$")
    pred = parse(payload)
    res = verify(gold, pred)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert isinstance(res, bool)
    assert elapsed_ms < 50.0, f"Payload took {elapsed_ms:.1f}ms: {payload[:80]!r}"


def test_upstream_bug_fixes():
    # Upstream SymPy evalf(chop=True) falsely equated tiny fractions and had a \mathrm{e} unit bug
    assert not verify(parse(r"$\frac{1}{2^{99}}$"), parse(r"$\frac{1}{2^{98}}$"))
    assert not verify(parse(r"$1 - \frac{1}{\mathrm{e}}$"), parse(r"$1 + \frac{1}{\mathrm{e}}$"))
    assert verify(parse(r"$1 - \frac{1}{\mathrm{e}}$"), parse(r"$1 - \frac{1}{e}$"))


def test_thread_safety_multithreaded_pool():
    """Upstream math-verify crashes with ValueError(signal only works in main thread) here."""
    pairs = [
        (r"$\frac{1}{2}$", r"Therefore $\boxed{0.5}$."),
        (r"$x^2 + 2x + 1$", r"Answer: $(x+1)^2$"),
        (r"$\{1, 2, 3\}$", r"Thus $\boxed{3, 1, 2}$"),
        (r"$42$", r"Final answer is $\boxed{41}$"),
    ] * 50

    def worker(pair: tuple[str, str]) -> bool:
        g, p = pair
        return verify(parse(g, parsing_timeout=5), parse(p, parsing_timeout=5), timeout_seconds=5)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(worker, pairs))

    assert results == [True, True, True, False] * 50


def test_batch_adversarial_tail_latency():
    golds = ["$42$"] * len(ADVERSARIAL_PAYLOADS) * 10
    preds = ADVERSARIAL_PAYLOADS * 10
    t0 = time.perf_counter()
    results = parse_and_verify_batch(golds, preds)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert len(results) == len(golds)
    assert elapsed_ms < 250.0, f"Batch adversarial took {elapsed_ms:.1f}ms"
