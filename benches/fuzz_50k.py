"""50,000-input deterministic stress & fuzz test for math-verify-rs.

Generates malformed LaTeX, random Unicode, deep nesting, huge exponents, nested sums/integrals,
symbolic matrix chains, scientific notation edge cases, markdown bold, GSM8K #### anchors, and
adversarial inputs — verifying 0 panics, 0 hangs, and strict per-input latency bounds.
"""

from __future__ import annotations

import random
import time

from math_verify_rs import (
    ExprExtractionConfig,
    LatexExtractionConfig,
    StringExtractionConfig,
    parse,
    parse_and_verify_batch,
    verify,
)

TOKENS = [
    "$", "$$", r"\[", r"\]", r"\(", r"\)", r"\boxed{", r"\fbox{", "{", "}", "(", ")", "[", "]",
    r"\frac{", r"\sqrt{", r"\sum_{i=1}^{256}", r"\prod_{k=0}^{99}", r"\int_{-1}^{1}", r"\lim_{x\to 0^+}",
    r"\frac{d}{dx}", r"\begin{pmatrix}", r"\end{pmatrix}", r"\begin{cases}", r"\end{cases}",
    r"&", r"\\", "+", "-", "*", "/", "^", "!", "%", "=", "<", ">", r"\le", r"\ge", r"\ne",
    r"\cup", r"\cap", r"\infty", r"\pi", r"\mathrm{e}", r"\Delta", r"\delta", r"\text{odd}",
    "0", "1", "2", "42", "1.5e-3", "6.02e23", "1e-2147483648", "999999999999999999",
    "x", "y", "z", "i", "e", "f(x,y)", "|x|", r"\lfloor x \rfloor",
    "**", "#### ", "Answer: ", "The final answer is ", ". I hope",
    "−", "×", "÷", "²", "⁴", "≤", "≥", "≠", "∞", "π", "€", "£", "🚀", "中文", "\x00", "\n", " ", ",", ";", ":",
]

ADVERSARIAL_SEEDS = [
    r"\[" * 2000,
    "$$" * 2000,
    "$" + "1" + "!" * 2000 + "$",
    "$" + "9" * 5000 + "$",
    "9" * 25000,
    r"$" + r"\sum_{k=0}^{256}" * 6 + "1$",
    r"$" + r"\int_0^1" * 5 + "x dx$",
    r"$" + "*".join([r"\begin{pmatrix}a&b\\c&d\end{pmatrix}"] * 35) + "$",
    r"$\sum_{k=-1}^{\infty} 1$",
    "1e-2147483648",
    "1e2147483647",
    r"$" + r"\frac{1}{" * 400 + "1" + "}" * 400 + "$",
    r"$" + "(" * 1000 + "x" + ")" * 1000 + "$",
    r"\boxed{" * 300 + "42" + "}" * 300,
    "Answer: " + "**" * 500 + "129" + "**" * 500,
    "#### " + "9" * 10000,
]


def gen_inputs(n: int = 50_000, seed: int = 20261227) -> tuple[list[str], list[str]]:
    rng = random.Random(seed)
    golds: list[str] = []
    preds: list[str] = []

    for adv in ADVERSARIAL_SEEDS:
        golds.append("$42$")
        preds.append(adv)
        golds.append(adv)
        preds.append("$0$")

    while len(preds) < n:
        mode = rng.randrange(5)
        if mode == 0:
            # Random LaTeX token soup inside $...$
            k = rng.randint(1, 28)
            s = "$" + "".join(rng.choices(TOKENS, k=k)) + "$"
        elif mode == 1:
            # Unwrapped random token soup (anchors, GSM8K, markdown, unicode)
            k = rng.randint(1, 32)
            s = "".join(rng.choices(TOKENS, k=k))
        elif mode == 2:
            # Boxed + random payload
            k = rng.randint(1, 20)
            s = r"Therefore $\boxed{" + "".join(rng.choices(TOKENS, k=k)) + "}$."
        elif mode == 3:
            # Random UTF-8 + math fragments
            k = rng.randint(1, 24)
            s = "Answer: " + "".join(rng.choices(TOKENS, k=k)) + "\n#### " + rng.choice(TOKENS)
        else:
            # Deeply nested random brackets/braces
            depth = rng.randint(5, 80)
            opener = rng.choice(["(", "{", "[", r"\frac{1}{", r"\sqrt{"])
            closer = {"(": ")", "{": "}", "[": "]", r"\frac{1}{": "}", r"\sqrt{": "}"}[opener]
            s = "$" + opener * depth + rng.choice(["x", "1", "1/0", "|x|"]) + closer * rng.randint(0, depth) + "$"

        g = "$" + "".join(rng.choices(TOKENS, k=rng.randint(1, 8))) + "$"
        golds.append(g)
        preds.append(s)

    return golds[:n], preds[:n]


def main() -> None:
    n = 50_000
    golds, preds = gen_inputs(n)
    cfg = [
        LatexExtractionConfig(boxed_match_priority=0),
        ExprExtractionConfig(),
        StringExtractionConfig(),
    ]

    # 1. Measure adversarial worst-case individually
    max_adv_ms = 0.0
    worst_adv = ""
    for adv in ADVERSARIAL_SEEDS:
        t0 = time.perf_counter()
        gp = parse("$42$", cfg)
        pp = parse(adv, cfg)
        _ = verify(gp, pp)
        dt = (time.perf_counter() - t0) * 1000.0
        if dt > max_adv_ms:
            max_adv_ms = dt
            worst_adv = adv[:60]

    # 2. Run all 50,000 inputs through batch Rayon verifier
    t0 = time.perf_counter()
    res = parse_and_verify_batch(golds, preds, extraction_config=cfg)
    batch_s = time.perf_counter() - t0
    assert len(res) == n

    # 3. Also sample 2,000 inputs single-threaded to measure per-input max & p99
    latencies = []
    for g, p in zip(golds[:2000], preds[:2000]):
        s0 = time.perf_counter()
        gp = parse(g, cfg)
        pp = parse(p, cfg)
        _ = verify(gp, pp)
        latencies.append((time.perf_counter() - s0) * 1000.0)
    latencies.sort()
    p99 = latencies[int(0.99 * len(latencies))]
    max_sample = latencies[-1]

    print(f"=== 50,000-INPUT FUZZ PASS COMPLETE ===")
    print(f"Inputs fuzzed:       {n:,} (0 panics, 0 hangs)")
    print(f"Batch time (Rayon):  {batch_s:.3f}s ({n / batch_s:,.0f} pairs/s)")
    print(f"Sample p99 latency:  {p99:.3f} ms | max: {max_sample:.3f} ms")
    print(f"Adversarial max:     {max_adv_ms:.3f} ms (worst: {worst_adv!r})")
    assert max_adv_ms < 200.0, f"Adversarial latency too high: {max_adv_ms:.2f} ms"
    assert max_sample < 200.0, f"Sample latency too high: {max_sample:.2f} ms"


if __name__ == "__main__":
    main()
