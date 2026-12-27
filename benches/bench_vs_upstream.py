"""Head-to-head benchmark: math-verify-rs vs. huggingface/Math-Verify.

Measures:
1. Uncached realistic LLM Chain-of-Thought throughput (single-threaded & Rayon batch)
2. Latency distribution (p50, p95, p99, p99.9, max)
3. Adversarial / malformed LaTeX worst-case tail latency (RLVR straggler resistance)

Usage:
    python benches/bench_vs_upstream.py
    python benches/bench_vs_upstream.py --upstream-python /path/to/math-verify/.venv/bin/python
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from typing import Any

SAMPLES: list[tuple[str, str, bool]] = [
    (
        r"The answer is $\frac{1}{2}$",
        "After thinking step by step... " * 40 + r"Therefore, the final answer is $\boxed{0.5}$.",
        True,
    ),
    (
        r"$\frac{\sqrt{2}}{2}$",
        r"Let us compute $\sin(\pi/4)$... " * 40 + r"\[\boxed{\frac{1}{\sqrt{2}}}\]",
        True,
    ),
    (
        r"$x^2 + 2x + 1$",
        "Expanding gives... " * 30 + r"Answer: $(x+1)^2$",
        True,
    ),
    (
        r"$\{1, 2, 3\}$",
        "Solutions are... " * 30 + r"Thus $x \in \{3, 1, 2\}$.",
        True,
    ),
    (
        r"$(-\infty, 2) \cup (3, \infty)$",
        "Solving the inequality... " * 30 + r"$\boxed{(-\infty, 2) \cup (3, \infty)}$",
        True,
    ),
    (
        r"$\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}$",
        "Computing matrix... " * 20 + r"$\boxed{\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}}$",
        True,
    ),
    (
        r"$42$",
        "Wait... " * 100 + r"So we get $1+1=2$, $3+4=7$, and finally $\boxed{42}$.",
        True,
    ),
    (
        r"$\frac{3\pi}{4}$",
        "Integrating... " * 40 + r"$\boxed{0.75\pi}$",
        True,
    ),
    (
        r"$1 \leq |z| \leq \frac{3}{2}$",
        "Analyzing modulus bounds... " * 25 + r"$z \in \left[-\frac{3}{2}, -1\right] \cup \left[1, \frac{3}{2}\right]$",
        True,
    ),
    (
        r"$\tan^2(y) + 1$",
        "Using Pythagorean identity... " * 25 + r"Final answer is $\sec^2(y)$.",
        True,
    ),
    (
        r"$x^2/4 + y^2/3 = 1$",
        "Scaling equation... " * 25 + r"$\boxed{x^2/16 + y^2/12 = 1/4}$",
        True,
    ),
    (
        r"$F_n = \sum_{k=0}^{n-1} F_k F_{n-k-1}$",
        "By Catalan recurrence... " * 20 + r"$\boxed{F_n = \sum_{k=0}^{n-1} F_{n-k-1} F_k}$",
        True,
    ),
]

ADVERSARIAL: list[tuple[str, str]] = [
    ("$1$", "$" + "(" * 1000 + "1" + ")" * 1000 + "$"),
    ("$1$", "$" + r"\frac{1}{" * 200 + "1" + "}" * 200 + "$"),
    ("$1$", r"$\boxed{9^{9^{9^{9^{9}}}}}$"),
    ("$1$", "The final answer is " + "$ " * 400 + "unclosed"),
    ("$42$", "Wait let me double check $x=1$ and $y=2$. " * 400 + r"$\boxed{42}$"),
]


def percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(len(sorted_vals) * pct / 100.0))
    return sorted_vals[idx]


def bench_rust(iters: int) -> dict[str, Any]:
    from math_verify_rs import (
        ExprExtractionConfig,
        LatexExtractionConfig,
        parse,
        parse_and_verify_batch,
        verify,
    )

    cfg = [LatexExtractionConfig(boxed_match_priority=0), ExprExtractionConfig()]

    # Warmup
    for g, p, expected in SAMPLES:
        assert verify(parse(g, cfg), parse(p, cfg)) == expected, (g, p)

    # 1. Single-threaded per-pair latency
    latencies_us: list[float] = []
    t0 = time.perf_counter()
    for _ in range(iters):
        for g, p, expected in SAMPLES:
            s0 = time.perf_counter()
            ok = verify(parse(g, cfg), parse(p, cfg))
            latencies_us.append((time.perf_counter() - s0) * 1e6)
            assert ok == expected
    single_elapsed = time.perf_counter() - t0
    total_pairs = iters * len(SAMPLES)
    latencies_us.sort()

    # 2. Rayon multi-threaded batch (large realistic RLVR rollout batch)
    batch_mult = max(iters, 200)
    golds = [g for _ in range(batch_mult) for g, _, _ in SAMPLES]
    preds = [p for _ in range(batch_mult) for _, p, _ in SAMPLES]
    tb0 = time.perf_counter()
    batch_res = parse_and_verify_batch(golds, preds, extraction_config=cfg)
    batch_elapsed = time.perf_counter() - tb0
    assert len(batch_res) == len(golds) and all(batch_res)

    # 3. Adversarial worst-case latency
    adv_ms: list[float] = []
    for _ in range(20):
        for g, p in ADVERSARIAL:
            s0 = time.perf_counter()
            _ = verify(parse(g, cfg), parse(p, cfg))
            adv_ms.append((time.perf_counter() - s0) * 1e3)
    adv_ms.sort()

    return {
        "engine": "math-verify-rs (Rust + PyO3)",
        "cpu_count": os.cpu_count(),
        "single_total_pairs": total_pairs,
        "single_elapsed_s": single_elapsed,
        "single_pairs_per_sec": total_pairs / single_elapsed,
        "single_mean_ms": (single_elapsed / total_pairs) * 1000.0,
        "single_p50_ms": percentile(latencies_us, 50) / 1000.0,
        "single_p95_ms": percentile(latencies_us, 95) / 1000.0,
        "single_p99_ms": percentile(latencies_us, 99) / 1000.0,
        "single_max_ms": latencies_us[-1] / 1000.0,
        "batch_total_pairs": len(golds),
        "batch_elapsed_s": batch_elapsed,
        "batch_pairs_per_sec": len(golds) / batch_elapsed,
        "adv_p99_ms": percentile(adv_ms, 99),
        "adv_max_ms": adv_ms[-1],
    }


UPSTREAM_SCRIPT = r"""
import json, time
from math_verify import parse, verify, LatexExtractionConfig, ExprExtractionConfig
from math_verify.parser import parse_latex_cached, extract_latex, parse_expr_cached

samples = json.loads(__import__("sys").argv[1])
iters = int(__import__("sys").argv[2])
cfg = [LatexExtractionConfig(boxed_match_priority=0), ExprExtractionConfig()]

# Warmup
for g, p, expected in samples:
    _ = verify(parse(g, cfg, parsing_timeout=None), parse(p, cfg, parsing_timeout=None), timeout_seconds=None)

latencies_ms = []
t0 = time.perf_counter()
for _ in range(iters):
    for g, p, expected in samples:
        parse_latex_cached.cache_clear()
        extract_latex.cache_clear()
        parse_expr_cached.cache_clear()
        s0 = time.perf_counter()
        ok = verify(parse(g, cfg, parsing_timeout=None), parse(p, cfg, parsing_timeout=None), timeout_seconds=None)
        latencies_ms.append((time.perf_counter() - s0) * 1000.0)
elapsed = time.perf_counter() - t0
latencies_ms.sort()
n = len(latencies_ms)
def pct(q): return latencies_ms[min(n - 1, int(n * q / 100.0))]

print(json.dumps({
    "engine": "huggingface/Math-Verify (Python + ANTLR4 + SymPy)",
    "single_total_pairs": n,
    "single_elapsed_s": elapsed,
    "single_pairs_per_sec": n / elapsed,
    "single_mean_ms": (elapsed / n) * 1000.0,
    "single_p50_ms": pct(50),
    "single_p95_ms": pct(95),
    "single_p99_ms": pct(99),
    "single_max_ms": latencies_ms[-1],
}))
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=200, help="Iterations for Rust benchmark")
    ap.add_argument("--upstream-iters", type=int, default=10, help="Iterations for upstream Python benchmark")
    ap.add_argument("--upstream-python", type=str, default=None, help="Path to Python with math-verify installed")
    args = ap.parse_args()

    rs = bench_rust(args.iters)
    print(json.dumps(rs, indent=2))

    if args.upstream_python:
        proc = subprocess.run(
            [args.upstream_python, "-c", UPSTREAM_SCRIPT, json.dumps(SAMPLES), str(args.upstream_iters)],
            capture_output=True,
            text=True,
            check=True,
        )
        up = json.loads(proc.stdout.strip().splitlines()[-1])
        print(json.dumps(up, indent=2))
        st_speedup = rs["single_pairs_per_sec"] / up["single_pairs_per_sec"]
        batch_speedup = rs["batch_pairs_per_sec"] / up["single_pairs_per_sec"]
        print(f"\n=== SPEEDUP SUMMARY ===")
        print(f"Single-thread speedup: {st_speedup:.1f}x ({up['single_pairs_per_sec']:.1f} -> {rs['single_pairs_per_sec']:.1f} pairs/s)")
        print(f"Rayon batch speedup:   {batch_speedup:.1f}x ({up['single_pairs_per_sec']:.1f} -> {rs['batch_pairs_per_sec']:.1f} pairs/s across {rs['cpu_count']} cores)")
        print(f"Mean latency:          {up['single_mean_ms']:.2f} ms -> {rs['single_mean_ms']:.4f} ms")
        print(f"p99 latency:           {up['single_p99_ms']:.2f} ms -> {rs['single_p99_ms']:.4f} ms")
        print(f"Adversarial max:       {rs['adv_max_ms']:.4f} ms (zero hangs)")


if __name__ == "__main__":
    main()
