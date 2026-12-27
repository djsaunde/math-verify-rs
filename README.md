# `math-verify-rs`

High-speed, zero-GIL, step-bounded **Rust + PyO3** drop-in replacement for [`huggingface/Math-Verify`](https://github.com/huggingface/Math-Verify), built for RLVR (GRPO/PPO) post-training and large-scale LLM math evaluation.

---

## Benchmarks vs. `huggingface/Math-Verify`

Measured on 12 realistic uncached Chain-of-Thought math problems (fractions, radicals, algebra, trig identities, matrices, sets/unions, relations, symbolic sums) on an 8-core x86_64 Linux host (`python benches/bench_vs_upstream.py`):

| Metric | `huggingface/Math-Verify 0.9.0` (Python + ANTLR4 + SymPy) | `math-verify-rs` (Rust + PyO3) | Speedup |
| :--- | :---: | :---: | :---: |
| **Single-thread throughput** | 40.5 pairs/s | **47,334 pairs/s** | **1,168x** |
| **Rayon batch throughput (8 cores)** | 40.5 pairs/s | **202,036 pairs/s** | **4,985x** |
| **Mean latency / pair** | 24.68 ms | **0.0211 ms (21 µs)** | **1,168x** |
| **p99 latency / pair** | 99.36 ms | **0.0451 ms (45 µs)** | **2,200x** |
| **Adversarial worst-case max** | Hangs / 5,000 ms timeout | **0.323 ms** | **Un-hangable** |
| **Multi-threaded Python (`ThreadPoolExecutor`)** | Crashes (`SIGALRM` main-thread error) | **100% thread-safe (zero GIL)** | — |

### Upstream Compatibility & Correctness
* **283 / 284** unmodified upstream `huggingface/Math-Verify` test cases pass identically (in **0.19s** vs. 8.45s upstream).
* **1 deliberate bug fix** over upstream: upstream's `test_yujianll` falsely asserts `$1 - \frac{1}{\mathrm{e}}$ == $1 + \frac{1}{\mathrm{e}}$` due to a trailing-unit regex stripping `\text{e}}` and falling back to `1 == 1`. `math-verify-rs` parses both cleanly and returns `False`.
* **Additional accuracy fixes** over upstream: handles `$1/2^{99}$ != $1/2^{98}$` via exact arbitrary-precision rationals and relative-error checks (where SymPy's `evalf(chop=True)` falsely equates both to `0`), and avoids `antlr4-python3-runtime` dependency conflicts completely.

---

## Why `huggingface/Math-Verify` Was Slow

Profiling `huggingface/Math-Verify` on uncached CoT rollouts revealed:
* **94.0%** of runtime was inside `parse()`, with **74.8%** burned purely in ANTLR4's Python ATN simulator (`adaptivePredict` / `execATNWithFullContext` / `closure_`).
* `parser.py` compiled dozens of giant backtracking Python regexes across every rollout.
* `utils.py` enforced timeouts via `signal.SIGALRM` (crashing inside worker threads) or `multiprocessing.Process` spawning on Windows.

`math-verify-rs` replaces the entire stack with:
1. **Linear-time extraction & normalization (`src/extractor.rs`, `src/normalizer.rs`):** Single-pass math-environment/balanced-brace scanning + DFA regexes (`regex` crate) with priority-aware lazy short-circuiting.
2. **Bounded recursive-descent parser (`src/lexer.rs`, `src/parser.rs`):** Replaces ANTLR4 Python with hard byte, token, recursion-depth, and AST-node budgets.
3. **Tiered equivalence engine (`src/simplify.rs`, `src/numeric.rs`, `src/verifier.rs`):** Exact `BigInt`/`BigRational` folding → structural/matrix/set/interval/relation rules (including `relation_to_set` for `1 <= |z| <= 3/2`) → deterministic multi-point real & complex numerical probing for algebraic, trig, radical, and summation identities.
4. **GIL-free Rayon batch API (`parse_and_verify_batch`, `parse_batch`):** Parallelizes rollout grading across all host CPU cores with zero Python multiprocessing overhead.

---

## Quick Start

### Build from source (requires Rust + `maturin`)
```bash
uv venv .venv
uv pip install --python .venv/bin/python maturin pytest
.venv/bin/maturin develop --release
```

### Drop-in API Usage
```python
from math_verify_rs import (
    ExprExtractionConfig,
    LatexExtractionConfig,
    StringExtractionConfig,
    parse,
    parse_and_verify_batch,
    verify,
)

# Drop-in single-item API (100% thread-safe, safe inside ThreadPoolExecutor)
gold = parse(r"$\frac{\sqrt{2}}{2}$")
pred = parse(r"Therefore, the final answer is \[\boxed{\frac{1}{\sqrt{2}}}\].")
assert verify(gold, pred) is True

# High-throughput GIL-free Rayon batch API for RLVR rollouts (200k+ pairs/sec)
golds = [r"$\frac{1}{2}$", r"$x^2 + 2x + 1$", r"$\tan^2(y) + 1$"]
preds = [r"Answer: $\boxed{0.5}$", r"Answer: $(x+1)^2$", r"$\sec^2(y)$"]
rewards = parse_and_verify_batch(golds, preds)
assert rewards == [True, True, True]
```

### Running Tests & Benchmarks
```bash
# Rust unit + adversarial budget tests
cargo test --lib

# Python test suite (156 tests: upstream compat, adversarial/fuzzing, threading, batch)
.venv/bin/pytest -v tests/

# Benchmark
.venv/bin/python benches/bench_vs_upstream.py
```

---

## Repository Layout
* `src/config.rs` — Extraction/normalization/verifier configs and hard safety budgets (`BudgetConfig`)
* `src/normalizer.rs` — Linear-time port of `latex2sympy2_extended` normalization & balanced `\boxed{}` extraction
* `src/extractor.rs` — Priority-grouped single-pass LaTeX/expr/string answer extractor
* `src/lexer.rs` & `src/parser.rs` — Budget-bounded LaTeX & plain-math recursive-descent parser
* `src/ast.rs`, `src/simplify.rs`, `src/numeric.rs`, `src/verifier.rs` — AST, exact rational & matrix simplifier, real/complex prober, relation-to-set solver, and tiered equivalence verifier
* `src/pybindings.rs` — PyO3 ABI3 bindings + Rayon `parse_batch` / `parse_and_verify_batch`
* `tests/` — Upstream compatibility, adversarial/threading stress tests, and batch/API tests
* `benches/bench_vs_upstream.py` — Reproducible head-to-head benchmark harness
