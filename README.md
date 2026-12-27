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

### Real-Dataset Differential Audit (`MATH-500` + `Omni-MATH`)

Audited head-to-head against `huggingface/Math-Verify 0.9.0` on **2,000 real benchmark pairs** (all 500 `HuggingFaceH4/MATH-500` problems + 500 Olympiad `KbsdJames/Omni-MATH` problems, 1,000 positive + 1,000 mismatched negative pairs via `benches/differential_audit.py`):

| Dataset / Metric | Result |
| :--- | :--- |
| **`HuggingFaceH4/MATH-500` (1,000 pairs)** | **1,000 / 1,000 (100.00% exact agreement)** |
| **Combined `MATH-500` + `Omni-MATH` (2,000 pairs)** | **1,985 / 2,000 (99.25% agreement)** |
| **False positives on 1,000 negative pairs** | **0 / 1,000 (0.00%)** *(upstream had 2 false positives)* |
| **`RS=True, UP=False` (10 pairs, all positive)** | All 10 are positive ground-truth solutions where `math-verify-rs` succeeded and upstream failed (e.g. QED `\blacksquare`/`\square` markers, `982,982`, complex cube roots) |
| **`RS=False, UP=True` (5 pairs)** | 2 negative pairs where upstream falsely accepted + 3 Olympiad prose/`\begin{cases}`/`\lim` answers |
| **Wall-clock speed on 2,000 real Olympiad solutions** | Upstream **12.12s** → Rust single-thread **0.078s (155x)** → Rayon 8-core batch **0.020s (592x, 97.6k pairs/s)** |

### Upstream Unit-Test Compatibility & Correctness
* **283 / 284** unmodified upstream `huggingface/Math-Verify` unit tests pass identically (in **0.18s** vs. 8.45s upstream).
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
3. **Tiered pure-Rust evaluation & equivalence engine (`src/simplify.rs`, `src/numeric.rs`, `src/verifier.rs`):**
   * Exact `BigInt`/`BigRational` folding, exact $n \times n$ matrix determinant/trace/rank/transpose/inverse/powers
   * Structural set/interval/union/piecewise (`\begin{cases}`) and relation-to-set (`1 <= |z| <= 3/2`) solvers
   * Native Rust calculus: exact forward-mode **dual-number differentiation** (`\frac{d}{dx}`, `\frac{d^2}{dx^2}`, `\frac{\partial}{\partial x}`), **16-point composite Gauss-Legendre definite integration** (including improper infinite bounds $\int_0^\infty$, $\int_{-\infty}^\infty$), **dual-number antiderivative checking** for indefinite integrals ($\int f(x)\,dx = F(x) + C$), and **geometric + Aitken $\Delta^2$ limit evaluation** ($\lim_{x \to a^{\pm}}$, $\lim_{n \to \infty}$)
   * Deterministic multi-point real & complex probing for algebraic, trig, radical, and summation identities — **zero SymPy dependency, zero Python escape hatches**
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
golds = [r"$\frac{1}{2}$", r"$x^2 + 2x + 1$", r"$\int_0^\infty e^{-x}\,dx$"]
preds = [r"Answer: $\boxed{0.5}$", r"Answer: $(x+1)^2$", r"$\boxed{1}$"]
rewards = parse_and_verify_batch(golds, preds)
assert rewards == [True, True, True]
```

### Running Tests & Benchmarks
```bash
# Rust unit + adversarial budget tests
cargo test --lib

# Python test suite (236 tests: upstream compat, calculus/linalg/piecewise, reward-hacking, adversarial/fuzzing, threading, batch)
.venv/bin/pytest -v tests/

# Synthetic CoT benchmark & real MATH-500 / Omni-MATH differential audit
.venv/bin/python benches/bench_vs_upstream.py
.venv/bin/python benches/differential_audit.py --cache /tmp/audit.jsonl --upstream-python /path/to/math-verify/python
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
