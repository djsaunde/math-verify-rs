# `math-verify-rs`

High-speed, zero-GIL, step-bounded **pure-Rust + PyO3 (ABI3)** drop-in replacement for [`huggingface/Math-Verify`](https://github.com/huggingface/Math-Verify), built for RLVR (GRPO/PPO) post-training and large-scale LLM math evaluation — **with zero SymPy or ANTLR4 dependencies**.

---

## Benchmarks vs. `huggingface/Math-Verify`

### 1. Real-Dataset Differential Audit (5,698 pairs across 4 public benchmarks)

Audited head-to-head against `huggingface/Math-Verify 0.9.0` on **5,698 real benchmark pairs** (2,849 unique problems × positive + mismatched negative pairs via [`benches/differential_audit.py`](benches/differential_audit.py)):

| Benchmark | Pairs | Agreement with Upstream | `RS=True, UP=False` | `RS=False, UP=True` |
| :--- | :---: | :---: | :---: | :---: |
| **`HuggingFaceH4/MATH-500`** | 1,000 | **1,000 / 1,000 (100.00%)** | 0 | 0 |
| **`openai/gsm8k`** (full test split) | 2,638 | **2,634 / 2,638 (99.85%)** | 4 *(all pos — GSM8K `####` fix)* | 0 |
| **`HuggingFaceH4/aime_2024`** | 60 | **59 / 60 (98.33%)** | 1 *(pos)* | 0 |
| **`KbsdJames/Omni-MATH`** (1,000 Olympiad) | 2,000 | **1,947 / 2,000 (97.35%)** | 23 *(all pos, 0 FP)* | 30 *(incl. 2 upstream FPs)* |
| **Combined Total** | **5,698** | **5,640 / 5,698 (98.98%)** | **28 (28 pos / 0 false pos)** | **30** |

* **Wall-clock speed on 5,698 real benchmark pairs:**
  * Upstream `huggingface/Math-Verify 0.9.0`: **22.71s** (251 pairs/s)
  * `math-verify-rs` single-threaded: **0.196s** (**29,088 pairs/s**, **116x faster**)
  * `math-verify-rs` Rayon batch (8 cores): **0.055s** (**104,433 pairs/s**, **416x faster**)

### 2. Uncached CoT & Adversarial Latency (`benches/bench_vs_upstream.py` + `benches/fuzz_50k.py`)

| Metric | `huggingface/Math-Verify 0.9.0` | `math-verify-rs` (Rust + PyO3) | Speedup |
| :--- | :---: | :---: | :---: |
| **CoT single-thread throughput** | 40.5 pairs/s | **~47,000 pairs/s** | **>1,000x** |
| **CoT Rayon batch throughput (8 cores)** | 40.5 pairs/s | **~200,000 pairs/s** | **~5,000x** |
| **50,000-input fuzz pass (0 panics, 0 hangs)** | Hangs / crashes | **1.38s (36,161 pairs/s, p99 0.225 ms)** | **Un-hangable** |
| **Adversarial worst-case** (`\sum` 5-deep, 35× symbolic matrix product, `1e-2147483648`, 25k-digit int, 2k× `\[`) | Hangs / OOM / 5,000 ms timeout | **≤ 7.67 ms** | **Bounded** |
| **Multi-threaded Python (`ThreadPoolExecutor`)** | Crashes (`SIGALRM` main-thread error) | **100% thread-safe (zero GIL)** | — |

---

## Upstream Fixes Included Out-of-the-Box

In addition to matching `huggingface/Math-Verify`'s extraction and grading semantics, `math-verify-rs` ships fixes for **14 unmerged upstream community PRs** plus **RLVR reward-hacking protections**:

* **Unmerged upstream PR fixes:** scientific notation (`1.5e-3`, `6.02e23`, `#89`), ReDoS-proof $O(n)$ boxed/display-math scanning (`#92`), length-mismatched chained relations (`#95`), reversed/reordered chained relations (`1 < x < 3` vs `3 > x > 1`, `x = y = 1` vs `y = x = 1`, `#97`), absolute-value vs chained inequalities (`|x| < 1` vs `-1 < x < 1`, `#99`), symmetric `\ne` (`#101`), markdown-bold final answers (`ANSWER: **129**`, `#103`), Unicode `×`/`÷`/`−` (`#107`, `#113`), `StringExtractionConfig` word boundaries & longest-first matching (`"Berlin"` ≠ `"B"`, `#108`), deterministic non-strict variable matching (`#110`), 4+ digit European comma-decimals (`1,2345` = `1.2345`, `#114`), explicit `+` and signed leading decimals (`+0.25`, `-.25`, `#115`), and terminal GSM8K `#### <answer>` anchoring (`#117`).
* **RLVR reward-hacking & precision hardening:**
  * Rejects contradictory constant equations (`0 = 42`, `1 = 2 = 42` ≠ `42`), undefined arithmetic (`0 * (1/0)` ≠ `0`, `(1/0)^0` ≠ `1`, `1 + 1/0` ≠ `1 + 1/0`), and open-interval vs 2-point set conflation (`0 < x < 1` ≠ `\{0, 1\}`).
  * Uses algebraically independent SplitMix64 positive + negative + complex probes (`x + z` ≠ `2y`, `|x| + 1` ≠ `x + 1`, `\sqrt{x-2}^2` ≠ `x - 2`) and scale-invariant proportionality checks (`x = 1` ≠ `10^{10}x = 0`).
  * Exact arbitrary-precision `BigRational` decimal quantization (`1/2^{99}` ≠ `1/2^{98}`, `1000000000000.0` ≠ `1000000000001`, Python `2**63` ≠ `2**63 + 1`) and proper `\mathrm{e}` handling (`1 - 1/\mathrm{e}` ≠ `1 + 1/\mathrm{e}`).
  * Cooperative request-level evaluation work budgets, AST depth/BigInt/matrix-allocation caps, and honoring `parsing_timeout` / `timeout_seconds` / `raise_on_error` via `TimeoutException` without POSIX `SIGALRM`.

---

## Pure-Rust Architecture (Zero SymPy, Zero ANTLR4)

Profiling `huggingface/Math-Verify` showed **94.0%** of runtime spent inside `parse()` (**74.8%** purely in ANTLR4's Python ATN simulator), plus catastrophic backtracking regexes and `SIGALRM` thread-safety bugs.

`math-verify-rs` replaces the entire stack with:
1. **Linear-time extraction & normalization (`src/extractor.rs`, `src/normalizer.rs`):** Single-pass math-environment/balanced-brace scanning + DFA regexes (`regex` crate) with priority-aware lazy short-circuiting and cached multiple-choice matchers.
2. **Bounded recursive-descent parser (`src/lexer.rs`, `src/parser.rs`):** Replaces ANTLR4 Python with hard byte, token, recursion-depth, postfix-depth, and AST-node budgets plus lexical variable-shadowing scopes (so `\sum_{i=1}^3 i = 6` doesn't treat `i` as $\sqrt{-1}$).
3. **Tiered pure-Rust evaluation & equivalence engine (`src/simplify.rs`, `src/numeric.rs`, `src/verifier.rs`):**
   * Exact `BigInt`/`BigRational` folding, exact $n \times n$ matrix determinant/trace/rank/transpose/inverse/powers (including $A^0 = I$)
   * Structural affine `relation_to_set` solver (`1 \le |z| \le 3/2`, `x < 2x + 1`), disjointness-checked `Piecewise` (`\begin{cases}`) comparator, sets/intervals/unions/tuples
   * Native Rust calculus: exact forward-mode **dual-number differentiation** (`\frac{d}{dx}`, `\frac{d^2}{dx^2}`, `\frac{\partial}{\partial x}`) with nondifferentiability detection, **two-level asymmetric 16-point Gauss-Legendre definite integration** with convergence checking (including $\int_0^\infty$, $\int_{-\infty}^\infty$), **dual-number antiderivative checking** ($\int f(x)\,dx = F(x) + C$), and **dual-sequence incommensurate Aitken $\Delta^2$ limit evaluation** ($\lim_{x \to a^{\pm}}$, $\lim_{n \to \infty}$)
   * Algebraically independent multi-point real & complex probing for algebraic, trig, radical, and summation identities
4. **GIL-free Rayon batch API (`parse_batch`, `verify_batch`, `parse_and_verify_batch`):** Parallelizes rollout grading across all host CPU cores with zero Python multiprocessing overhead.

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
    verify_batch,
)

# Drop-in single-item API (100% thread-safe, safe inside ThreadPoolExecutor)
gold = parse(r"$\frac{\sqrt{2}}{2}$")
pred = parse(r"Therefore, the final answer is \[\boxed{\frac{1}{\sqrt{2}}}\].")
assert verify(gold, pred) is True

# High-throughput GIL-free Rayon batch API for RLVR rollouts (100k-200k+ pairs/sec)
golds = [r"$\frac{1}{2}$", r"$x^2 + 2x + 1$", r"$\int_0^\infty e^{-x}\,dx$"]
preds = [r"Answer: $\boxed{0.5}$", r"Answer: $(x+1)^2$", r"$\boxed{1}$"]
rewards = parse_and_verify_batch(golds, preds)
assert rewards == [True, True, True]
```

See [**`docs/integrations.md`**](docs/integrations.md) for copy-paste integration guides for **`veRL`**, **`TRL` (`GRPOTrainer`)**, and **`lighteval`**.

### Running Tests, Fuzzing & Benchmarks
```bash
# Rust unit + safety budget tests
cargo test --lib

# Python test suite (280 tests: upstream compat, 14 community PR fixes, Astra audit regressions, calculus/linalg/piecewise, reward-hacking, adversarial, threading, batch)
.venv/bin/pytest -v tests/

# 50,000-input fuzz pass
.venv/bin/python benches/fuzz_50k.py

# Synthetic CoT benchmark & 5,698-pair real-dataset differential audit
.venv/bin/python benches/bench_vs_upstream.py
.venv/bin/python benches/differential_audit.py --cache /tmp/audit.jsonl --upstream-python /path/to/math-verify/python
```

---

## Repository Layout
* `src/config.rs` — Extraction/normalization/verifier configs, `BudgetConfig`, and cooperative `EvalBudget`
* `src/normalizer.rs` — Linear-time port of `latex2sympy2_extended` normalization & balanced `\boxed{}` extraction
* `src/extractor.rs` — Priority-grouped single-pass LaTeX/expr/string answer extractor with cached matchers
* `src/lexer.rs` & `src/parser.rs` — Budget-bounded LaTeX & plain-math recursive-descent parser with lexical binding scopes
* `src/ast.rs`, `src/simplify.rs`, `src/numeric.rs`, `src/verifier.rs` — AST, exact rational & matrix simplifier, real/complex/dual-number/GL16/limit evaluator, structural `relation_to_set` solver, and tiered equivalence verifier
* `src/pybindings.rs` — PyO3 ABI3 bindings + Rayon `parse_batch` / `verify_batch` / `parse_and_verify_batch`
* `docs/integrations.md` — Copy-paste recipes for `veRL`, `TRL`, and `lighteval`
* `tests/` — 280 pytest tests covering upstream compat, 14 community PR fixes, Astra 6.3 security/soundness regressions, calculus/linalg, adversarial budgets, and batch/threading
* `benches/` — Head-to-head benchmark (`bench_vs_upstream.py`), 4-dataset differential audit (`differential_audit.py`), and 50k-input fuzzer (`fuzz_50k.py`)
