# math-verify-rs

A pure-Rust + PyO3 drop-in replacement for [`huggingface/Math-Verify`](https://github.com/huggingface/Math-Verify), with no SymPy or ANTLR4 dependencies.

It releases the Python GIL, uses Rayon for batch grading, and enforces step/memory budgets instead of `signal.SIGALRM` so it can run safely inside multi-threaded reward servers and RLVR training loops.

## Install

Requires a Rust toolchain and `maturin` (prebuilt wheels coming soon):

```bash
pip install maturin
git clone https://github.com/djsaunde/math-verify-rs.git
cd math-verify-rs
maturin develop --release
```

## Usage

```python
from math_verify_rs import parse, verify, parse_and_verify_batch

# Single-item drop-in API (thread-safe, zero GIL)
gold = parse(r"$\frac{\sqrt{2}}{2}$")
pred = parse(r"Therefore, the final answer is \[\boxed{\frac{1}{\sqrt{2}}}\].")
assert verify(gold, pred)

# Parallel batch API for RLVR rollouts
golds = [r"$\frac{1}{2}$", r"$x^2 + 2x + 1$", r"$\int_0^\infty e^{-x}\,dx$"]
preds = [r"Answer: $\boxed{0.5}$", r"Answer: $(x+1)^2$", r"$\boxed{1}$"]
assert parse_and_verify_batch(golds, preds) == [True, True, True]
```

See [docs/integrations.md](docs/integrations.md) for `veRL`, `TRL` (`GRPOTrainer`), and `lighteval` snippets.

## Benchmarks

Evaluated against `huggingface/Math-Verify 0.9.0` on 5,698 real pairs (positive + mismatched negative) across MATH-500, GSM8K, AIME 2024, and Omni-MATH on an 8-core x86_64 Linux machine:

| Benchmark | Pairs | Agreement with upstream |
| :--- | ---: | ---: |
| `HuggingFaceH4/MATH-500` | 1,000 | 100.00% (1,000 / 1,000) |
| `openai/gsm8k` (test) | 2,638 | 99.85% (2,634 / 2,638) |
| `HuggingFaceH4/aime_2024` | 60 | 98.33% (59 / 60) |
| `KbsdJames/Omni-MATH` (1k) | 2,000 | 97.25% (1,945 / 2,000) |
| **Total** | **5,698** | **98.95% (5,638 / 5,698)** |

* **Speed on the 5,698 pairs:** 22.71s upstream vs. **0.087s** single-threaded (~261x, 65k pairs/s) and **0.019s** Rayon batch (~1,212x, ~304k pairs/s).
* **Uncached CoT microbenchmark** (`benches/bench_vs_upstream.py`): 40.5 pairs/s upstream vs. **67.4k pairs/s** single-threaded (14.8 µs mean) and **244k pairs/s** batched (~6,000x).
* **50k fuzz run** (`benches/fuzz_50k.py`): 0 panics, 0 hangs, 0.21 ms p99, 6.7 ms worst-case across deep nesting, large exponents, nested sums, and symbolic matrix chains.

## Notable differences from `huggingface/Math-Verify`

* **No SymPy / ANTLR4:** custom Rust lexer, recursive-descent parser, exact `BigRational` arithmetic, matrix ops, relation-to-set solver, dual-number differentiation, Gauss-Legendre integration, and multi-point real/complex probing.
* **Thread-safe timeouts:** cooperative work budgets and wall-clock deadlines (`TimeoutException`) without POSIX signals.
* **Bug & soundness fixes:** includes fixes for scientific notation, reversed/absolute-value inequalities, GSM8K `####` anchors, Unicode operators, markdown-bold answers, `\mathrm{e}` parsing, and several false-positive reward-hacking cases (`0 = 42`, `0 * (1/0)`, `1/2^{99} == 1/2^{98}`, `0 < x < 1 == {0, 1}`).

## Development

```bash
cargo test --lib
pytest tests/
python benches/fuzz_50k.py
python benches/bench_vs_upstream.py
```

## License

Apache-2.0
