# Framework Integrations (`veRL`, `TRL`, `lighteval`)

`math-verify-rs` is a pure-Rust, zero-GIL, ABI3 drop-in replacement for `huggingface/Math-Verify`.
Because it releases the Python GIL and uses Rayon internally, it never suffers from `signal.SIGALRM` main-thread crashes inside async/threaded reward servers or multi-worker trainers.

---

## 1. `veRL` (GRPO / PPO / Reinforce++ Reward Function)

Replace `math_verify` inside your custom `compute_score` or batched `RewardManager` to grade thousands of rollouts per step in milliseconds:

```python
# verl_math_reward.py
from math_verify_rs import (
    ExprExtractionConfig,
    LatexExtractionConfig,
    parse,
    parse_and_verify_batch,
    verify,
)

_EXTRACTION_CFG = [LatexExtractionConfig(boxed_match_priority=0), ExprExtractionConfig()]


def compute_score(data_source: str, solution_str: str, ground_truth: str, extra_info=None) -> float:
    """Single-sample drop-in reward function for veRL."""
    gold = ground_truth if ("$" in ground_truth or r"\boxed" in ground_truth) else f"${ground_truth}$"
    g_parsed = parse(gold, extraction_config=_EXTRACTION_CFG)
    p_parsed = parse(solution_str, extraction_config=_EXTRACTION_CFG)
    return 1.0 if verify(g_parsed, p_parsed) else 0.0


def compute_score_batch(solution_strs: list[str], ground_truths: list[str]) -> list[float]:
    """High-throughput Rayon-parallel batch reward scorer (~100k–200k pairs/s, zero GIL)."""
    golds = [g if ("$" in g or r"\boxed" in g) else f"${g}$" for g in ground_truths]
    ok = parse_and_verify_batch(golds, solution_strs, extraction_config=_EXTRACTION_CFG)
    return [1.0 if passed else 0.0 for passed in ok]
```

In your `veRL` launch config:
```yaml
custom_reward_function:
  path: verl_math_reward.py
  name: compute_score
```

---

## 2. Hugging Face `TRL` (`GRPOTrainer`)

`TRL`'s `GRPOTrainer` passes batches of `completions` and dataset columns directly to `reward_funcs`. Using `parse_and_verify_batch` grades an entire GRPO rollout batch in a single GIL-free Rayon call:

```python
from trl import GRPOConfig, GRPOTrainer
from math_verify_rs import (
    ExprExtractionConfig,
    LatexExtractionConfig,
    parse_and_verify_batch,
)

_CFG = [LatexExtractionConfig(boxed_match_priority=0), ExprExtractionConfig()]


def math_accuracy_reward(completions, solution, **kwargs) -> list[float]:
    """TRL GRPOTrainer reward function using GIL-free Rayon batch verification."""
    preds = [c[0]["content"] if isinstance(c, list) else c for c in completions]
    golds = [g if ("$" in g or r"\boxed" in g) else f"${g}$" for g in solution]
    matched = parse_and_verify_batch(golds, preds, extraction_config=_CFG)
    return [1.0 if m else 0.0 for m in matched]


trainer = GRPOTrainer(
    model="Qwen/Qwen2.5-Math-7B",
    reward_funcs=[math_accuracy_reward],
    args=GRPOConfig(output_dir="./grpo-math", num_generations=8),
    train_dataset=train_dataset,
)
trainer.train()
```

---

## 3. `lighteval` (Drop-in `math_metric` Replacement)

`math-verify-rs` exports `math_metric`, `LatexExtractionConfig`, `ExprExtractionConfig`, `StringExtractionConfig`, and `NormalizationConfig` with the same signatures as `math_verify`:

```python
from math_verify_rs import (
    ExprExtractionConfig,
    LatexExtractionConfig,
    NormalizationConfig,
    math_metric,
)

verify_fn = math_metric(
    gold_extraction_target=(LatexExtractionConfig(), ExprExtractionConfig()),
    pred_extraction_target=(
        LatexExtractionConfig(
            boxed_match_priority=0,
            normalization_config=NormalizationConfig(
                basic_latex=True,
                units=True,
                malformed_operators=True,
                nits=True,
                boxed="all",
            ),
        ),
        ExprExtractionConfig(),
    ),
    precision=6,
)

score, extracted = verify_fn(
    golds=[r"$\frac{\sqrt{2}}{2}$"],
    predictions=[r"Simplifying gives $\boxed{\frac{1}{\sqrt{2}}}$."],
)
assert score == 1.0
```

### Thread-Pool Safety

Unlike `huggingface/Math-Verify` (which uses `signal.SIGALRM` and raises `ValueError: signal only works in main thread` inside worker threads), `math-verify-rs` enforces cooperative work budgets and wall-clock deadlines inside Rust without POSIX signals:

```python
from concurrent.futures import ThreadPoolExecutor
from math_verify_rs import parse, verify

def grade_one(pair):
    gold, pred = pair
    return verify(parse(gold), parse(pred), timeout_seconds=2)

with ThreadPoolExecutor(max_workers=16) as pool:
    scores = list(pool.map(grade_one, pairs))
```
