"""Tests covering fixes for the top 14 unmerged huggingface/Math-Verify community PRs."""

import math_verify_rs as mv
from math_verify_rs import (
    ExprExtractionConfig,
    LatexExtractionConfig,
    StringExtractionConfig,
    parse,
    verify,
)


def _check(gold: str, pred: str, expected: bool, **kwargs):
    g = parse(gold)
    p = parse(pred)
    assert verify(g, p, **kwargs) is expected, (
        f"gold={gold!r} -> {g}, pred={pred!r} -> {p}, expected={expected}"
    )


# PR #89: Scientific notation in ExprExtractionConfig & LaTeX
def test_pr89_scientific_notation():
    _check("$1500$", "The answer is 1.5e3", True)
    _check("$0.0025$", "Result: 2.5e-3", True)
    _check("$-0.00025$", "Answer: -2.5E-4", True)
    _check("$6.02 \\times 10^{23}$", "The constant is 6.02e23", True)
    _check("$100000$", "1e5", True)
    _check("$1.5e3$", "$1500$", True)
    _check("$1.5e-3$", "$\\frac{3}{2000}$", True)
    # Must NOT break Euler's number `2e - 1` or `2e` in LaTeX!
    _check("$2e - 1$", "$2\\mathrm{e} - 1$", True)
    _check("$2e - 1$", "$0.2$", False)
    _check("$2e$", "$2\\mathrm{e}$", True)
    _check("$1.5e3$", "The answer is 1.5e4", False)


# PR #92: Catastrophic backtracking in boxed display math
def test_pr92_no_catastrophic_backtracking():
    evil = "$$" + "\\boxed{" * 200 + "42" + "}" * 200 + "$$"
    res = parse(evil)
    assert res is not None
    evil2 = "\\[" + "a " * 5000 + "\\boxed{7}"
    res2 = parse(evil2)
    assert verify(parse("$7$"), res2)


# PR #95: Different-length chained relations must not crash
def test_pr95_chained_relation_length_mismatch():
    _check("$1 < x < 3$", "$1 < x$", False)
    _check("$1 < x < 3 < y$", "$1 < x < 3$", False)


# PR #97: Reversed & reordered chained relations
def test_pr97_reversed_chained_relations():
    _check("$1 < x < 3$", "$3 > x > 1$", True)
    _check("$-2 \\le x \\le 7$", "$7 \\ge x \\ge -2$", True)
    _check("$0 < x < y < 1$", "$1 > y > x > 0$", True)
    _check("$x = y = 1$", "$y = x = 1$", True)
    _check("$x = y = 1$", "$1 = x = y$", True)
    # Soundness negatives
    _check("$1 < x < 3$", "$3 > x > 2$", False)
    _check("$1 < x < 3$", "$3 \\ge x > 1$", False)
    _check("$x = y = 1$", "$x = z = 1$", False)


# PR #99: Absolute value vs chained inequality
def test_pr99_abs_vs_chained_inequality():
    _check("$|x| < 1$", "$-1 < x < 1$", True)
    _check("$-1 < x < 1$", "$|x| < 1$", True)
    _check("$|x| \\le 5$", "$-5 \\le x \\le 5$", True)
    _check("$1 > |x|$", "$1 > x > -1$", True)
    _check("$|2x - 1| \\le 3$", "$-1 \\le x \\le 2$", True)
    _check("$|x - 1| < 2$", "$-1 < x < 3$", True)
    # Negatives
    _check("$|x| < 1$", "$-1 \\le x \\le 1$", False)
    _check("$|x| < 2$", "$-1 < x < 1$", False)
    _check("$|x| < 1$", "$-1 < y < 1$", False, strict=True)


# PR #101: Ne symmetric comparison
def test_pr101_ne_symmetric():
    _check("$1 \\ne 2$", "$2 \\ne 1$", True)
    _check("$x \\ne 0$", "$0 \\ne x$", True)
    _check("$x \\ne 1$", "$x \\ne 2$", False)


# PR #103: Markdown-bold final answer
def test_pr103_markdown_bold_answers():
    _check("$129$", "ANSWER: 18\nWait, let me recalculate.\nANSWER: **129**", True)
    _check("$42$", "The final answer is **42**. I hope it is correct.", True)
    _check("$42$", "The final answer is **$42$**. I hope it is correct.", True)
    _check("$99$", "First try: 10. Final answer is **99**", True)


# PR #107: Unicode × and ÷ in plain expressions
def test_pr107_unicode_mul_div():
    _check("$12$", "3 × 4", True)
    _check("$5$", "20 ÷ 4", True)
    _check("$6$", "(3 × 4) ÷ 2", True)


# PR #108: Word-prefix false match & longest-first matching in StringExtractionConfig
def test_pr108_string_extraction_word_boundary():
    cfg = [StringExtractionConfig(strings=("A", "B", "C", "D"))]
    # "Berlin" must NOT match "B"!
    assert parse("The final answer is Berlin", extraction_config=cfg) == []
    assert parse("The final answer is Apple.", extraction_config=cfg) == []
    # Valid single-letter choices still match
    assert parse("The final answer is B.", extraction_config=cfg) == ["b", "B"]
    assert parse("The final answer is **C**", extraction_config=cfg) == ["c", "C"]
    # Longest-first prevents "AB" truncating to "A"
    cfg2 = [StringExtractionConfig(strings=("A", "AB", "B"))]
    res = parse("The final answer is AB.", extraction_config=cfg2)
    assert res[0] == "ab"


# PR #110: Deterministic non-strict variable matching
def test_pr110_deterministic_nonstrict():
    g = parse("$x + 2y$")
    p = parse("$a + 2b$")
    for _ in range(10):
        assert verify(g, p, strict=False) is True


# PR #113: Unicode minus U+2212 in plain expressions
def test_pr113_unicode_minus():
    _check("$-42$", "The answer is −42", True)
    _check("$32$", "42 − 10", True)
    _check("$-0.5$", "−.5", True)
    _check("$-42$", "The answer is 42", False)


# PR #114: Comma-decimal with 4+ digits vs thousands separator
def test_pr114_comma_decimal_4plus_digits():
    _check("$1.2345$", "The result is 1,2345", True)
    _check("$1234$", "The result is 1,2345", False)
    # Valid thousands separators still work
    _check("$1234$", "The result is 1,234", True)
    _check("$7425000$", "The result is 7,425,000", True)
    _check("$1.23$", "The result is 1,23", True)


# PR #115: Explicit '+' sign and signed leading decimals
def test_pr115_plus_sign_and_signed_leading_decimals():
    _check("$0.25$", "The answer is +0.25", True)
    _check("$-0.25$", "The answer is -.25", True)
    _check("$0.25$", "The answer is +.25", True)
    _check("$0.5$", "+1/2", True)
    _check("$-0.125$", "-.25/2", True)
    _check("$42$", "The answer is +42", True)


# PR #117: Terminal GSM8K `#### <number>` anchor at priority 50
def test_pr117_gsm8k_terminal_anchor():
    _check("$21$", "Multiply the answer by 100 = 20%.\n#### 21", True)
    _check("$21$", "Answer: 100\nActually, after checking:\n#### 21", True)
    _check("$1234.5$", "Total is $500.\n#### $1,234.50\n", True)
    # Priority-0 \boxed{} still beats priority-50 ####
    _check("$99$", "Therefore \\boxed{99}\n#### 21", True)
    # Mid-text markdown heading `#### 1. Setup` must NOT beat a final answer!
    _check("$42$", "#### 1. Setup\nWe compute 6 * 7.\nThe answer is 42.", True)
