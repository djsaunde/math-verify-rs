"""Blocking regression tests for every P0, P1, and P2 finding from the GPT-6.3-Astra audit."""

import time
import pytest

from math_verify_rs import (
    ExprExtractionConfig,
    LatexExtractionConfig,
    TimeoutException,
    math_metric,
    parse,
    parse_batch,
    verify,
    verify_batch,
)


def L(s: str):
    return parse(
        f"${s}$",
        extraction_config=[LatexExtractionConfig()],
        fallback_mode="no_fallback",
    )


def V(g: str, p: str, **kwargs) -> bool:
    return verify(L(g), L(p), **kwargs)


# --- P0 Critical regressions ---

def test_p0_01_independent_symbolic_probes():
    assert V("x+z", "2y") is False
    assert V("x-2y+z", "0") is False
    assert V("x+z", "2y", strict=False) is False
    # Genuine identities still hold
    assert V("(x+y)^2", "x^2 + 2xy + y^2") is True


def test_p0_02_signed_and_domain_probing():
    assert V("|x|+1", "x+1") is False
    assert V(r"\sqrt{x^2}+1", "x+1") is False
    assert V(r"\sqrt{x-2}^2", "x-2") is False
    assert V("x<0", "|x|<0") is False


def test_p0_03_contradictory_equation_unwrapping():
    assert V("42", "0=42") is False
    assert V("42", "1=2=42") is False
    # Valid constant identity & valid assignment still work
    assert V("42", "20+22=42") is True
    assert V("42", "x=42") is True


def test_p0_04_proportionality_scale_invariant():
    assert V("x=1", "10000000000x=0") is False
    assert V("x=1", "10000000000x=10000000000") is True


def test_p0_05_sum_prod_overflow_safe():
    t0 = time.perf_counter()
    assert V("0", r"\sum_{k=-1}^{\infty}1") is False
    assert (time.perf_counter() - t0) < 0.2


def test_p0_06_decimal_i32_min_exponent_safe():
    t0 = time.perf_counter()
    p = parse("1e-2147483648")
    assert verify(L("1"), p) is False
    assert (time.perf_counter() - t0) < 0.2


def test_p0_07_nested_sum_work_budget():
    t0 = time.perf_counter()
    s = r"\sum_{k=0}^{256}" * 5 + "1"
    assert V("0", s) is False
    assert (time.perf_counter() - t0) < 0.5


def test_p0_08_symbolic_matrix_power_bounded():
    t0 = time.perf_counter()
    m = r"\begin{pmatrix}a&b\\c&d\end{pmatrix}"
    expr = "*".join([m] * 30)
    _ = L(expr)
    assert (time.perf_counter() - t0) < 0.5


def test_p0_09_nan_and_zoo_not_erased():
    assert V("0", "0*(1/0)") is False
    assert V("1", "(1/0)^0") is False
    assert V("1+1/0", "1+1/0") is False


# --- P1 High-severity regressions ---

def test_p1_01_02_03_relation_to_set_soundness():
    assert V("x+x(x-1)(x-2)(2x+3)>0", r"(0,\infty)") is False
    assert V("x<2x+1", r"(-1,\infty)") is True
    assert V("|x|>0", r"(-\infty,\infty)") is False
    assert V("|x|>0", r"(-\infty,0)\cup(0,\infty)") is True


def test_p1_04_open_interval_not_finite_set():
    assert V("(1,3)", r"\{1,3\}") is False
    assert V("0<x<1", r"\{0,1\}") is False


def test_p1_05_nonstrict_single_bijection_and_capture_avoiding():
    assert V(r"\langle x,x\rangle", r"\langle a,b\rangle", strict=False) is False
    assert V(r"\langle x,x\rangle", r"\langle a,a\rangle", strict=False) is True
    assert V("k+3", r"y+\sum_{k=1}^{2}y", strict=False) is False


def test_p1_06_strict_symbols_and_no_anagrams():
    assert V("x_1", "X_1") is False
    assert V(r"\Delta", r"\delta") is False
    assert V(r"\text{abc}", "bca") is False
    assert V(r"\text{odd}", "odd") is True


def test_p1_07_symbol_vs_algebra_and_calculus():
    assert V("x", "x+x-x") is True
    assert V("x", r"\frac{d}{dx}\frac{x^2}{2}") is True
    assert V(r"\int x\,dx", "x^2/2") is True
    assert V(r"\int 1\,dx", "x") is True


def test_p1_08_undefined_func_nonseparable():
    assert V("f(x,y)+f(0,0)", "f(x,0)+f(0,y)") is False
    assert V("f(x,y)+f(x,y)", "2f(x,y)") is True


def test_p1_09_sum_index_i_shadows_imaginary():
    assert V(r"\sum_{i=1}^{3}i", "6") is True
    assert V(r"\sum_{i=1}^{3}i", "3i") is False


def test_p1_10_percentage_consistency_and_fallback():
    assert V(r"100\%", "1") is True
    assert V(r"100\%", "1.0") is True
    assert V(r"28\%", "28") is True
    assert V(r"28\%", "28/100") is True
    assert verify(parse("0.5%"), parse("0.5")) is False


def test_p1_11_large_float_exact_quantization():
    assert V("1000000000000.0", "1000000000001") is False
    assert V("1000000000000.0", "1000000000000") is True


def test_p1_12_definite_integral_divergent_and_step():
    assert V(r"\int_{-1}^{1}\frac{1}{x}\,dx", "0") is False
    assert V(r"\int_0^1\lfloor x+0.001\rfloor\,dx", "0") is False
    # Smooth convergent integrals still pass
    assert V(r"\int_0^1 x^2\,dx", r"\frac{1}{3}") is True


def test_p1_13_limits_oscillatory_onesided_divergent():
    assert V(r"\lim_{x\to 0}\cos(2\pi/x)", "1") is False
    assert V(r"\lim_{x\to 0}\exp(1/x)", "0") is False
    assert V(r"\lim_{x\to 0^+}\frac{1}{x}", r"\infty") is True
    assert V(r"\lim_{x\to 0}\frac{\sin x}{x}", "1") is True


def test_p1_14_nondiff_and_step_antideriv():
    assert V(r"\int 2x\,dx", r"x^2+\lfloor x\rfloor") is False


def test_p1_15_matrix_power_zero():
    A = r"\begin{pmatrix}2&3\\4&5\end{pmatrix}"
    I = r"\begin{pmatrix}1&0\\0&1\end{pmatrix}"
    assert V(A + "^0", "1") is False
    assert V(A + "^0", I) is True


def test_p1_16_piecewise_positional_and_strict_cond():
    a = r"\begin{cases}1&x>0\\2&x>1\end{cases}"
    b = r"\begin{cases}2&x>1\\1&x>0\end{cases}"
    assert V(a, b) is False
    assert V(a, a) is True


def test_p1_17_plain_extraction_no_numeric_prefix():
    p1 = parse("2+3e4", extraction_config=[ExprExtractionConfig()])
    assert verify(L("30002"), p1) is True
    p2 = parse("1e3+2", extraction_config=[ExprExtractionConfig()])
    assert verify(L("1002"), p2) is True
    p3 = parse("Answer: 1+2=3")
    assert verify(L("3"), p3) is True
    assert verify(parse("42"), parse("42+1%")) is False


def test_p1_18_timeouts_honored():
    with pytest.raises(TimeoutException):
        parse("$1$", parsing_timeout=0, raise_on_error=True)
    with pytest.raises(TimeoutException):
        verify(L("1"), L("1"), timeout_seconds=0, raise_on_error=True)
    assert parse("$1$", parsing_timeout=0, raise_on_error=False) == []
    assert verify(L("1"), L("1"), timeout_seconds=0, raise_on_error=False) is False


# --- P2 & P3 regressions ---

def test_p2_01_02_depth_and_bigint_budgets():
    assert L("1" + "!" * 2000) == []
    assert L("9" * 2000) == []
    p = parse("9" * 20000, fallback_mode="no_fallback")
    assert p == []


def test_p2_03_05_06_numeric_edge_cases():
    assert V("(-1)^{2147483648}", "-1") is False
    assert V("(-1)^{2147483648}", "1") is True
    assert V(r"\exp(1000)", r"\infty") is False
    assert V(r"\ln(0)", r"-\infty") is False
    assert V(r"\cbrt{-8}+i", "-2+i") is True


def test_p2_09_10_11_lexer_and_markdown():
    assert V("2⁴", "2") is False
    assert V("2⁴", "16") is True
    assert V(r"\{1,234\}", "1234") is False
    assert V(r"\{1,234\}", r"\{1, 234\}") is True
    assert verify(L("8"), parse("**2** 3")) is False
    res = parse("Answer: $7$\n#### **$42$**", extraction_config=[LatexExtractionConfig()])
    assert verify(L("42"), res) is True


def test_p2_12_13_pybindings_and_metric():
    assert verify(2**63, 2**63 + 1) is False
    assert verify(2**63, 2**63) is True
    cfg = LatexExtractionConfig()
    assert cfg.normalization_config.basic_latex is True
    assert verify_batch([L("1"), L("2")], [L("1"), L("3")]) == [True, False]
    # Empty predictions must not crash math_metric
    score, _ = math_metric()(["1"], [])
    assert score == 0.0


def test_p3_01_linear_unmatched_delimiters():
    t0 = time.perf_counter()
    _ = parse(r"\[" * 5000)
    assert (time.perf_counter() - t0) < 0.2


def test_astra_round2_edge_cases():
    # P0-02: sum/prod only forces integer domain on bound variables, not body variables
    assert V("x", r"\sum_{i=1}^{1}|x|") is False
    # P0-03: contradictory intermediate step in assignment chain vs scalar
    assert V("42", "x=0=42") is False
    # P0-04: large-offset equations
    assert V("x=1000000000000", "x=1000000000001") is False
    assert V("x=1000000000000", "x=1000000000000") is True
    # P0-09: nested infinity * 0 and fallback override on 1/0
    assert V("0", r"0*(\infty+1)") is False
    assert verify(parse(r"$\frac{1}{0}$"), parse(r"$\frac{1}{0}$")) is False
    # P1: undefined-function equations preserve function identity
    assert V("f(x)=0", "g(x)=0") is False
    assert V("f(x)=0", "f(x)=0") is True
    # P1: compound decimal exact rounding at 1e12
    assert V("1000000000000.0+1", "1000000000000") is False
    # P1: piecewise `otherwise` must stay terminal
    a = r"\begin{cases}1&x>0\\2&\text{otherwise}\end{cases}"
    b = r"\begin{cases}2&\text{otherwise}\\1&x>0\end{cases}"
    assert V(a, b) is False
    # P1: whole-line divergent symmetric integral rejected
    assert V(r"\int_{-\infty}^{\infty}\frac{x}{1+x^2}\,dx", "0") is False
    # P1: finite plateau limit not misclassified as infinity
    assert V(r"\lim_{x\to 0}\frac{1}{x^2+10^{-20}}", r"\infty") is False


def test_astra_round3_frontend_and_math_regressions():
    # Pass A #1: valid spaced exponentiation vs markdown bold
    assert verify(L("8"), parse("2 ** 3", [ExprExtractionConfig()])) is True
    assert verify(L("8"), parse("**2** 3", [ExprExtractionConfig()])) is False

    # Pass A #2, #3, #4: nested shorthand frac, \sqrt\pi, 1 + sqrt(9)
    assert verify(
        L(r"\frac{1}{6}"),
        parse(r"$\frac{\frac12}{3}$", [LatexExtractionConfig()], fallback_mode="no_fallback"),
    ) is True
    assert V(r"\sqrt\pi", r"\sqrt{\pi}") is True
    assert V("1 + sqrt(9)", "4") is True

    # Pass A #5, #6, #7: fractional limit point, 2|x|, align environment
    assert V(r"\lim_{x\to 1/2} x", r"\frac{1}{2}") is True
    assert V(r"\lim_{x\to 1/2^+} x", r"\frac{1}{2}") is True
    assert V("2|x|", r"2 \cdot |x|") is True
    assert V(r"\begin{align}x&=1\end{align}", "x=1") is True
    assert V(r"\begin{align*}x&=2+3\\&=5\end{align*}", "5") is True

    # Pass A #8, #9: units "cm 2" and tab before decimal
    assert V("5 cm 2", "5") is True
    assert V("1+\t.25", "1.25") is True

    # Pass B #2: atomic decimal vs symbolic derivative
    assert V("1.0", r"\frac{d}{dx} x") is True
    assert V("1.0", "x") is False

    # Pass B #3: exact exponentiation inside 4096-bit budget
    assert V("2^{2050}", "4^{1025}") is True

    # Pass B #4: indefinite integrals under strict=False vs strict=True
    assert verify(L(r"\int x\,dx"), L(r"\int y\,dy"), strict=False) is True
    assert verify(L(r"\int x\,dx"), L(r"\int y\,dy"), strict=True) is False
    assert verify(L(r"\int x\,dx"), L(r"\int (y+x)\,dy"), strict=False) is False

    # Pass B #5: constant step function in antiderivative allowed, variable step rejected
    assert V(r"\int 1\,dx", r"x + \lfloor\pi\rfloor") is True
    assert V(r"\int 2x\,dx", r"x^2 + \lfloor x\rfloor") is False

    # Pass B #7: slow geometric limit at infinity
    assert V("0", r"\lim_{x\to\infty} \frac{1}{\sqrt{x}}") is True

    # Pass B #8: Gamma(171) / 170! without intermediate overflow
    assert V("1", r"\frac{\Gamma(171)}{170!}") is True

    # Pass B #9, #10, #12: singleton interval, union merge, tiny slope
    assert V("2x=2", r"\{1\}") is True
    assert V("[0,2]", r"[0,1] \cup [1,2]") is True
    assert V("[0,2]", r"[0,1) \cup (1,2]") is False
    assert V(r"\frac{x}{10^{13}} > 0", r"(0, \infty)") is True

    # Pass B #15: non-strict bijection preserves positional tuple matching
    assert verify(L("(x, y, z)"), L("(c, b, a)"), strict=False) is True
    assert verify(L("(x, x)"), L("(a, b)"), strict=False) is False


def test_astra_round4_panics_and_frontend_corruption():
    # P0-01: UTF-8 slicing panic on emoji before tail expr with `**`
    assert verify(L("8"), parse("🙂$1$ 2**3")) is True
    # P0-02: overlapping inline bracket spans panic
    res = parse(" [1] [2] ")
    assert len(res) >= 1
    # P0-03: oversized timeout raises ValueError instead of Instant::add panic
    with pytest.raises(ValueError):
        parse("1", parsing_timeout=2**63 - 1)
    with pytest.raises(ValueError):
        verify(1, 1, timeout_seconds=2**63 - 1)
    # P0-04: `\text{OR}` / `\text{AND}` must NOT merge into thousands-separated integer 1234
    assert verify(L("1234"), parse(r"$1\text{OR}234$")) is False
    assert verify(L("1, 234"), parse(r"$1\text{OR}234$")) is True
    assert verify(L("1, 234"), parse(r"$1\text{AND}234$")) is True
    # P0-05: `2\mathrm{i}` / `2\text{i}` must preserve imaginary unit `i`
    assert verify(L("2"), parse(r"$2\mathrm{i}$")) is False
    assert verify(L("2i"), parse(r"$2\mathrm{i}$")) is True
    assert verify(L("2i"), parse(r"$2\text{i}$")) is True
    # P0-06: `1+2,345` must NOT truncate to 1+2=3
    assert verify(L("3"), parse("1+2,345")) is False
    assert verify(L("2346"), parse("1+2,345")) is True
    # P0-07 & P1-25: align rows with trailing tokens or `\\y`
    assert verify(L("x=1"), parse(r"$\begin{align}x&=1,2\end{align}$")) is False
    assert parse(r"$\begin{align}x&=1\\y&=2\end{align}$", fallback_mode="no_fallback") != []
    # P0-08: multi-digit Unicode superscripts
    assert verify(L("4096"), parse("$2¹²$", fallback_mode="no_fallback")) is True
    # P1-13: GSM8K fast path honors extraction_config
    assert parse("#### 42", extraction_config=[]) == []
    # P1-17: >6 connected LaTeX atoms not truncated
    assert verify(L("1,2,3,4,5,6,7"), parse("$1$ and $2$ and $3$ and $4$ and $5$ and $6$ and $7$")) is True
    # P1-28: mathematical prime `f'(x)` preserved
    assert V("f'(x)", "f(x)") is False
    assert V("f'(x)", "f'(x)") is True
    # P1-21, P1-22, P1-23, P1-24, P1-29, P1-30, P1-31, P1-34, P1-42, P1-43, P1-44
    assert V(r"\frac\pi2", r"\frac{\pi}{2}") is True
    assert V(r"\frac x y", r"\frac{x}{y}") is True
    assert V(r"\sqrt\frac{1}{2}", r"\frac{1}{\sqrt{2}}") is True
    assert V(r"\sqrt(1+(2))", r"\sqrt{3}") is True
    assert V("5 cm  2", "5") is True
    assert V(r"5\text{cm}^{2}", "5") is True
    assert V(r"\lim_{\theta\to 0}\theta", "0") is True
    assert V(r"\frac{d}{dx}|x|", r"\frac{x}{|x|}") is True
    assert V(r"\lbrack 1,234\rbrack", "[1, 234]") is True
    assert V(r"2\frac{3}{2}", "3") is True
    assert V(r"2\phantom{3}", "2") is True
    # P1-48, P1-50, P2-02: Python binding safety
    class WrongInt(int):
        def __str__(self):
            return "99"
    assert verify(WrongInt(1), 99) is False
    assert verify(WrongInt(1), 1) is True
    with pytest.raises(TypeError):
        parse_batch("123")


def test_astra_round4_math_soundness_p0s():
    # Equations & chains
    assert V("x=2", "x=1=2") is False
    assert V("1", "x-x=1") is False
    assert V("42", r"\frac{1}{0}=42") is False
    assert V("2", r"\sqrt{-1}=2") is False
    assert V("5", "e=5") is False
    assert V("5", "i=5") is False
    assert V("|x|=1", r"\{1\}") is False
    assert V("|x|=1", r"\{-1,1\}") is True
    assert verify(L(r"\{1\}"), L("2x=2"), allow_set_relation_comp=True) is True
    assert verify(L(r"\{2\}"), L("2x=2"), allow_set_relation_comp=True) is False
    assert V(r"\{2\}", r"\{x=1=2\}") is False
    assert V("f(x)=0", "f(-x)=0") is False
    assert V("0<f(x)<1", "0<g(x)<1") is False
    assert V("x=10000000000", "x+1=10000000000") is False
    assert V("1=1", r"0=\frac{1}{10^{13}}") is False
    assert V("x>0", r"\frac{x}{10^{13}}>0") is True
    # Non-strict renaming & unordered sets
    assert verify(L(r"\text{odd}"), L(r"\text{even}"), strict=False) is False
    assert verify(L(r"\{(x,1),(y,2)\}"), L(r"\{(y,2),(x,1)\}"), strict=False) is True
    # Exact BigRational interval endpoints at 2^53
    assert V("[9007199254740992, 9007199254740993]", r"\{9007199254740992\}") is False
    assert V(
        r"[0, 9007199254740992] \cup [9007199254740993, 9007199254740994]",
        "[0, 9007199254740994]",
    ) is False
    assert V("9007199254740992 < x < 9007199254740993", r"\emptyset") is False
    assert V("[0,1]", r"[0,1) \cup \{1\}") is True
    assert V(r"\{1,2\}", r"[1,1] \cup [2,2]") is True
    assert V("[x,x]", r"\{x\}") is True
    # Probing, complex, Gamma, underflow, limits, derivatives, matrices
    assert V("x", "|x+5|-5") is False
    assert V("0", r"\max(0, x-5)") is False
    assert V("x=0", r"\text{Re}(x)=0") is False
    assert V(r"|\text{Im}(x)+\text{Im}(y)|", r"|\text{Im}(x)|+|\text{Im}(y)|") is False
    assert V("0", r"\int_0^{\text{Im}(x)} 1\,dt") is False
    assert V("n*i", r"\sum_{k=1}^{n} i") is True
    assert V("1.0", "i*(-i)") is True
    assert V("x", r"|x| + \sum_{x=1}^{1}\sum_{k=1}^{x} 0") is False
    assert V("0", r"\exp(-800)\exp(400)\exp(400)") is False
    assert V("1", r"\exp(-800)\exp(400)\exp(400)") is True
    assert V("10000000000000000.0", r"\max(10000000000000002, 0)") is False
    assert V("1", r"\frac{\Gamma(-1)}{\Gamma(-1)}") is False
    assert V("0", r"10^{308}\Gamma(-171.5)") is False
    assert V("0", r"\lim_{x\to 0}\frac{1-\cos(x)}{x^2}") is False
    assert V(r"\frac{1}{2}", r"\lim_{x\to 0}\frac{1-\cos(x)}{x^2}") is True
    assert V("0", r"\lim_{x\to 0}\frac{\text{sign}(x)}{100000}") is False
    assert V(r"\infty", r"\lim_{x\to\infty} 10^{308}") is False
    assert V("0", r"\frac{d}{dx}\left(\frac{x}{10^{200}}\cdot 10^{200}\right)") is False
    assert V("1", r"\frac{d}{dx}\left(\frac{x}{10^{200}}\cdot 10^{200}\right)") is True
    assert V("0", r"\sum_{x=0}^{0}\frac{d}{dx}\max(x,-x)") is False
    assert V(r"\frac{3500}{3}", r"\sum_{x=0}^{0}\frac{d^2}{dx^2}|x|") is False
    assert V(r"\int 1\,dx", r"x \bmod 10") is False
    assert V("x=0", r"x + 0 \cdot \lim_{t\to\infty} t = 0") is False
    assert V("1", r"\det\begin{pmatrix}1\end{pmatrix}") is True


def test_astra_round5_regressions():
    # Pass A #1: multiple \boxed{} separated by OR must not merge into thousands integer
    res_boxed = parse(r"$\boxed{1}\text{OR}\boxed{234}$")
    assert verify(L("1234"), res_boxed) is False
    assert verify(L("1, 234"), res_boxed) is True

    # Pass A #2: plain-mode multi-digit Unicode superscripts & negative Unicode superscripts
    assert verify(L("4096"), parse("2¹²")) is True
    assert verify(L("2"), parse("2¹²")) is False
    assert verify(L("1/4096"), parse("$2⁻¹²$", fallback_mode="no_fallback")) is True
    assert verify(L("4096"), parse("$2⁻¹²$", fallback_mode="no_fallback")) is False
    assert verify(L("1/4096"), parse("2⁻¹²")) is True

    # Pass A #3: plain-mode parenthesized thousands separator vs LaTeX interval/pair
    assert verify(L("2468"), parse("2*(1,234)")) is True
    assert verify(L("1234"), parse("$(1,234)$", fallback_mode="no_fallback")) is False

    # Pass A #4: bold single-letter math variable must not be stripped as a unit
    assert verify(L("2"), parse(r"$2\mathbf{x}$")) is False
    assert verify(L("2x"), parse(r"$2\mathbf{x}$")) is True

    # Pass A #5: \mathrm{e} must not merge into scientific notation `2e+1`
    assert verify(L("20"), parse(r"$2\mathrm{e}+1$")) is False
    assert verify(L("2*e+1"), parse(r"$2\mathrm{e}+1$")) is True
    assert verify(L(r"1-\frac{1}{e}"), parse(r"$1-\frac{1}{\mathrm{e}}$")) is True

    # Pass A #6: int subclass overriding to_bytes / bit_length must use C-level int value
    class SpoofInt(int):
        def to_bytes(self, *args, **kwargs):
            return b"\x01"

        def bit_length(self):
            return 1

    big = 1 << 80
    spoof = SpoofInt(big)
    assert verify(spoof, 1) is False
    assert verify(spoof, big) is True
    expr_one = L("1")[0]
    expr_big = L(str(big))[0]
    assert (expr_one == spoof) is False
    assert (expr_big == spoof) is True

    # Pass B #8: chained extra constraints and non-chain systems
    assert V("x=2", "x=y=2") is False

    # Pass B #9: x/x=2, |x|=-1, ln(0)=42, \text{e}=5 must NOT unwrap to RHS
    assert V("2", r"\frac{x}{x}=2") is False
    assert V("-1", "|x|=-1") is False
    assert V("42", r"\ln(0)=42") is False
    assert V("5", r"\text{e}=5") is False

    # Pass B #12: large-constant offset equations with nonlinear LHS
    assert V("x^2=10000000000", "x^2+1=10000000000") is False
    assert V("x^2-10000000000=0", "x^2+1-10000000000=0") is False
    assert V("x^2+10000000000", "x^2+1+10000000000") is False
    assert V("x^2=10000000000", "x^2=10000000000") is True

    # Pass B #13: undefined-function proportionality preserves argument identity
    assert V("f(0)=10", "f(1)=20") is False
    assert V("f(0)=10", "2f(0)=20") is True

    # Pass B #14: mixed-sign probing still fires when an integer-bound variable is present
    assert V(r"\sum_{k=1}^{n}|x+y|", "n(|x|+|y|)") is False
    assert V(r"\sum_{k=1}^{n}(x+y)", "n(x+y)") is True

    # Pass B #17: exp product combining in complex, power, and derivative evaluators
    assert V("0", r"i\exp(-800)\exp(400)\exp(400)") is False
    assert V("i", r"i\exp(-800)\exp(400)\exp(400)") is True
    assert V("1", r"\exp(-800)\exp(400)^2") is True
    assert V("1", r"\frac{d}{dx}\left(x\exp(-800)\exp(400)\exp(400)\right)") is True

    # Pass B #18: two-sided jump discontinuity at large offset rejected
    assert V("100000", r"\lim_{x\to 0}(100000+\text{sign}(x))") is False

    # Pass B #19: domain-invalid tail at infinity rejected
    assert V("1", r"\lim_{x\to\infty}\text{sign}(\sqrt{2000-x})") is False

    # Pass B #22: `0 * lim_{t->0} t` evaluates to 0 while `0 * lim_{t->oo} t` is rejected
    assert V("0", r"0\cdot\lim_{t\to 0}t") is True
    assert V("0", r"0\cdot\lim_{t\to\infty}t") is False


def test_astra_round6_regressions():
    from decimal import Decimal
    from math_verify_rs import StringExtractionConfig

    # Pass A P0-01..05: linear time on pathological scanner inputs
    t0 = time.perf_counter()
    _ = parse(r"\(" * 5000)
    _ = parse(r"\boxed{" * 5000)
    _ = parse("$" + "x" * 2000 + r"\begin{matrix}" + "\n" * 2000 + "$")
    _ = parse("####\n" + "$1$ " * 500 + " " * 2000)
    assert (time.perf_counter() - t0) < 0.5

    # Pass A P0-06: degree notation inside trig functions vs standalone degrees
    assert V(r"\sin(30^\circ)", r"\frac{1}{2}") is True
    assert V(r"\cos(60^\circ)", r"\frac{1}{2}") is True
    assert V(r"30^\circ", "30") is True

    # Pass A P0-07..12: separated minus, plain ops, space thousands, decimal commas, boxed percent, dedup percent
    assert verify(L("-42"), parse("Final answer is - 42")) is True
    assert verify(L("6"), parse("2·3")) is True
    assert verify(L("120"), parse("5!")) is True
    assert verify(L("50%"), parse(r"50\%")) is True
    assert verify(L("1239"), parse("1 234 + 5")) is True
    assert verify(L("3.5"), parse("1+2,5")) is True
    assert verify(L("50%"), parse(r"$\boxed{50}\%$")) is True
    assert verify(L("0.5"), parse(r"$\boxed{50}\%$")) is True
    assert verify(L("0.5"), parse(r"$50\%$ percent")) is True
    assert verify(L("0.005"), parse(r"$50\%$ percent")) is False

    # Pass A P0-13..20 & P1-04: bold vars, conjugate, unicode division slash, aligned equations, incomplete connected, choices
    assert verify(L("2A"), parse(r"$2\mathbf{A}$")) is True
    assert verify(L("2"), parse(r"$2\mathbf{A}$")) is False
    assert verify(L("-i"), parse(r"$\overline{i}$")) is True
    assert verify(L("i"), parse(r"$\overline{i}$")) is False
    assert verify(L("3"), parse("$6∕2$")) is True
    assert verify(L("12"), parse("$6∕2$")) is False
    assert parse(r"$1$ and $\zzz$", [LatexExtractionConfig()], fallback_mode="no_fallback") == []
    assert V(r"\begin{aligned}x&=1\\y&=2\end{aligned}", "y=2") is False
    assert parse("choice A B", [StringExtractionConfig()], fallback_mode="no_fallback") == ["b"]

    # Pass A P0-21, P1-05, P1-06: Decimal precision, bool consistency, nested list mutation snapshot
    expr_2p53 = L("9007199254740992")[0]
    dec_plus1 = Decimal("9007199254740993")
    assert (expr_2p53 == dec_plus1) is False
    assert verify(expr_2p53, dec_plus1) is False
    expr_one = L("1")[0]
    assert (expr_one == True) is False  # noqa: E712
    assert verify(expr_one, True) is False

    row = []

    class Mutator:
        def __str__(self):
            row.clear()
            return "0"

    row.extend([Mutator(), 7])
    assert verify_batch([row], [7]) == [True]

    # Pass B P0-06, P0-11, P0-13..18, P0-36: probing ranges, percent bounds, complex branches, exact floor/sign, piecewise
    assert V(r"\max(0, x-16)", "0") is False
    assert V(r"\max(6, f(x))", "6") is False
    assert V(r"x \le 28\%", r"x \le 28") is False
    assert V(r"x \le 28\%", r"x \le 0.28") is True
    assert V(r"2\cdot(\exp(2\pi i))^{1/2}", "-2") is False
    assert V(r"2\cdot(\exp(2\pi i))^{1/2}", "2") is True
    assert V(r"\cbrt{-1 + 10^{-15} i}", "-1") is False
    assert V(r"\arg(0)", "0") is False
    assert V(r"\text{sign}(\exp(-800))", "0") is False
    assert V(r"\text{sign}(\exp(-800))", "1") is True
    assert V(r"\lfloor 29\% \cdot 100 \rfloor", "28") is False
    assert V(r"\lfloor 29\% \cdot 100 \rfloor", "29") is True
    pw1 = r"\begin{cases}1 & x \le \pi \\ 2 & x > \pi - 10^{-20}\end{cases}"
    pw2 = r"\begin{cases}2 & x > \pi - 10^{-20} \\ 1 & x \le \pi\end{cases}"
    assert V(pw1, pw2) is False

    # Round-7 diff regressions:
    # Multi-group thousands & thousands+decimal in plain expressions
    assert verify(L("1000001"), parse("1+1,000,000")) is True
    assert verify(L("1235.5"), parse("1+1,234.5")) is True
    # Boxed compound expression followed by percent keeps grouping
    assert verify(L("0.03"), parse(r"$\boxed{1+2}\%$")) is True
    assert verify(L("1.02"), parse(r"$\boxed{1+2}\%$")) is False
    # Unclosed outer box still recovers balanced inner box
    assert verify(L("42"), parse(r"\boxed{broken \boxed{42}")) is True
    # MathExpr.__eq__ rejects Python containers
    assert (L("1")[0] == [1]) is False
    assert (L("1")[0] == (1,)) is False
    assert (L("1")[0] == "1") is False
    # Outer additive constant does not trigger hyperbolic overflow
    assert V(r"1000 + \tanh(x)", r"1000 + \frac{\sinh(x)}{\cosh(x)}") is True

    # Round-8 diff regressions:
    assert V(r"\sqrt{(100-x)^2}", "100-x") is False
    assert verify(L("12"), parse(r"$\boxed{1,200}\%$")) is True
    assert verify(L("0.5"), parse(r"$\boxed{x=50}\%$")) is True
    assert verify(L("42"), parse(r"\boxed{broken \boxed{\boxed{42}}")) is True
    assert V(r"x^{2}_{m\cdot u}", r"x^{2}_{\mu}") is False

    # Round-9 diff regressions:
    assert V(r"\sqrt{1000+x^2}", r"\sqrt{1000+x^2}+\max(0, 10-|x-50|)") is False
    assert V(r"\sqrt{1000+x^2}+\tanh(x)", r"\sqrt{1000+x^2}+\frac{\sinh(x)}{\cosh(x)}") is True
    assert V("2", r"\sin^2(x_{mn})+\cos^2(x_{mn})=2") is False
    assert verify(L("0.03"), parse(r"$\boxed{\sum_{k=1}^{2}k}\%$")) is True
    assert verify(L("1, 0.02"), parse(r"$\boxed{1,2}\%$")) is False

    # Round-10 diff regressions: max scale always retained & tanh never weakens threshold probes
    assert V(r"\max(1000, x)", r"\max(1000, \max(x, 810 + x/5))") is False
    assert V(r"\max(300, x)", r"\max(300, \tanh(x))") is False

    # Round-11 diff regressions: positive overflow tracking & smallest-3-plus-max scale retention
    assert V(r"\exp(\sin(x)) + \sqrt{50 - x^2/8}^2", r"\exp(\sin(x)) + 50 - x^2/8") is False
    poly_p = r"(x^2/8 - 50)(x^2/4 - 6400)(x^2 + 800)(x^2 + 1600)(x^2 + 3200)"
    assert V(rf"\sqrt{{{poly_p}}}^2", poly_p) is False

    # Round-12 diff regressions: fail-closed asymmetric overflow, 5-scale breakpoints, negative-base Pow
    assert V(
        r"\max(50, \min(800, x), \min(x - 1600, 6400 - x))",
        r"\max(50, \min(800, x), \min(x - 3200, 6400 - x))",
    ) is False
    assert V(r"\max(1, |x| - 2048)^{2048}", "1") is False
    assert V(r"(-2)^{1024.5 \min(1, \max(0, |x| - 1024.5))}", "1") is False











