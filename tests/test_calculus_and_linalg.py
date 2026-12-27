"""Native pure-Rust calculus, linear algebra, and piecewise verification tests (zero SymPy)."""

from __future__ import annotations

import pytest

from math_verify_rs import ExprExtractionConfig, LatexExtractionConfig, parse, verify

CFG = [LatexExtractionConfig(boxed_match_priority=0), ExprExtractionConfig()]


def grade(gold: str, pred: str) -> bool:
    return verify(parse(gold, CFG), parse(pred, CFG))


@pytest.mark.parametrize(
    "gold,pred,expected",
    [
        # 1st & higher-order derivatives (exact forward-mode dual numbers + central diffs)
        (r"$\frac{d}{dx}(x^3 + 2x)$", r"$3x^2 + 2$", True),
        (r"$\frac{d}{dx}(\sin(x^2))$", r"$2x\cos(x^2)$", True),
        (r"$\frac{d}{dx}(\ln(x^2 + 1))$", r"$\frac{2x}{x^2 + 1}$", True),
        (r"$\frac{d^2}{dx^2}(e^{3x})$", r"$9e^{3x}$", True),
        (r"$\frac{d^2}{dx^2}(\sin(x))$", r"$-\sin(x)$", True),
        (r"$\frac{\partial}{\partial x}(x^2 y + y^3)$", r"$2xy$", True),
        (r"$\frac{d}{dx}(x^3)$", r"$3x$", False),
        # Definite integrals (composite 16-pt Gauss-Legendre + improper substitutions)
        (r"$\int_0^1 x^2 \, dx$", r"$\frac{1}{3}$", True),
        (r"$\int_0^{\pi} \sin(x) \, dx$", r"$2$", True),
        (r"$\int_1^e \frac{1}{x} \, dx$", r"$1$", True),
        (r"$\int_0^{\infty} e^{-x} \, dx$", r"$1$", True),
        (r"$\int_{-\infty}^{\infty} e^{-x^2} \, dx$", r"$\sqrt{\pi}$", True),
        (r"$\int_0^1 x^2 \, dx$", r"$\frac{1}{2}$", False),
        # Indefinite integrals (dual-number differentiation invariance to + C)
        (r"$\int 2x \, dx$", r"$x^2 + C$", True),
        (r"$\int 2x \, dx$", r"$x^2$", True),
        (r"$\int \cos(x) \, dx$", r"$\sin(x) + 7$", True),
        (r"$\int x e^{x^2} \, dx$", r"$\frac{1}{2} e^{x^2} + C$", True),
        (r"$\int 2x \, dx$", r"$x^3 + C$", False),
        # Limits (finite, 0/0 indeterminate, one-sided, infinity)
        (r"$\lim_{x \to 0} \frac{\sin(x)}{x}$", r"$1$", True),
        (r"$\lim_{x \to 2} \frac{x^2 - 4}{x - 2}$", r"$4$", True),
        (r"$\lim_{n \to \infty} \left(1 + \frac{1}{n}\right)^n$", r"$e$", True),
        (r"$\lim_{x \to \infty} \frac{3x^2 + 1}{x^2 + 5}$", r"$3$", True),
        (r"$\lim_{x \to 0^+} \frac{|x|}{x}$", r"$1$", True),
        (r"$\lim_{x \to 0^-} \frac{|x|}{x}$", r"$-1$", True),
        (r"$\lim_{x \to 0} \frac{\sin(x)}{x}$", r"$0$", False),
    ],
)
def test_native_rust_calculus(gold: str, pred: str, expected: bool):
    assert grade(gold, pred) is expected


@pytest.mark.parametrize(
    "gold,pred,expected",
    [
        # General n x n determinant, trace, rank, transpose, inverse, powers
        (r"$\begin{vmatrix} 1 & 2 \\ 3 & 4 \end{vmatrix}$", r"$-2$", True),
        (r"$\det\begin{pmatrix} 1 & 2 & 3 \\ 0 & 4 & 5 \\ 1 & 0 & 6 \end{pmatrix}$", r"$22$", True),
        (r"$\operatorname{tr}\begin{pmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \\ 7 & 8 & 9 \end{pmatrix}$", r"$15$", True),
        (r"$\operatorname{rank}\begin{pmatrix} 1 & 2 \\ 2 & 4 \end{pmatrix}$", r"$1$", True),
        (r"$\operatorname{rank}\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}$", r"$2$", True),
        (r"$\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}^T$", r"$\begin{pmatrix} 1 & 3 \\ 2 & 4 \end{pmatrix}$", True),
        (r"$\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}^{-1}$", r"$\begin{pmatrix} -2 & 1 \\ \frac{3}{2} & -\frac{1}{2} \end{pmatrix}$", True),
        (r"$\begin{pmatrix} 1 & 1 \\ 0 & 1 \end{pmatrix}^5$", r"$\begin{pmatrix} 1 & 5 \\ 0 & 1 \end{pmatrix}$", True),
        (r"$\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}^{-1}$", r"$\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}$", False),
    ],
)
def test_native_rust_linear_algebra(gold: str, pred: str, expected: bool):
    assert grade(gold, pred) is expected


@pytest.mark.parametrize(
    "gold,pred,expected",
    [
        (
            r"$\begin{cases} x^2 & x \ge 0 \\ -x & x < 0 \end{cases}$",
            r"$\begin{cases} -x & x < 0 \\ x^2 & x \ge 0 \end{cases}$",
            True,
        ),
        (
            r"$\begin{cases} 1 & \text{if } x > 0 \\ -1 & \text{if } x < 0 \\ 0 & \text{otherwise} \end{cases}$",
            r"$\begin{cases} -1 & \text{if } x < 0 \\ 1 & \text{if } x > 0 \\ 0 & \text{otherwise} \end{cases}$",
            True,
        ),
        (
            r"$\begin{cases} x^2 & x \ge 0 \\ -x & x < 0 \end{cases}$",
            r"$\begin{cases} x^3 & x \ge 0 \\ -x & x < 0 \end{cases}$",
            False,
        ),
    ],
)
def test_native_rust_piecewise(gold: str, pred: str, expected: bool):
    assert grade(gold, pred) is expected
