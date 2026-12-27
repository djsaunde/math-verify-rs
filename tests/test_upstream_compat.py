"""Self-contained regression suite ported from huggingface/Math-Verify test cases
(Apache-2.0 / MIT upstream test corpus covering MATH, NuminaMath, OpenThoughts, Qwen-Math, etc.).
"""

from __future__ import annotations

import math

import pytest

from math_verify_rs import (
    ExprExtractionConfig,
    LatexExtractionConfig,
    parse,
    verify,
)


def compare_strings(
    gold: str,
    pred: str,
    match_types: list[str] = ("latex", "expr"),
    precision: int = 6,
    strict: bool = True,
    allow_set_relation_comp: bool = False,
) -> int:
    targets = []
    for mt in match_types:
        if mt == "latex":
            targets.append(LatexExtractionConfig(boxed_match_priority=0))
        elif mt == "expr":
            targets.append(ExprExtractionConfig())
    gp = parse(gold, targets)
    pp = parse(pred, targets)
    return int(
        verify(
            gp,
            pp,
            float_rounding=precision,
            strict=strict,
            allow_set_relation_comp=allow_set_relation_comp,
        )
    )


@pytest.mark.parametrize(
    "gold,pred,expected",
    [
        ("-5", "-5", 1),
        ("7425000", "7,425,000", 1),
        ("1000", "1 000", 1),
        ("1000", "1000.0", 1),
        ("1000.0", "1,000.0", 1),
        ("1000.99", "1000,99", 1),
        ("1,22", "1.22", 1),
        ("2.74", "Soucis : 2,74 $ a..", 1),
        ("0.4", ".4", 1),
        ("1000.99", "1,000.99", 1),
        ("1000.99", "$1,000.99", 1),
        ("1000.99", "1,000.99$", 1),
        ("1000.99", "the number is not 10 which is 1,000.99€", 1),
        ("1000.99", "so the number is 10 which is 1,000.99m²", 1),
        ("0,111", "0.111", 1),
        ("2", "AZYUK2A", 0),
    ],
)
def test_number_extraction(gold, pred, expected):
    assert compare_strings(gold, pred, match_types=["expr"]) == expected


@pytest.mark.parametrize(
    "gold,pred,expected",
    [
        ("$9$", r"Answer \[ 9 \]", 1),
        ("$9$", "Answer $ 9 $", 1),
        ("$9$", "Answer $$ 9 $$", 1),
        ("$9$", r"Answer \( 9 \)", 1),
        ("$10$", r"Answer \( (9+1) \)", 1),
        ("$9$", "Answer $ \n 9 \n $", 0),
        ("$9$", "Answer \\( \n 9 \n \\)", 0),
        ("$9$", "Answer \\[ \n 9 \n \\]", 1),
        ("$9$", "Answer $$ \n 9 \n $$", 1),
        ("$10/9$", r"Answer $ x \$ = \frac{10}{9} $", 1),
        ("$1/3$", r"$\frac13 $", 1),
        ("$1$", r"$\frac3{3} $", 1),
        (r"$\sqrt{3}$", r"$\sqrt3 $", 1),
        ("$1/3$", r"$\cfrac{1}{3} $", 1),
        ("$1/3$", r"$\dfrac{1}{3} $", 1),
        ("$1/3$", r"$\tfrac{1}{3} $", 1),
        ("$1/3$", r"$\left( \frac{1}{3} \right)$", 1),
        ("$1/3$", r"$\boxed{\frac{1}{3}}$", 1),
        ("$1/3$", r"$\frac{1}{3} \text{meters}$", 1),
        ("$1/3$", r"$k = \frac{1}{3}$", 1),
    ],
)
def test_latex_notation(gold, pred, expected):
    assert compare_strings(gold, pred, match_types=["latex"]) == expected


@pytest.mark.parametrize(
    "gold,pred,expected",
    [
        (r"$28\%$", "28 percent", 1),
        (r"$28\%$", "28 pct", 1),
        (r"$28\%$", "28 %", 1),
        (r"$28\%$", "$28$ %", 1),
        (r"$28\%$", "$28$ percent", 1),
        (r"$28\%$", r"$\boxed{28}$ pct", 1),
        (r"$28\%$", r"$\boxed{28 pct}", 1),
        (r"$28\%$", r"$\boxed{28 percent}", 1),
        (r"$28\%$", r"$\boxed{28 percentage}", 1),
        (r"$28\%$", "28", 1),
        ("$0.28$", "28", 0),
        ("$28/100$", "28", 0),
        ("$28$", "28/100", 0),
        (r"$\frac{28}{100}$", "28", 0),
        (r"$28*\frac{1}{100}$", "28", 0),
    ],
)
def test_percent_notation(gold, pred, expected):
    assert compare_strings(gold, pred, match_types=["latex", "expr"]) == expected


@pytest.mark.parametrize(
    "gold,pred,expected",
    [
        ("$x >= 5$", r"Therefore $x \geq 5$ is the solution.", 1),
        ("$x < 3$", r"We find that $x \lt 3$.", 1),
        (r"$x \leq 2$", "Thus $x <= 2$ is our answer.", 1),
        ("$x > 5$", r"Therefore $x \gt 5$ is the solution.", 1),
        ("$x != 3$", r"We find that $x \neq 3$.", 1),
        ("$x > 5$", "Therefore $x < 5$ is the solution.", 0),
        (r"$x \geq 5$", r"The solution is $x \leq 5$", 0),
        (r"$x \leq 5$", r"$5 \geq x$", 1),
        (r"$x \geq 5$", r"$5 \leq x$", 1),
        # Soundness improvement over upstream: reject contradictory intermediate equalities (5+5+1 = 7 = 11)
        ("$x = 11$", "$x = 5+5+1 = 7 =11$", 0),
        ("$7 = 11a+c$", "$11a+c$", 0),
        ("$x = 1/3$", r"$x = 5+5+1 = 1/3 \approx 11$", 0),
        ("$11$", "$x=11$", 1),
        ("$11$", r"$x\approx11$", 1),
        ("$1/3$", r"$x=1/3\approx1.3$", 1),
        ("$x < 1$", "$-x > -1$", 1),
        ("$x < 1$", "$x > -1$", 0),
        ("$x <= 1$", "$-x >= -1$", 1),
        ("$a +3z = 0$", "$0$", 0),
        (r"$1 = \zzz = x = 0$", "$0$", 1),
        ("$2x + z = 1$", "$1$", 0),
        ("$k=1$", "$1$", 1),
        ("$1$", "$k=1$", 1),
        ("$2x+4y-3=0$", r"$y=-\frac{1}{2}x+\frac{3}{4}$", 1),
        ("$x^2/4 + y^2/3 = 1$", "$x^2/16 + y^2/12 = 1/4$", 1),
    ],
)
def test_relations(gold, pred, expected):
    assert compare_strings(gold, pred, match_types=["latex"]) == expected


@pytest.mark.parametrize(
    "gold,pred,expected,precision",
    [
        (r"$\frac{1}{12}$", "$0.0833333333333333$", 1, 6),
        (r"$(1,\frac{9}{2})$", "$(1,4.5)$", 1, 6),
        (r"$\frac{x+2}{7}$", r"$\frac{x}{7}+\frac{2}{7}$", 1, 6),
        (r"$\tan^2(y)+1$", r"$\sec^2(y)$", 1, 6),
        (
            r"$\begin{pmatrix}\frac{1}{3\sqrt[3]{x}^2}&0&0\\0&1&0\\-\sin(x)&0&0\\\end{pmatrix}$",
            r"$\begin{pmatrix}\frac{1}{3x^{2/3}}&0&0\\0&1&0\\-\sin(x)&0&0\end{pmatrix}$",
            1,
            6,
        ),
        ("$34x+45y-20z+100=0$", "$-34x-45y+20z-100=0$", 1, 6),
        (r"$(\begin{pmatrix}\frac{1}{3}\\ \frac{1}{5} \end{pmatrix})$", r"$\begin{pmatrix}0.33\\0.2 \end{pmatrix}$", 1, 2),
        (r"$\frac{\sqrt{\sqrt{11}+\sqrt{194}}}{15+2\sqrt{33}}$", r"$\frac{\sqrt{\sqrt{11}+\sqrt{194}}}{2\sqrt{33}+15}$", 1, 6),
        ("$(a+5)(b+2)$", "$(+5)(b+2)$", 0, 6),
        ("$2$", r"$\frac{1+\sqrt{5}}{2}$", 0, 6),
        (r"$(\frac{3}{5},\frac{8}{3}]$", "$(0.6,2.6667]$", 1, 2),
        ("$x+2n+1$", "$x+1$", 0, 6),
        (f"{math.sqrt(17):.15f}", r"$\sqrt{17}$", 1, 5),
        ("$4$", r"$4\sqrt{2}$", 0, 5),
    ],
)
def test_complex_expressions(gold, pred, expected, precision):
    assert compare_strings(gold, pred, match_types=["latex", "expr"], precision=precision) == expected


@pytest.mark.parametrize(
    "gold,pred,expected",
    [
        # Matrices
        (r"$\begin{pmatrix}6 & 8 \\ 10 & 12\end{pmatrix}$", r"$\begin{pmatrix}1 & 2 \\ 3 & 4\end{pmatrix} + \begin{pmatrix}5 & 6 \\ 7 & 8\end{pmatrix}$", 1),
        (r"$\begin{pmatrix}1 & 0 \\ 0 & 1\end{pmatrix}$", r"$\begin{pmatrix}1 & 0 \\ 0 & 1\end{pmatrix} \begin{pmatrix}1 & 0 \\ 0 & 1\end{pmatrix}$", 1),
        (r"$\begin{pmatrix}1 & 2 \\ 3 & 4\end{pmatrix}$", r"$\left[\begin{array}{cc}1 & 2 \\3 & 4\end{array}\right]$", 1),
        (r"$\begin{pmatrix}1 & 2 \\ 3 & 4\end{pmatrix}$", r"$\begin{pmatrix}1 & 2 \\ 3 & 5\end{pmatrix}$", 0),
        # Sets, intervals, tuples, unions
        (r"$[0,1)$", r"$[0,1)$", 1),
        (r"$[0,9)$", r"$[0,1)$", 0),
        (r"$(0,9)$", r"$[0,9)$", 0),
        (r"$(3,1)$", r"${1,3}$", 0),
        (r"$(1,3)$", r"${1,3}$", 0),
        (r"Thus, the domain is \[ \boxed{(2, 12) \cup (12, 102)} \]", r"Thus, $x \in \boxed{(2,12) \cup (12,102)}$", 1),
        # Numina / OpenThoughts / Yujianll highlights
        (r"$1\leq|z|\leq \frac{3}{2}$", r"$z \in \left[-\frac{3}{2}, -1\right] \cup \left[1, \frac{3}{2}\right]$", 1),
        (r"$(37,3,3,13),(17,3,3,7),(3,37,3,13),(3,17,3,7),(3,3,2,3)$", r"$\boxed{(3, 37, 3, 13), (3, 17, 3, 7), (3, 3, 2, 3), (3,17,3,7), (17,3,3,7), (37,3,3,13)}$", 1),
        (r"$(0;0;0),(0;-2;0),(0;0;6),(0;-2;6),(4;0;0),(4;-2;0),(4;0;6),(4;-2;6)$", r"\boxed{(4, 0, 6), (4, -2, 6), (0, 0, 6), (0, -2, 6), (4, 0, 0), (4, -2, 0), (0, 0, 0), (0, -2, 0)}", 1),
        (r"$AB=4,CD=5$", r"$\boxed{4, 5}$", 1),
        (r"$p=5,q=2;p=7,q=2$", r"$(5,2),(7,2)$", 1),
        (r"$S_{MBCN}:S=7:32$", r"$\boxed{7:32}$", 1),
        (r"$\text{odd}$", r"$odd$", 1),
        (r"$\text{E}$", r"$E$", 1),
        (r"$d$", r"$\text{E}$", 0),
        (r"$0<f(x)<1$", r"$(0,1)$", 1),
        (r"\boxed{1} papers and \boxed{2} bins", r"$\boxed{1,2}$", 1),
        (r"\boxed{1} no no no no no \boxed{2}", r"$\boxed{1,2}$", 0),
        (r"$F_n = \sum_{k=0}^{n-1} F_k F_{n-k-1}$", r"$F_n = \sum_{k=0}^{n-2} F_k F_{n-k-2}$", 0),
        (r"$F_n = \sum_{k=0}^{n-1} F_k F_{n-k-1}$", r"$F_n = \sum_{k=0}^{n-1} F_{n-k-1} F_k$", 1),
        (r"$\pm 2021$", r"$2021$", 0),
        (r"$\pm 2021$", r"${-2021, 2021}$", 1),
        (r"$12:00$", r"$1:00$", 0),
        (r"$12:00$", r"$12:00$", 1),
        (r"So the answer is: \[ \boxed{32349} \]", r"is $\boxed{32,\! 349}$", 1),
        (r"So the answer is: \[ \boxed{32349} \]", r"is $\boxed{32, 349}$", 0),
        # Omni-MATH case-insensitive \text{ OR } / \text{ AND } and undefined-func constant equations
        (r"$0.09 \text{ OR } \frac{9}{100}$", r"$0.09$", 1),
        (r"$\sqrt{\frac{1209}{7}} \text{ OR } \frac{\sqrt{8463}}{7}$", r"$\frac{\sqrt{8463}}{7}$", 1),
        (r"$1 \text{ AND } 2$", r"$2, 1$", 1),
        (r"$246$", r"$f(1) + f(2) = 246$", 1),
        (r"$246$", r"$0 = 246$", 0),
    ],
)
def test_matrices_sets_numina_openthoughts(gold, pred, expected):
    assert compare_strings(gold, pred, match_types=["latex", "expr"]) == expected


@pytest.mark.parametrize(
    "gold,pred,expected,allow",
    [
        (r"$-2 \le x \le 7$", r"$x \in [-2,7]$", 1, True),
        (r"$-2 \le x \le 7$", r"$x \in [-2,7]$", 1, False),
        (r"$x \in [-2,7]$", r"$-2 \le x \le 7$", 1, True),
        (r"$x \in [-2,7]$", r"$-2 \le x \le 7$", 0, False),
    ],
)
def test_set_relation_asymmetry(gold, pred, expected, allow):
    assert compare_strings(gold, pred, match_types=["latex"], allow_set_relation_comp=allow) == expected
