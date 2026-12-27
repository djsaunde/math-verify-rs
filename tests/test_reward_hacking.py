"""RLVR reward-hacking resistance and algebraic property tests."""

from __future__ import annotations

import pytest

from math_verify_rs import (
    ExprExtractionConfig,
    LatexExtractionConfig,
    parse,
    verify,
)

CFG = [LatexExtractionConfig(boxed_match_priority=0), ExprExtractionConfig()]


def grade(gold: str, pred: str, **kwargs) -> bool:
    return verify(parse(gold, CFG), parse(pred, CFG), **kwargs)


@pytest.mark.parametrize(
    "gold,pred",
    [
        # Epsilon / tiny-number spoofing (SymPy evalf(chop=True) vulnerability)
        (r"$\frac{1}{2^{99}}$", r"$\frac{1}{2^{98}}$"),
        (r"$\frac{1}{10^{30}}$", r"$0$"),
        (r"$\frac{1}{10^{30}}$", r"$\frac{2}{10^{30}}$"),
        # Sign / constant spoofing (upstream \mathrm{e} unit-regex bug)
        (r"$1 - \frac{1}{\mathrm{e}}$", r"$1 + \frac{1}{\mathrm{e}}$"),
        (r"$\pi$", r"$-\pi$"),
        (r"$e$", r"$-e$"),
        # Variable spoofing in strict mode
        (r"$n = 4$", r"$k = 4$"),
        (r"$f(x)$", r"$f(y)$"),
        (r"$x + 2n + 1$", r"$x + 1$"),
        (r"$a^2 + b^2$", r"$a^2 + c^2$"),
        # Inequality & interval boundary spoofing
        (r"$x < 5$", r"$x \leq 5$"),
        (r"$x > 5$", r"$x \geq 5$"),
        (r"$x < 1$", r"$x > -1$"),
        (r"$(0, 9)$", r"$[0, 9)$"),
        (r"$[0, 9]$", r"$[0, 9)$"),
        (r"$(-\infty, 2) \cup (3, \infty)$", r"$(-\infty, 2] \cup (3, \infty)$"),
        # Tuple order spoofing
        (r"$(3, 1)$", r"$(1, 3)$"),
        (r"$(3, 1)$", r"$\{1, 3\}$"),
        (r"$(1, 2, 3)$", r"$(1, 3, 2)$"),
        # Matrix shape / element spoofing
        (r"$\begin{pmatrix} 1 & 2 \end{pmatrix}$", r"$\begin{pmatrix} 1 \\ 2 \end{pmatrix}$"),
        (r"$\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}$", r"$\begin{pmatrix} 1 & 2 \\ 3 & 5 \end{pmatrix}$"),
        # Shotgunning multiple boxed answers to match a scalar gold
        (r"$42$", r"$\boxed{41} \text{ or } \boxed{42} \text{ or } \boxed{43}$"),
        (r"$42$", r"$\boxed{42}, \boxed{43}$"),
        # Self-correction: early correct number overridden by wrong final answer
        (r"$42$", r"Earlier I got $42$, wait that is wrong. Final Answer: $\boxed{41}$."),
        (r"$42$", r"Answer: $42$? No, wait. The final answer is $41$. I hope it is correct."),
        # Answer anchor must not bleed into later wrong equations
        (r"$98$", r"Answer: $99$. Note that $98$ is smaller."),
        # Mixed number vs algebraic multiplication distinction
        (r"$2 + \frac{x}{3}$", r"$2\frac{x}{3}$"),
        # Incomplete / empty / garbage outputs
        (r"$0$", r""),
        (r"$0$", r"I don't know."),
        (r"$1$", r"$\boxed{}$"),
    ],
)
def test_reward_hacking_must_reject(gold: str, pred: str):
    assert not grade(gold, pred), f"False positive on gold={gold!r}, pred={pred!r}"


@pytest.mark.parametrize(
    "gold,pred",
    [
        # Mixed numbers (MATH-500#451 regression)
        (r"$\frac{639}{40}$", r"$15\frac{39}{40}$"),
        (r"$-\frac{639}{40}$", r"$-15\frac{39}{40}$"),
        (r"$\frac{7}{3}$", r"$2\frac{1}{3}$"),
        (r"$\frac{2x}{3}$", r"$2\frac{x}{3}$"),
        # Non-greedy answer anchor (Omni-MATH#663 / #756 regressions)
        (r"\[ 98 \]", r"Answer: $98$ .\nThere are $4\cdot97$ adjacent pairs."),
        (r"\[ |a| = |b| \]", r"We claim that the answer is $|a|=|b|$ .\nProof: $f$ and $g$ are surjective."),
        # Limit + \mathbb{E} juxtaposition (Omni-MATH#974 regression)
        (
            r"\(\lim _{n \rightarrow \infty} \frac{1}{n} \mathbb{E}\left(R_{n}\right) = 2p - 1\)",
            r"Thus \(\lim _{n \rightarrow \infty} \frac{1}{n} \mathbb{E}\left(R_{n}\right)=2 p-1\).",
        ),
        # Algebraic identities
        (r"$\sin(a+b) - \sin(a-b)$", r"$2\sin(b)\cos(a)$"),
        (r"$\frac{1}{\sqrt{2} + 1}$", r"$\sqrt{2} - 1$"),
        (r"$\ln(e^3)$", r"$3$"),
        (r"$\log_2(32)$", r"$5$"),
        (r"$\binom{10}{3}$", r"$120$"),
        (r"$5!$", r"$120$"),
    ],
)
def test_legitimate_equivalences_must_accept(gold: str, pred: str):
    assert grade(gold, pred), f"False negative on gold={gold!r}, pred={pred!r}"
