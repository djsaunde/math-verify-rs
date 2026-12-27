"""API, configuration, and Rayon batch parity tests for math_verify_rs."""

from __future__ import annotations

import pytest

from math_verify_rs import (
    ExprExtractionConfig,
    LatexExtractionConfig,
    LatexNormalizationConfig,
    NormalizationConfig,
    StringExtractionConfig,
    parse,
    parse_and_verify_batch,
    parse_batch,
    verify,
)


def test_config_boxed_priority():
    cfg_default = [LatexExtractionConfig()]
    assert len(parse(r"\boxed{1}", cfg_default, fallback_mode="no_fallback", extraction_mode="first_match")) == 1

    cfg_disabled = [LatexExtractionConfig(boxed_match_priority=-1)]
    assert len(parse(r"\boxed{1}", cfg_disabled, fallback_mode="no_fallback", extraction_mode="first_match")) == 0

    cfg_low = [LatexExtractionConfig(boxed_match_priority=100)]
    res = parse(
        r"final answer is $9999$, \boxed{1}",
        cfg_low,
        fallback_mode="no_fallback",
        extraction_mode="first_match",
    )
    assert res[0] == 9999


def test_normalization_config_malformed_operators():
    cfg_off = [
        LatexExtractionConfig(
            normalization_config=NormalizationConfig(
                basic_latex=True,
                units=True,
                malformed_operators=False,
                nits=True,
                boxed=True,
                equations=True,
            )
        )
    ]
    assert len(parse(r"$\frac12$", cfg_off, fallback_mode="no_fallback", extraction_mode="first_match")) == 0

    cfg_on = [
        LatexExtractionConfig(
            normalization_config=LatexNormalizationConfig(
                basic_latex=True,
                units=True,
                malformed_operators=True,
                nits=True,
                boxed=True,
                equations=True,
            )
        )
    ]
    res = parse(r"$\frac12$", cfg_on, fallback_mode="no_fallback", extraction_mode="first_match")
    assert len(res) == 1
    assert verify(res, parse("$0.5$"))


@pytest.mark.parametrize(
    "pred,expected,config",
    [
        ("The answer is A.", ["A", "A"], StringExtractionConfig(lowercase=False)),
        ("The answer is A.", ["a", "A"], StringExtractionConfig(lowercase=True)),
        ("Final answer is B", ["b", "B"], StringExtractionConfig()),
        ("No valid answer here", [], StringExtractionConfig()),
        ("A. Because B is not valid", ["a", "A"], StringExtractionConfig()),
        ("The answer is U.", ["u", "U"], StringExtractionConfig(strings=["U"])),
        ("Because B is valid", ["b", "B"], StringExtractionConfig()),
    ],
)
def test_string_extraction(pred, expected, config):
    assert parse(pred, [config]) == expected


def test_strict_variable_comparison():
    assert not verify(parse(r"$f(x)$"), parse(r"$f(y)$"), strict=True)
    assert verify(parse(r"$f(x)$"), parse(r"$f(y)$"), strict=False)


def test_gamma_function_vs_constant():
    g_fn = parse(r"\(\Gamma(\frac{\pi}{12})\)", fallback_mode="no_fallback")
    g_const = parse(r"\(\Gamma * (\frac{\pi}{12})\)", fallback_mode="no_fallback")
    assert len(g_fn) == 1 and len(g_const) == 1
    assert not verify(g_fn, g_const)
    # Gamma(pi/12) ~= 3.453209..., EulerGamma * pi/12 ~= 0.151115...
    assert verify(g_fn, parse("3.453210"), float_rounding=4)
    assert verify(g_const, parse("0.151115"), float_rounding=4)


def test_batch_parity_with_single():
    golds = [
        r"$\frac{1}{2}$",
        r"$\frac{\sqrt{2}}{2}$",
        r"$x^2 + 2x + 1$",
        r"$\{1, 2, 3\}$",
        r"$(-\infty, 2) \cup (3, \infty)$",
        r"$42$",
        r"$100\%$",
        r"$\tan^2(y)+1$",
    ] * 16
    preds = [
        r"Therefore $\boxed{0.5}$",
        r"\[\boxed{\frac{1}{\sqrt{2}}}\]",
        r"Answer: $(x+1)^2$",
        r"Thus $x \in \{3, 1, 2\}$",
        r"$\boxed{(-\infty, 2) \cup (3, \infty)}$",
        r"$\boxed{43}$",
        r"increases by 100%.",
        r"$\sec^2(y)$",
    ] * 16

    cfg = [LatexExtractionConfig(boxed_match_priority=0), ExprExtractionConfig()]
    batch_res = parse_and_verify_batch(golds, preds, extraction_config=cfg)
    single_res = [verify(parse(g, cfg), parse(p, cfg)) for g, p in zip(golds, preds)]
    assert batch_res == single_res

    parsed_batch = parse_batch(preds, extraction_config=cfg)
    assert len(parsed_batch) == len(preds)

