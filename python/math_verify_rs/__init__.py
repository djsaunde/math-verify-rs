"""High-speed, zero-GIL, step-bounded Rust + PyO3 drop-in replacement for huggingface/Math-Verify."""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional, Sequence, Union

from math_verify_rs._math_verify_rs import (
    ExprExtractionConfig,
    LatexExtractionConfig,
    MathExpr,
    NormalizationConfig,
    StringExtractionConfig,
    needs_symbolic_fallback,
    parse,
    parse_and_verify_batch as _rs_parse_and_verify_batch,
    parse_batch,
    verify as _rs_verify,
)

logger = logging.getLogger(__name__)

# Compatibility aliases matching `huggingface/Math-Verify`
LatexNormalizationConfig = NormalizationConfig
ExtractionTarget = Union[LatexExtractionConfig, ExprExtractionConfig, StringExtractionConfig]


class TimeoutException(BaseException):
    """Compatibility exception class matching `math_verify.errors.TimeoutException`."""


def _import_upstream_math_verify():
    try:
        import math_verify as upstream_mv  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "fallback_to_sympy=True requires upstream `math-verify` to be installed "
            "(`pip install math-verify`)."
        ) from exc
    return upstream_mv


def _convert_configs_to_upstream(
    upstream_mv: Any,
    extraction_config: Optional[Sequence[ExtractionTarget]],
) -> Optional[list[Any]]:
    if extraction_config is None:
        return None
    out: list[Any] = []
    for cfg in extraction_config:
        if isinstance(cfg, LatexExtractionConfig):
            out.append(
                upstream_mv.LatexExtractionConfig(
                    try_extract_without_anchor=cfg.try_extract_without_anchor,
                    boxed_match_priority=cfg.boxed_match_priority,
                )
            )
        elif isinstance(cfg, ExprExtractionConfig):
            out.append(
                upstream_mv.ExprExtractionConfig(
                    try_extract_without_anchor=cfg.try_extract_without_anchor,
                )
            )
        elif isinstance(cfg, StringExtractionConfig):
            out.append(
                upstream_mv.StringExtractionConfig(
                    strings=tuple(cfg.strings),
                    try_extract_without_anchor=cfg.try_extract_without_anchor,
                    lowercase=cfg.lowercase,
                )
            )
    return out


def verify(
    gold: Any,
    target: Any,
    float_rounding: int = 6,
    numeric_precision: int = 15,
    strict: bool = True,
    allow_set_relation_comp: bool = False,
    timeout_seconds: Optional[int] = 5,
    raise_on_error: bool = False,
    *,
    fallback_to_sympy: bool = False,
    fallback_fn: Optional[Callable[[Any, Any], bool]] = None,
) -> bool:
    """Drop-in replacement for `math_verify.verify(...)`.

    Runs in zero-GIL, step-bounded Rust. When `fallback_to_sympy=True` (opt-in) and the
    fast Rust engine returns `False` on an expression containing exotic calculus/cases
    constructs (`\\int`, `\\lim`, `\\partial`, `\\begin{cases}`), delegates that rare
    expression to `fallback_fn` or upstream `math-verify`.
    """
    ok = _rs_verify(
        gold,
        target,
        float_rounding=float_rounding,
        numeric_precision=numeric_precision,
        strict=strict,
        allow_set_relation_comp=allow_set_relation_comp,
        timeout_seconds=timeout_seconds,
        raise_on_error=raise_on_error,
    )
    if ok or not fallback_to_sympy:
        return ok

    if not (needs_symbolic_fallback(gold) or needs_symbolic_fallback(target)):
        return False

    if fallback_fn is not None:
        return bool(fallback_fn(gold, target))

    upstream_mv = _import_upstream_math_verify()
    # Re-parse string representations if available (last element in parse() output is the raw normalized str)
    g_str = gold[-1] if isinstance(gold, list) and gold and isinstance(gold[-1], str) else str(gold)
    t_str = target[-1] if isinstance(target, list) and target and isinstance(target[-1], str) else str(target)
    up_g = upstream_mv.parse(f"${g_str}$", parsing_timeout=timeout_seconds)
    up_t = upstream_mv.parse(f"${t_str}$", parsing_timeout=timeout_seconds)
    return bool(
        upstream_mv.verify(
            up_g,
            up_t,
            float_rounding=float_rounding,
            numeric_precision=numeric_precision,
            strict=strict,
            allow_set_relation_comp=allow_set_relation_comp,
            timeout_seconds=timeout_seconds,
            raise_on_error=raise_on_error,
        )
    )


def parse_and_verify_batch(
    golds: Sequence[str],
    preds: Sequence[str],
    extraction_config: Optional[Sequence[ExtractionTarget]] = None,
    fallback_mode: str = "first_match",
    extraction_mode: str = "any_match",
    float_rounding: int = 6,
    numeric_precision: int = 15,
    strict: bool = True,
    allow_set_relation_comp: bool = False,
    *,
    fallback_to_sympy: bool = False,
    fallback_timeout_seconds: Optional[int] = 2,
    fallback_fn: Optional[Callable[[str, str], bool]] = None,
) -> list[bool]:
    """GIL-free Rayon-parallel batch parse + verify for RLVR rollouts.

    With `fallback_to_sympy=True`, runs 100% of the batch in parallel Rust first and only
    delegates the <0.5% `False` pairs containing exotic symbolic calculus/cases constructs
    to upstream `math-verify` (or custom `fallback_fn`).
    """
    golds_list = list(golds)
    preds_list = list(preds)
    results = _rs_parse_and_verify_batch(
        golds_list,
        preds_list,
        extraction_config=extraction_config,
        fallback_mode=fallback_mode,
        extraction_mode=extraction_mode,
        float_rounding=float_rounding,
        numeric_precision=numeric_precision,
        strict=strict,
        allow_set_relation_comp=allow_set_relation_comp,
    )
    if not fallback_to_sympy:
        return results

    fallback_indices = [
        idx
        for idx, ok in enumerate(results)
        if not ok
        and (
            needs_symbolic_fallback(golds_list[idx])
            or needs_symbolic_fallback(preds_list[idx])
        )
    ]
    if not fallback_indices:
        return results

    if fallback_fn is not None:
        for idx in fallback_indices:
            results[idx] = bool(fallback_fn(golds_list[idx], preds_list[idx]))
        return results

    upstream_mv = _import_upstream_math_verify()
    up_cfg = _convert_configs_to_upstream(upstream_mv, extraction_config)
    for idx in fallback_indices:
        kwargs: dict[str, Any] = {
            "fallback_mode": fallback_mode,
            "extraction_mode": extraction_mode,
            "parsing_timeout": fallback_timeout_seconds,
        }
        if up_cfg is not None:
            kwargs["extraction_config"] = up_cfg
        up_g = upstream_mv.parse(golds_list[idx], **kwargs)
        up_p = upstream_mv.parse(preds_list[idx], **kwargs)
        results[idx] = bool(
            upstream_mv.verify(
                up_g,
                up_p,
                float_rounding=float_rounding,
                numeric_precision=numeric_precision,
                strict=strict,
                allow_set_relation_comp=allow_set_relation_comp,
                timeout_seconds=fallback_timeout_seconds,
            )
        )
    return results


def math_metric(
    gold_extraction_target: Sequence[ExtractionTarget] = (ExprExtractionConfig(),),
    pred_extraction_target: Sequence[ExtractionTarget] = (ExprExtractionConfig(),),
    aggregation_function: Callable[[list[float]], float] = max,
    precision: int = 6,
) -> Callable[[list[str], list[str]], tuple[float, Optional[tuple[list[str], list[str]]]]]:
    """Drop-in replacement for `math_verify.math_metric`."""

    def sample_level_fn(
        golds: list[str], predictions: list[str]
    ) -> tuple[float, Optional[tuple[list[str], list[str]]]]:
        extracted_predictions = [parse(pred, pred_extraction_target) for pred in predictions]
        extracted_golds = [parse(gold, gold_extraction_target) for gold in golds]

        if any(len(g) == 0 for g in extracted_golds):
            raise ValueError(
                f"No gold targets found for at least one gold. Gold: {golds}, Pred: {predictions}"
            )

        if all(len(p) == 0 for p in extracted_predictions):
            logger.warning(
                "No predictions extracted in expected format. Gold: %s, Pred: %s",
                golds,
                predictions,
            )

        str_preds = (
            [str(gold) for gs in extracted_golds for gold in gs],
            [str(pred) for ps in extracted_predictions for pred in ps],
        )

        score = aggregation_function(
            [
                1.0 if any(verify(gold, pred, float_rounding=precision) for gold in extracted_golds) else 0.0
                for pred in extracted_predictions
            ]
        )
        return (score, str_preds)

    return sample_level_fn


__all__ = [
    "parse",
    "verify",
    "parse_batch",
    "parse_and_verify_batch",
    "needs_symbolic_fallback",
    "math_metric",
    "TimeoutException",
    "MathExpr",
    "ExprExtractionConfig",
    "LatexExtractionConfig",
    "StringExtractionConfig",
    "NormalizationConfig",
    "LatexNormalizationConfig",
]
