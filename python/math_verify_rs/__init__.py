"""High-speed, zero-GIL, step-bounded Rust + PyO3 drop-in replacement for huggingface/Math-Verify."""

from __future__ import annotations

import logging
from typing import Callable, Optional, Sequence, Union

from math_verify_rs._math_verify_rs import (
    ExprExtractionConfig,
    LatexExtractionConfig,
    MathExpr,
    NormalizationConfig,
    StringExtractionConfig,
    parse,
    parse_and_verify_batch,
    parse_batch,
    verify,
)

logger = logging.getLogger(__name__)

# Compatibility aliases matching `huggingface/Math-Verify`
LatexNormalizationConfig = NormalizationConfig
ExtractionTarget = Union[LatexExtractionConfig, ExprExtractionConfig, StringExtractionConfig]


class TimeoutException(BaseException):
    """Compatibility exception class matching `math_verify.errors.TimeoutException`."""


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
    "math_metric",
    "TimeoutException",
    "MathExpr",
    "ExprExtractionConfig",
    "LatexExtractionConfig",
    "StringExtractionConfig",
    "NormalizationConfig",
    "LatexNormalizationConfig",
]
