"""Calibration metrics: do predicted probabilities mean what they say?"""
from __future__ import annotations

from typing import Sequence


def _validate(y_true: Sequence[int], y_score: Sequence[float]) -> None:
    if len(y_true) != len(y_score):
        raise ValueError("y_true and y_score must have the same length")
    if len(y_true) == 0:
        raise ValueError("at least one row is required")
    if any(v not in (0, 1) for v in y_true):
        raise ValueError("labels must be binary 0/1")
    if any(not 0.0 <= s <= 1.0 for s in y_score):
        raise ValueError("scores must be probabilities in [0, 1]")


def reliability_bins(
    y_true: Sequence[int], y_score: Sequence[float], bins: int = 10
) -> list[dict]:
    """Equal width bins with mean confidence, observed rate and count."""
    _validate(y_true, y_score)
    if bins < 1:
        raise ValueError("bins must be at least 1")
    buckets: list[list[tuple[int, float]]] = [[] for _ in range(bins)]
    for truth, score in zip(y_true, y_score):
        index = min(int(score * bins), bins - 1)
        buckets[index].append((truth, score))
    result = []
    for i, rows in enumerate(buckets):
        result.append(
            {
                "bin": i,
                "lower": i / bins,
                "upper": (i + 1) / bins,
                "count": len(rows),
                "mean_confidence": (
                    sum(s for _, s in rows) / len(rows) if rows else None
                ),
                "observed_rate": (
                    sum(t for t, _ in rows) / len(rows) if rows else None
                ),
            }
        )
    return result


def expected_calibration_error(
    y_true: Sequence[int], y_score: Sequence[float], bins: int = 10
) -> float:
    """Count weighted mean absolute gap between confidence and outcome rate."""
    table = reliability_bins(y_true, y_score, bins)
    total = len(y_true)
    return sum(
        (row["count"] / total)
        * abs(row["mean_confidence"] - row["observed_rate"])
        for row in table
        if row["count"]
    )


def brier_score(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Mean squared error of probabilistic predictions (lower is better)."""
    _validate(y_true, y_score)
    return sum((score - truth) ** 2 for truth, score in zip(y_true, y_score)) / len(
        y_true
    )


def confidence_accuracy_gap(
    y_true: Sequence[int], y_score: Sequence[float]
) -> float:
    """Mean confidence minus accuracy; positive means overconfident."""
    _validate(y_true, y_score)
    confidence = sum(max(s, 1.0 - s) for s in y_score) / len(y_score)
    accuracy = sum(
        1 for truth, score in zip(y_true, y_score) if (score >= 0.5) == bool(truth)
    ) / len(y_true)
    return confidence - accuracy


def selective_prediction_curve(
    y_true: Sequence[int],
    y_score: Sequence[float],
    thresholds: Sequence[float] = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95),
) -> list[dict]:
    """Coverage and accuracy when the model abstains below a confidence level."""
    _validate(y_true, y_score)
    curve = []
    for threshold in thresholds:
        kept = [
            (truth, score)
            for truth, score in zip(y_true, y_score)
            if max(score, 1.0 - score) >= threshold
        ]
        curve.append(
            {
                "threshold": threshold,
                "coverage": len(kept) / len(y_true),
                "accuracy": (
                    sum(
                        1
                        for truth, score in kept
                        if (score >= 0.5) == bool(truth)
                    )
                    / len(kept)
                    if kept
                    else None
                ),
            }
        )
    return curve


def calibration_report(
    y_true: Sequence[int], y_score: Sequence[float], bins: int = 10
) -> dict:
    """Complete calibration section for an audit report."""
    return {
        "expected_calibration_error": expected_calibration_error(y_true, y_score, bins),
        "brier_score": brier_score(y_true, y_score),
        "confidence_accuracy_gap": confidence_accuracy_gap(y_true, y_score),
        "reliability_bins": reliability_bins(y_true, y_score, bins),
        "selective_prediction": selective_prediction_curve(y_true, y_score),
    }
