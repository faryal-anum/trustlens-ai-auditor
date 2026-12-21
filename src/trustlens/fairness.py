"""Group fairness metrics for binary classifiers.

All metrics are computed from hard predictions plus a group label per row.
Small groups produce explicit warnings instead of silently noisy numbers.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Hashable, Iterable, Sequence

SMALL_GROUP_THRESHOLD = 30


def _validate(y_true: Sequence[int], y_pred: Sequence[int], groups: Sequence[Hashable]) -> None:
    if not (len(y_true) == len(y_pred) == len(groups)):
        raise ValueError("y_true, y_pred and groups must have the same length")
    if len(y_true) == 0:
        raise ValueError("at least one row is required")
    if any(v not in (0, 1) for v in y_true) or any(v not in (0, 1) for v in y_pred):
        raise ValueError("labels must be binary 0/1")


def group_metrics(
    y_true: Sequence[int], y_pred: Sequence[int], groups: Sequence[Hashable]
) -> dict[str, dict]:
    """Per-group selection rate, TPR, FPR, accuracy and sample size."""
    _validate(y_true, y_pred, groups)
    buckets: dict[Hashable, list[tuple[int, int]]] = defaultdict(list)
    for truth, pred, group in zip(y_true, y_pred, groups):
        buckets[group].append((truth, pred))

    result: dict[str, dict] = {}
    for group, rows in buckets.items():
        n = len(rows)
        positives = sum(t for t, _ in rows)
        negatives = n - positives
        tp = sum(1 for t, p in rows if t == 1 and p == 1)
        fp = sum(1 for t, p in rows if t == 0 and p == 1)
        warnings = []
        if n < SMALL_GROUP_THRESHOLD:
            warnings.append(
                f"small group: n={n} below {SMALL_GROUP_THRESHOLD}, metrics are unstable"
            )
        if positives == 0:
            warnings.append("no positive examples: TPR undefined")
        if negatives == 0:
            warnings.append("no negative examples: FPR undefined")
        result[str(group)] = {
            "n": n,
            "positives": positives,
            "negatives": negatives,
            "selection_rate": sum(p for _, p in rows) / n,
            "base_rate": positives / n,
            "tpr": tp / positives if positives else None,
            "fpr": fp / negatives if negatives else None,
            "accuracy": sum(1 for t, p in rows if t == p) / n,
            "warnings": warnings,
        }
    return result


def _spread(values: Iterable[float | None]) -> float:
    present = [v for v in values if v is not None]
    return max(present) - min(present) if len(present) >= 2 else 0.0


def demographic_parity_difference(
    y_true: Sequence[int], y_pred: Sequence[int], groups: Sequence[Hashable]
) -> float:
    """Largest gap in positive prediction rate between any two groups."""
    metrics = group_metrics(y_true, y_pred, groups)
    return _spread(m["selection_rate"] for m in metrics.values())


def equal_opportunity_difference(
    y_true: Sequence[int], y_pred: Sequence[int], groups: Sequence[Hashable]
) -> float:
    """Largest gap in true positive rate between any two groups."""
    metrics = group_metrics(y_true, y_pred, groups)
    return _spread(m["tpr"] for m in metrics.values())


def equalized_odds(
    y_true: Sequence[int], y_pred: Sequence[int], groups: Sequence[Hashable]
) -> dict[str, float]:
    """TPR and FPR gaps; the headline difference is the worse of the two."""
    metrics = group_metrics(y_true, y_pred, groups)
    tpr_gap = _spread(m["tpr"] for m in metrics.values())
    fpr_gap = _spread(m["fpr"] for m in metrics.values())
    return {
        "tpr_difference": tpr_gap,
        "fpr_difference": fpr_gap,
        "difference": max(tpr_gap, fpr_gap),
    }


def disparate_impact_ratio(
    y_true: Sequence[int], y_pred: Sequence[int], groups: Sequence[Hashable]
) -> float:
    """Lowest selection rate divided by the highest (four fifths rule input)."""
    metrics = group_metrics(y_true, y_pred, groups)
    rates = [m["selection_rate"] for m in metrics.values()]
    highest = max(rates)
    return min(rates) / highest if highest > 0 else 1.0


def fairness_report(
    y_true: Sequence[int], y_pred: Sequence[int], groups: Sequence[Hashable]
) -> dict:
    """Complete fairness section for an audit report."""
    metrics = group_metrics(y_true, y_pred, groups)
    warnings = [
        f"group {name}: {warning}"
        for name, m in metrics.items()
        for warning in m["warnings"]
    ]
    if len(metrics) < 2:
        warnings.append("only one group present: fairness gaps are not measurable")
    return {
        "groups": metrics,
        "demographic_parity_difference": _spread(
            m["selection_rate"] for m in metrics.values()
        ),
        "equal_opportunity_difference": _spread(m["tpr"] for m in metrics.values()),
        "equalized_odds": equalized_odds(y_true, y_pred, groups),
        "disparate_impact_ratio": disparate_impact_ratio(y_true, y_pred, groups),
        "warnings": warnings,
    }
