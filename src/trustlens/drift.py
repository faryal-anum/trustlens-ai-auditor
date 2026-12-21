"""Distribution drift detection between a reference and current window."""
from __future__ import annotations

import math
from statistics import mean, pstdev
from typing import Mapping, Sequence

PSI_WARN = 0.10
PSI_FAIL = 0.25
_EPSILON = 1e-6


def _bin_counts(values: Sequence[float], edges: Sequence[float]) -> list[int]:
    counts = [0] * (len(edges) - 1)
    for value in values:
        for i in range(len(edges) - 1):
            if edges[i] <= value < edges[i + 1] or (
                i == len(edges) - 2 and value == edges[-1]
            ):
                counts[i] += 1
                break
    return counts


def _proportions(values: Sequence[float], bins: int, edges=None) -> list[float]:
    if edges is None:
        low, high = min(values), max(values)
        if low == high:
            return [1.0] + [0.0] * (bins - 1)
        step = (high - low) / bins
        edges = [low + step * i for i in range(bins)] + [high]
    counts = _bin_counts(values, edges)
    total = sum(counts) or 1
    return [max(count / total, _EPSILON) for count in counts]


def population_stability_index(
    reference: Sequence[float], current: Sequence[float], bins: int = 10
) -> float:
    """PSI of current against reference; under 0.10 is usually stable."""
    if not reference or not current:
        raise ValueError("reference and current must be non empty")
    low = min(min(reference), min(current))
    high = max(max(reference), max(current))
    if low == high:
        return 0.0
    step = (high - low) / bins
    edges = [low + step * i for i in range(bins)] + [high]
    expected = _proportions(reference, bins, edges)
    actual = _proportions(current, bins, edges)
    return sum(
        (a - e) * math.log(a / e) for a, e in zip(actual, expected)
    )


def kl_divergence(p: Sequence[float], q: Sequence[float]) -> float:
    """KL divergence KL(p || q) for two discrete distributions."""
    if len(p) != len(q) or not p:
        raise ValueError("distributions must be non empty and equally long")
    if any(v < 0 for v in p) or any(v < 0 for v in q):
        raise ValueError("probabilities cannot be negative")
    return sum(
        max(pi, _EPSILON) * math.log(max(pi, _EPSILON) / max(qi, _EPSILON))
        for pi, qi in zip(p, q)
    )


def distribution_kl(
    reference: Sequence[float], current: Sequence[float], bins: int = 10
) -> float:
    """KL divergence between binned reference and current samples."""
    if not reference or not current:
        raise ValueError("reference and current must be non empty")
    low = min(min(reference), min(current))
    high = max(max(reference), max(current))
    if low == high:
        return 0.0
    step = (high - low) / bins
    edges = [low + step * i for i in range(bins)] + [high]
    return kl_divergence(
        _proportions(reference, bins, edges), _proportions(current, bins, edges)
    )


def feature_mean_shift(
    reference: Sequence[float], current: Sequence[float]
) -> dict:
    """Mean shift in reference standard deviations (effect size style)."""
    if not reference or not current:
        raise ValueError("reference and current must be non empty")
    ref_mean, cur_mean = mean(reference), mean(current)
    ref_std = pstdev(reference) if len(reference) > 1 else 0.0
    return {
        "reference_mean": ref_mean,
        "current_mean": cur_mean,
        "absolute_shift": cur_mean - ref_mean,
        "standardised_shift": (
            (cur_mean - ref_mean) / ref_std if ref_std > 0 else 0.0
        ),
    }


def psi_alert(psi: float) -> str:
    if psi >= PSI_FAIL:
        return "fail"
    if psi >= PSI_WARN:
        return "warn"
    return "pass"


def prediction_distribution_shift(
    reference_scores: Sequence[float], current_scores: Sequence[float]
) -> dict:
    """Drift summary for model output scores."""
    psi = population_stability_index(reference_scores, current_scores)
    return {
        "psi": psi,
        "kl_divergence": distribution_kl(reference_scores, current_scores),
        "mean_shift": feature_mean_shift(reference_scores, current_scores),
        "alert": psi_alert(psi),
    }


def drift_report(
    reference_features: Mapping[str, Sequence[float]],
    current_features: Mapping[str, Sequence[float]],
    reference_scores: Sequence[float] | None = None,
    current_scores: Sequence[float] | None = None,
) -> dict:
    """Per feature PSI with alerts, plus optional prediction drift."""
    features: dict[str, dict] = {}
    for name, reference in reference_features.items():
        if name not in current_features:
            continue
        current = current_features[name]
        psi = population_stability_index(reference, current)
        features[name] = {
            "psi": psi,
            "kl_divergence": distribution_kl(reference, current),
            "mean_shift": feature_mean_shift(reference, current),
            "alert": psi_alert(psi),
        }
    report: dict = {
        "features": features,
        "max_psi": max((f["psi"] for f in features.values()), default=0.0),
        "alerts": [
            f"feature {name}: PSI {f['psi']:.3f} ({f['alert']})"
            for name, f in features.items()
            if f["alert"] != "pass"
        ],
    }
    if reference_scores is not None and current_scores is not None:
        report["predictions"] = prediction_distribution_shift(
            reference_scores, current_scores
        )
        report["max_psi"] = max(report["max_psi"], report["predictions"]["psi"])
    report["alert"] = psi_alert(report["max_psi"])
    return report
