"""Robustness checks: does the model stay stable under small changes?"""
from __future__ import annotations

import random
import re
import string
from collections import defaultdict
from typing import Callable, Hashable, Sequence

PredictFn = Callable[[object], Hashable]


def perturbation_consistency(
    predict_fn: PredictFn,
    inputs: Sequence[object],
    perturbations: Sequence[Callable[[object], object]],
) -> dict:
    """Fraction of perturbed inputs that keep the original prediction."""
    if not inputs:
        raise ValueError("at least one input is required")
    if not perturbations:
        raise ValueError("at least one perturbation is required")
    total = 0
    stable = 0
    per_input = []
    for item in inputs:
        original = predict_fn(item)
        kept = sum(1 for fn in perturbations if predict_fn(fn(item)) == original)
        per_input.append(kept / len(perturbations))
        stable += kept
        total += len(perturbations)
    return {
        "consistency": stable / total,
        "inputs": len(inputs),
        "perturbations_per_input": len(perturbations),
        "least_stable_input_consistency": min(per_input),
    }


def numeric_noise_perturbation(
    scale: float = 0.05, seed: int = 42
) -> Callable[[Sequence[float]], list[float]]:
    """Gaussian noise proportional to feature magnitude."""
    rng = random.Random(seed)

    def perturb(row: Sequence[float]) -> list[float]:
        return [value + rng.gauss(0.0, scale * (abs(value) + 1.0)) for value in row]

    return perturb


def feature_dropout_perturbation(
    rate: float = 0.2, seed: int = 42
) -> Callable[[Sequence[float]], list[float]]:
    """Randomly zero a fraction of features, simulating missing signals."""
    if not 0.0 <= rate <= 1.0:
        raise ValueError("rate must be in [0, 1]")
    rng = random.Random(seed)

    def perturb(row: Sequence[float]) -> list[float]:
        return [0.0 if rng.random() < rate else value for value in row]

    return perturb


_SYNONYMS = {
    "good": "great",
    "bad": "poor",
    "fast": "quick",
    "big": "large",
    "small": "tiny",
    "happy": "glad",
    "buy": "purchase",
    "need": "require",
}


def text_perturbations(text: str) -> list[str]:
    """Paraphrase style variants: casing, punctuation, spacing, synonyms."""
    variants = [
        text.lower(),
        text.translate(str.maketrans("", "", string.punctuation)),
        re.sub(r"\s+", "  ", text.strip()),
        " ".join(_SYNONYMS.get(word.lower(), word) for word in text.split()),
        text + " please",
    ]
    seen: list[str] = []
    for variant in variants:
        if variant != text and variant not in seen:
            seen.append(variant)
    return seen


def text_consistency(
    predict_fn: Callable[[str], Hashable], texts: Sequence[str]
) -> dict:
    """Prediction stability of a text classifier under paraphrase variants."""
    if not texts:
        raise ValueError("at least one text is required")
    total = 0
    stable = 0
    for text in texts:
        original = predict_fn(text)
        for variant in text_perturbations(text):
            total += 1
            stable += int(predict_fn(variant) == original)
    return {"consistency": stable / total if total else 1.0, "texts": len(texts)}


def worst_group_accuracy(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    groups: Sequence[Hashable],
) -> dict:
    """Accuracy of the worst served group, with every group listed."""
    if not (len(y_true) == len(y_pred) == len(groups)) or not y_true:
        raise ValueError("inputs must be non empty and equally long")
    buckets: dict[Hashable, list[int]] = defaultdict(list)
    for truth, pred, group in zip(y_true, y_pred, groups):
        buckets[group].append(int(truth == pred))
    per_group = {
        str(group): sum(hits) / len(hits) for group, hits in buckets.items()
    }
    worst = min(per_group, key=per_group.get)
    return {
        "worst_group": worst,
        "worst_group_accuracy": per_group[worst],
        "per_group_accuracy": per_group,
    }


def stability_score(consistency: float, worst_group: float | None = None) -> float:
    """Blend perturbation consistency with worst group accuracy (0 to 1)."""
    if worst_group is None:
        return max(0.0, min(1.0, consistency))
    return max(0.0, min(1.0, 0.6 * consistency + 0.4 * worst_group))


def robustness_report(
    predict_fn: PredictFn,
    inputs: Sequence[object],
    perturbations: Sequence[Callable[[object], object]],
    y_true: Sequence[int] | None = None,
    y_pred: Sequence[int] | None = None,
    groups: Sequence[Hashable] | None = None,
) -> dict:
    """Complete robustness section for an audit report."""
    consistency = perturbation_consistency(predict_fn, inputs, perturbations)
    report: dict = {"perturbation": consistency}
    worst = None
    if y_true is not None and y_pred is not None and groups is not None:
        group_result = worst_group_accuracy(y_true, y_pred, groups)
        report["worst_group"] = group_result
        worst = group_result["worst_group_accuracy"]
    report["stability_score"] = stability_score(consistency["consistency"], worst)
    return report
