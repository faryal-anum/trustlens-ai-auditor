"""Model agnostic explanations: importance, local ablation, stability."""
from __future__ import annotations

import random
from statistics import mean
from typing import Callable, Sequence

ModelFn = Callable[[Sequence[float]], int]


def _accuracy(model_fn: ModelFn, rows: Sequence[Sequence[float]], y: Sequence[int]) -> float:
    return sum(1 for row, truth in zip(rows, y) if model_fn(row) == truth) / len(y)


def permutation_importance(
    model_fn: ModelFn,
    rows: Sequence[Sequence[float]],
    y_true: Sequence[int],
    feature_names: Sequence[str] | None = None,
    repeats: int = 5,
    seed: int = 42,
) -> dict:
    """Accuracy drop when each feature column is shuffled."""
    if not rows or len(rows) != len(y_true):
        raise ValueError("rows and y_true must be non empty and equally long")
    width = len(rows[0])
    names = list(feature_names) if feature_names else [f"feature_{i}" for i in range(width)]
    if len(names) != width:
        raise ValueError("feature_names must match row width")
    rng = random.Random(seed)
    baseline = _accuracy(model_fn, rows, y_true)
    importance: dict[str, float] = {}
    for column in range(width):
        drops = []
        for _ in range(repeats):
            shuffled = [row[column] for row in rows]
            rng.shuffle(shuffled)
            perturbed = [
                [shuffled[i] if j == column else value for j, value in enumerate(row)]
                for i, row in enumerate(rows)
            ]
            drops.append(baseline - _accuracy(model_fn, perturbed, y_true))
        importance[names[column]] = mean(drops)
    ranked = sorted(importance.items(), key=lambda item: item[1], reverse=True)
    return {
        "baseline_accuracy": baseline,
        "importance": importance,
        "ranking": [name for name, _ in ranked],
    }


def local_ablation_explanation(
    model_fn: Callable[[Sequence[float]], float],
    row: Sequence[float],
    feature_names: Sequence[str] | None = None,
    baseline_value: float = 0.0,
) -> dict:
    """Score change when each feature of one row is replaced by a baseline.

    Positive contribution means the feature pushes the score up relative to
    the baseline value.
    """
    names = (
        list(feature_names)
        if feature_names
        else [f"feature_{i}" for i in range(len(row))]
    )
    if len(names) != len(row):
        raise ValueError("feature_names must match row width")
    original = model_fn(row)
    contributions: dict[str, float] = {}
    for i, name in enumerate(names):
        ablated = list(row)
        ablated[i] = baseline_value
        contributions[name] = original - model_fn(ablated)
    ranked = sorted(contributions.items(), key=lambda item: abs(item[1]), reverse=True)
    return {
        "score": original,
        "contributions": contributions,
        "ranking": [name for name, _ in ranked],
        "top_feature": ranked[0][0] if ranked else None,
    }


def explanation_stability(
    model_fn: Callable[[Sequence[float]], float],
    rows: Sequence[Sequence[float]],
    perturb_fn: Callable[[Sequence[float]], Sequence[float]],
    feature_names: Sequence[str] | None = None,
) -> dict:
    """How much local explanations move under small input perturbations.

    Stability is 1 minus the mean normalised absolute contribution change,
    clipped to [0, 1]. Identical explanations score 1.
    """
    if not rows:
        raise ValueError("at least one row is required")
    changes: list[float] = []
    top_kept = 0
    for row in rows:
        original = local_ablation_explanation(model_fn, row, feature_names)
        perturbed = local_ablation_explanation(
            model_fn, perturb_fn(row), feature_names
        )
        scale = sum(abs(v) for v in original["contributions"].values()) or 1.0
        change = sum(
            abs(original["contributions"][name] - perturbed["contributions"][name])
            for name in original["contributions"]
        ) / scale
        changes.append(min(change, 1.0))
        top_kept += int(original["top_feature"] == perturbed["top_feature"])
    return {
        "stability": 1.0 - mean(changes),
        "mean_explanation_change": mean(changes),
        "top_feature_retention": top_kept / len(rows),
        "rows": len(rows),
    }


def explainability_report(
    model_fn: ModelFn,
    score_fn: Callable[[Sequence[float]], float],
    rows: Sequence[Sequence[float]],
    y_true: Sequence[int],
    perturb_fn: Callable[[Sequence[float]], Sequence[float]],
    feature_names: Sequence[str] | None = None,
    sample_size: int = 25,
) -> dict:
    """Complete explainability section for an audit report."""
    importance = permutation_importance(model_fn, rows, y_true, feature_names)
    stability = explanation_stability(
        score_fn, rows[:sample_size], perturb_fn, feature_names
    )
    return {
        "permutation_importance": importance,
        "stability": stability,
        "example_explanation": local_ablation_explanation(
            score_fn, rows[0], feature_names
        ),
    }
