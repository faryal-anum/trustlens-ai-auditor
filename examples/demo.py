"""Full TrustLens audit on synthetic loan approval style data.

All data here is synthetic and generated with a fixed seed. No real people,
no real lending decisions. Run: python examples/demo.py
"""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trustlens import (  # noqa: E402
    build_audit_report,
    explainability_report,
    leakage_report,
    numeric_noise_perturbation,
    feature_dropout_perturbation,
    robustness_report,
)

FEATURES = ["income_k", "debt_ratio", "credit_history_years", "employment_years"]


def true_probability(row: list[float]) -> float:
    income, debt, history, employment = row
    logit = (
        -1.15
        + 0.030 * income
        - 2.4 * debt
        + 0.16 * history
        + 0.10 * employment
    )
    return 1.0 / (1.0 + math.exp(-logit))


def model_score(row: list[float]) -> float:
    """Slightly imperfect model: underweights employment history."""
    income, debt, history, employment = row
    logit = -1.05 + 0.029 * income - 2.2 * debt + 0.15 * history + 0.05 * employment
    return 1.0 / (1.0 + math.exp(-logit))


def generate(n: int, seed: int, income_shift: float = 0.0):
    rng = random.Random(seed)
    rows, groups, y_true, y_score, y_pred = [], [], [], [], []
    for i in range(n):
        group = "group_a" if i % 2 == 0 else "group_b"
        row = [
            max(12.0, rng.gauss(62 + income_shift, 22)),
            min(0.85, max(0.03, rng.gauss(0.34, 0.14))),
            max(0.0, rng.gauss(7.5, 4.2)),
            max(0.0, rng.gauss(5.5, 3.8)),
        ]
        score = model_score(row)
        # Small threshold difference for group_b, planted so the fairness
        # audit has something real to find in this synthetic example.
        threshold = 0.50 if group == "group_a" else 0.54
        rows.append(row)
        groups.append(group)
        y_true.append(1 if rng.random() < true_probability(row) else 0)
        y_score.append(score)
        y_pred.append(1 if score >= threshold else 0)
    return rows, groups, y_true, y_score, y_pred


def main() -> int:
    rows, groups, y_true, y_score, y_pred = generate(1200, seed=7)
    reference_rows, _, _, reference_scores, _ = generate(1200, seed=11, income_shift=-4)

    predict = lambda row: 1 if model_score(row) >= 0.5 else 0  # noqa: E731
    robustness = robustness_report(
        predict,
        rows[:300],
        [numeric_noise_perturbation(0.04, seed=3), feature_dropout_perturbation(0.15, seed=5)],
        y_true=y_true,
        y_pred=y_pred,
        groups=groups,
    )
    explainability = explainability_report(
        predict,
        model_score,
        rows[:400],
        y_true[:400],
        numeric_noise_perturbation(0.03, seed=9),
        feature_names=FEATURES,
    )
    features = {
        name: [row[i] for row in rows] for i, name in enumerate(FEATURES)
    }
    reference_features = {
        name: [row[i] for row in reference_rows] for i, name in enumerate(FEATURES)
    }
    leakage = leakage_report(
        train_rows=[tuple(round(v, 3) for v in row) for row in rows[:800]],
        test_rows=[tuple(round(v, 3) for v in row) for row in rows[800:]],
        features=features,
        y_true=y_true,
        train_times=list(range(800)),
        test_times=list(range(800, 1200)),
    )

    report = build_audit_report(
        y_true,
        y_pred,
        y_score,
        groups=groups,
        reference_scores=reference_scores,
        reference_features=reference_features,
        current_features=features,
        robustness=robustness,
        explainability=explainability,
        leakage=leakage,
        model_name="Synthetic loan approval classifier (demo)",
        dataset_note="Synthetic data generated in examples/demo.py with a fixed seed.",
    )

    trust = report["trust"]
    print("TrustLens AI Auditor demo (synthetic data)")
    print(f"Rows audited: {report['rows']}  Accuracy: {report['accuracy']:.3f}")
    print(f"Trust score: {trust['score']} / 100 (grade {trust['grade']})")
    print(f"Verdict: {trust['verdict']}")
    print("Component scores:")
    for name, score in trust["component_scores"].items():
        print(f"  {name:<16} {score}")
    print("Release gates:")
    for gate in trust["gates"]:
        print(f"  [{gate['status'].upper():4}] {gate['name']}: {gate['message']}")
    fairness = report["fairness"]
    print(
        "Fairness: equal opportunity gap "
        f"{fairness['equal_opportunity_difference']:.3f}, disparate impact "
        f"{fairness['disparate_impact_ratio']:.3f}"
    )
    calibration = report["calibration"]
    print(
        f"Calibration: ECE {calibration['expected_calibration_error']:.3f}, "
        f"Brier {calibration['brier_score']:.3f}"
    )
    print(f"Drift: max PSI {report['drift']['max_psi']:.3f} ({report['drift']['alert']})")
    print(
        "Top feature: "
        + explainability["permutation_importance"]["ranking"][0]
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
