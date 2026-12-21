import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trustlens.drift import (  # noqa: E402
    drift_report,
    feature_mean_shift,
    kl_divergence,
    population_stability_index,
    prediction_distribution_shift,
    psi_alert,
)
from trustlens.robustness import (  # noqa: E402
    feature_dropout_perturbation,
    numeric_noise_perturbation,
    perturbation_consistency,
    robustness_report,
    stability_score,
    text_consistency,
    text_perturbations,
    worst_group_accuracy,
)


class RobustnessTests(unittest.TestCase):
    def test_consistent_model_scores_one(self):
        result = perturbation_consistency(
            lambda row: 1, [[1.0], [2.0]], [lambda row: [0.0]]
        )
        self.assertEqual(result["consistency"], 1.0)

    def test_fragile_model_scores_low(self):
        result = perturbation_consistency(
            lambda row: 1 if row[0] > 0 else 0,
            [[1.0]],
            [lambda row: [-1.0]],
        )
        self.assertEqual(result["consistency"], 0.0)

    def test_numeric_noise_changes_row(self):
        perturb = numeric_noise_perturbation(0.5, seed=1)
        self.assertNotEqual(perturb([10.0, 20.0]), [10.0, 20.0])

    def test_feature_dropout_full_rate(self):
        perturb = feature_dropout_perturbation(1.0, seed=1)
        self.assertEqual(perturb([1.0, 2.0]), [0.0, 0.0])

    def test_feature_dropout_bad_rate(self):
        with self.assertRaises(ValueError):
            feature_dropout_perturbation(2.0)

    def test_text_perturbations_variants(self):
        variants = text_perturbations("This is GOOD, fast!")
        self.assertTrue(variants)
        self.assertNotIn("This is GOOD, fast!", variants)

    def test_text_consistency_case_insensitive_model(self):
        result = text_consistency(
            lambda text: "pos" if "good" in text.lower() else "neg",
            ["good product", "bad product"],
        )
        self.assertGreater(result["consistency"], 0.5)

    def test_worst_group_accuracy(self):
        result = worst_group_accuracy(
            [1, 1, 0, 0], [1, 0, 0, 0], ["a", "a", "b", "b"]
        )
        self.assertEqual(result["worst_group"], "a")
        self.assertAlmostEqual(result["worst_group_accuracy"], 0.5)

    def test_stability_score_bounds(self):
        self.assertEqual(stability_score(1.0, 1.0), 1.0)
        self.assertEqual(stability_score(0.0), 0.0)

    def test_robustness_report(self):
        report = robustness_report(
            lambda row: 1,
            [[1.0]],
            [lambda row: [2.0]],
            y_true=[1, 0],
            y_pred=[1, 0],
            groups=["a", "b"],
        )
        self.assertIn("stability_score", report)
        self.assertIn("worst_group", report)

    def test_empty_inputs_raise(self):
        with self.assertRaises(ValueError):
            perturbation_consistency(lambda row: 1, [], [lambda row: row])


class DriftTests(unittest.TestCase):
    def test_identical_distributions_psi_near_zero(self):
        values = [i / 100 for i in range(100)]
        self.assertLess(population_stability_index(values, values), 0.01)

    def test_shifted_distribution_psi_high(self):
        reference = [i / 100 for i in range(100)]
        current = [0.9 + i / 1000 for i in range(100)]
        self.assertGreater(population_stability_index(reference, current), 0.25)

    def test_constant_values_psi_zero(self):
        self.assertEqual(population_stability_index([1.0] * 10, [1.0] * 10), 0.0)

    def test_kl_identical_zero(self):
        self.assertAlmostEqual(kl_divergence([0.5, 0.5], [0.5, 0.5]), 0.0, places=6)

    def test_kl_positive_when_different(self):
        self.assertGreater(kl_divergence([0.9, 0.1], [0.1, 0.9]), 0)

    def test_kl_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            kl_divergence([0.5], [0.5, 0.5])

    def test_feature_mean_shift(self):
        result = feature_mean_shift([0.0, 2.0], [2.0, 4.0])
        self.assertAlmostEqual(result["absolute_shift"], 2.0)
        self.assertAlmostEqual(result["standardised_shift"], 2.0)

    def test_psi_alert_thresholds(self):
        self.assertEqual(psi_alert(0.05), "pass")
        self.assertEqual(psi_alert(0.15), "warn")
        self.assertEqual(psi_alert(0.30), "fail")

    def test_prediction_shift_alert(self):
        reference = [i / 100 for i in range(100)]
        result = prediction_distribution_shift(reference, reference)
        self.assertEqual(result["alert"], "pass")

    def test_drift_report_features_and_alerts(self):
        report = drift_report(
            {"age": [20.0] * 50 + [30.0] * 50},
            {"age": [60.0] * 50 + [70.0] * 50},
        )
        self.assertEqual(report["alert"], "fail")
        self.assertTrue(report["alerts"])

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            population_stability_index([], [1.0])


if __name__ == "__main__":
    unittest.main()
