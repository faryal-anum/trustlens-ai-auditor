import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trustlens.calibration import (  # noqa: E402
    brier_score,
    calibration_report,
    confidence_accuracy_gap,
    expected_calibration_error,
    reliability_bins,
    selective_prediction_curve,
)
from trustlens.fairness import (  # noqa: E402
    demographic_parity_difference,
    disparate_impact_ratio,
    equal_opportunity_difference,
    equalized_odds,
    fairness_report,
    group_metrics,
)


class FairnessTests(unittest.TestCase):
    def setUp(self):
        self.y_true = [1, 1, 0, 0, 1, 1, 0, 0]
        self.y_pred = [1, 0, 0, 0, 1, 1, 1, 0]
        self.groups = ["a"] * 4 + ["b"] * 4

    def test_group_metrics_counts(self):
        metrics = group_metrics(self.y_true, self.y_pred, self.groups)
        self.assertEqual(metrics["a"]["n"], 4)
        self.assertAlmostEqual(metrics["a"]["selection_rate"], 0.25)
        self.assertAlmostEqual(metrics["b"]["tpr"], 1.0)

    def test_small_group_warning(self):
        metrics = group_metrics(self.y_true, self.y_pred, self.groups)
        self.assertTrue(any("small group" in w for w in metrics["a"]["warnings"]))

    def test_demographic_parity(self):
        self.assertAlmostEqual(
            demographic_parity_difference(self.y_true, self.y_pred, self.groups), 0.5
        )

    def test_equal_opportunity(self):
        self.assertAlmostEqual(
            equal_opportunity_difference(self.y_true, self.y_pred, self.groups), 0.5
        )

    def test_equalized_odds(self):
        result = equalized_odds(self.y_true, self.y_pred, self.groups)
        self.assertAlmostEqual(result["tpr_difference"], 0.5)
        self.assertAlmostEqual(result["difference"], 0.5)

    def test_disparate_impact(self):
        self.assertAlmostEqual(
            disparate_impact_ratio(self.y_true, self.y_pred, self.groups), 1 / 3
        )

    def test_single_group_gaps_zero_with_warning(self):
        report = fairness_report([1, 0], [1, 0], ["only", "only"])
        self.assertEqual(report["demographic_parity_difference"], 0.0)
        self.assertTrue(any("only one group" in w for w in report["warnings"]))

    def test_no_positives_tpr_none(self):
        metrics = group_metrics([0, 0], [0, 1], ["a", "a"])
        self.assertIsNone(metrics["a"]["tpr"])

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            group_metrics([], [], [])

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            group_metrics([1], [1, 0], ["a"])

    def test_non_binary_raises(self):
        with self.assertRaises(ValueError):
            group_metrics([2], [1], ["a"])


class CalibrationTests(unittest.TestCase):
    def test_perfect_calibration_ece_zero(self):
        y_true = [1] * 50 + [0] * 50
        y_score = [1.0] * 50 + [0.0] * 50
        self.assertAlmostEqual(expected_calibration_error(y_true, y_score), 0.0)
        self.assertAlmostEqual(brier_score(y_true, y_score), 0.0)

    def test_worst_brier(self):
        self.assertAlmostEqual(brier_score([1, 0], [0.0, 1.0]), 1.0)

    def test_reliability_bins_shape(self):
        table = reliability_bins([1, 0, 1], [0.9, 0.1, 0.55], bins=10)
        self.assertEqual(len(table), 10)
        self.assertEqual(sum(row["count"] for row in table), 3)

    def test_overconfidence_gap_positive(self):
        gap = confidence_accuracy_gap([0, 0, 0, 1], [0.95, 0.95, 0.95, 0.95])
        self.assertGreater(gap, 0)

    def test_selective_prediction_coverage_falls(self):
        curve = selective_prediction_curve(
            [1, 0, 1, 0], [0.99, 0.01, 0.6, 0.45]
        )
        coverages = [row["coverage"] for row in curve]
        self.assertEqual(coverages, sorted(coverages, reverse=True))

    def test_selective_prediction_empty_kept(self):
        curve = selective_prediction_curve([1], [0.5], thresholds=(0.99,))
        self.assertIsNone(curve[0]["accuracy"])
        self.assertEqual(curve[0]["coverage"], 0.0)

    def test_score_out_of_range_raises(self):
        with self.assertRaises(ValueError):
            brier_score([1], [1.5])

    def test_calibration_report_keys(self):
        report = calibration_report([1, 0], [0.8, 0.2])
        for key in ("expected_calibration_error", "brier_score", "reliability_bins"):
            self.assertIn(key, report)


if __name__ == "__main__":
    unittest.main()
