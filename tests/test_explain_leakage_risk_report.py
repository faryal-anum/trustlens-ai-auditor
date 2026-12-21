import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trustlens import __version__  # noqa: E402
from trustlens.cli import main as cli_main  # noqa: E402
from trustlens.explainability import (  # noqa: E402
    explanation_stability,
    local_ablation_explanation,
    permutation_importance,
)
from trustlens.leakage import (  # noqa: E402
    leakage_report,
    near_duplicate_detection,
    target_leakage_scan,
    temporal_leakage_check,
    train_test_overlap,
)
from trustlens.report import (  # noqa: E402
    build_audit_report,
    html_dashboard,
    markdown_model_card,
    to_json,
)
from trustlens.risk import grade, trust_score  # noqa: E402


def rule_model(row):
    return 1 if row[0] + row[1] > 1.0 else 0


def rule_score(row):
    return max(0.0, min(1.0, (row[0] + row[1]) / 2.0))


ROWS = [[0.9, 0.8], [0.1, 0.2], [0.7, 0.6], [0.2, 0.1], [0.8, 0.9], [0.0, 0.3]]
Y = [rule_model(row) for row in ROWS]


class ExplainabilityTests(unittest.TestCase):
    def test_permutation_importance_ranking(self):
        result = permutation_importance(
            rule_model, ROWS, Y, feature_names=["a", "b"], repeats=3
        )
        self.assertEqual(set(result["ranking"]), {"a", "b"})
        self.assertAlmostEqual(result["baseline_accuracy"], 1.0)

    def test_local_ablation_top_feature(self):
        result = local_ablation_explanation(
            rule_score, [0.9, 0.1], feature_names=["a", "b"]
        )
        self.assertEqual(result["top_feature"], "a")
        self.assertGreater(result["contributions"]["a"], 0)

    def test_explanation_stability_identity_perturbation(self):
        result = explanation_stability(
            rule_score, ROWS, lambda row: list(row), feature_names=["a", "b"]
        )
        self.assertAlmostEqual(result["stability"], 1.0)
        self.assertAlmostEqual(result["top_feature_retention"], 1.0)

    def test_feature_name_mismatch_raises(self):
        with self.assertRaises(ValueError):
            local_ablation_explanation(rule_score, [0.5, 0.5], ["only"])


class LeakageTests(unittest.TestCase):
    def test_exact_overlap_detected(self):
        result = train_test_overlap([(1, 2), (3, 4)], [(3, 4), (5, 6)])
        self.assertEqual(result["overlapping_rows"], 1)
        self.assertAlmostEqual(result["overlap_ratio"], 0.5)

    def test_no_overlap(self):
        result = train_test_overlap([(1,)], [(2,)])
        self.assertEqual(result["overlap_ratio"], 0.0)

    def test_near_duplicate_text(self):
        result = near_duplicate_detection(
            ["the quick brown fox jumps"],
            ["the quick brown fox jumps", "completely different words here"],
        )
        self.assertEqual(result["near_duplicates"], 1)

    def test_target_leakage_flagged(self):
        y = [0, 1, 0, 1, 0, 1]
        result = target_leakage_scan(
            {"leaky": [float(v) for v in y], "noise": [0.1, 0.4, 0.2, 0.3, 0.5, 0.6]},
            y,
        )
        self.assertIn("leaky", result["flagged_features"])
        self.assertAlmostEqual(result["max_absolute_correlation"], 1.0)

    def test_temporal_leakage_detected(self):
        result = temporal_leakage_check([1, 2, 10], [5, 6])
        self.assertTrue(result["temporal_leakage"])

    def test_temporal_clean_split(self):
        result = temporal_leakage_check([1, 2], [3, 4])
        self.assertFalse(result["temporal_leakage"])

    def test_leakage_report_checks_run(self):
        report = leakage_report(
            train_rows=[(1,)], test_rows=[(2,)],
            features={"x": [0.1, 0.2]}, y_true=[0, 1],
            train_times=[1], test_times=[2],
        )
        self.assertEqual(
            set(report["checks_run"]),
            {"overlap", "near_duplicates", "target_leakage", "temporal"},
        )


def strong_audit():
    return {
        "fairness": {
            "demographic_parity_difference": 0.02,
            "equal_opportunity_difference": 0.03,
            "equalized_odds": {"difference": 0.04},
            "disparate_impact_ratio": 0.95,
        },
        "calibration": {"expected_calibration_error": 0.02, "brier_score": 0.10},
        "robustness": {"stability_score": 0.93},
        "drift": {"max_psi": 0.04},
        "explainability": {"stability": {"stability": 0.9}},
        "leakage": {"overlap": {"overlap_ratio": 0.0}},
    }


class RiskTests(unittest.TestCase):
    def test_strong_audit_releases(self):
        result = trust_score(strong_audit())
        self.assertEqual(result["verdict"], "RELEASE")
        self.assertGreaterEqual(result["score"], 85)

    def test_blocking_gate_overrides_score(self):
        audit = strong_audit()
        audit["leakage"] = {
            "overlap": {"overlap_ratio": 0.5},
            "temporal": {"temporal_leakage": True},
        }
        result = trust_score(audit)
        self.assertEqual(result["verdict"], "DO NOT RELEASE")
        self.assertTrue(result["blocking_issues"])

    def test_missing_sections_warn(self):
        result = trust_score({"calibration": {"expected_calibration_error": 0.01,
                                              "brier_score": 0.05}})
        self.assertEqual(result["verdict"], "RELEASE WITH WARNINGS")
        self.assertIsNone(result["component_scores"]["fairness"])

    def test_empty_audit_raises(self):
        with self.assertRaises(ValueError):
            trust_score({})

    def test_grades(self):
        self.assertEqual(grade(95), "A")
        self.assertEqual(grade(85), "B")
        self.assertEqual(grade(75), "C")
        self.assertEqual(grade(65), "D")
        self.assertEqual(grade(40), "F")


class ReportAndCliTests(unittest.TestCase):
    def setUp(self):
        self.y_true = [1, 0, 1, 0, 1, 0] * 20
        self.y_score = [0.98, 0.02, 0.95, 0.05, 0.9, 0.1] * 20
        self.y_pred = [1 if s >= 0.5 else 0 for s in self.y_score]
        self.groups = ["a", "a", "b", "b", "a", "a"] * 20

    def test_build_audit_report(self):
        report = build_audit_report(
            self.y_true, self.y_pred, self.y_score, groups=self.groups,
            reference_scores=self.y_score, model_name="Test model",
        )
        self.assertIn("trust", report)
        self.assertIn("fairness", report)
        self.assertIn("drift", report)

    def test_json_round_trip(self):
        report = build_audit_report(self.y_true, self.y_pred, self.y_score)
        parsed = json.loads(to_json(report))
        self.assertEqual(parsed["rows"], 120)

    def test_markdown_model_card(self):
        report = build_audit_report(
            self.y_true, self.y_pred, self.y_score, groups=self.groups,
            model_name="Card model",
        )
        card = markdown_model_card(report)
        self.assertIn("# Model Card: Card model", card)
        self.assertIn("Release gates", card)
        self.assertIn("Limitations", card)

    def test_html_dashboard_self_contained(self):
        report = build_audit_report(self.y_true, self.y_pred, self.y_score)
        page = html_dashboard(report)
        self.assertIn("<svg", page)
        self.assertIn("TrustLens AI Auditor", page)
        self.assertNotIn("http://", page)
        self.assertNotIn("https://", page)

    def test_cli_writes_reports_and_exits_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "predictions.csv"
            lines = ["y_true,y_pred,y_score,group"]
            for truth, pred, score, group in zip(
                self.y_true, self.y_pred, self.y_score, self.groups
            ):
                lines.append(f"{truth},{pred},{score},{group}")
            csv_path.write_text("\n".join(lines), encoding="utf-8")
            out_dir = Path(tmp) / "out"
            code = cli_main([str(csv_path), "--out-dir", str(out_dir)])
            self.assertEqual(code, 0)
            self.assertTrue((out_dir / "report.json").exists())
            self.assertTrue((out_dir / "model-card.md").exists())
            self.assertTrue((out_dir / "dashboard.html").exists())

    def test_cli_min_score_gate_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "predictions.csv"
            csv_path.write_text(
                "y_true,y_pred,y_score,group\n1,1,0.9,a\n0,0,0.1,a\n1,1,0.9,b\n0,0,0.1,b\n",
                encoding="utf-8",
            )
            code = cli_main(
                [str(csv_path), "--out-dir", str(Path(tmp) / "out"),
                 "--min-score", "99.9"]
            )
            self.assertEqual(code, 1)

    def test_cli_missing_column_exit_two(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "bad.csv"
            csv_path.write_text("y_true,y_pred\n1,1\n", encoding="utf-8")
            self.assertEqual(cli_main([str(csv_path)]), 2)

    def test_version_exposed(self):
        self.assertEqual(__version__, "1.0.0")


if __name__ == "__main__":
    unittest.main()
