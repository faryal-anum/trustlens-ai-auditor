"""TrustLens AI Auditor: pre deployment trustworthiness audits for classifiers.

Dependency free Python toolkit covering fairness, calibration, robustness,
drift, explainability, leakage, a composite trust score with release gates,
and JSON, Markdown model card and HTML dashboard reports.
"""
from .calibration import (
    brier_score,
    calibration_report,
    confidence_accuracy_gap,
    expected_calibration_error,
    reliability_bins,
    selective_prediction_curve,
)
from .drift import (
    distribution_kl,
    drift_report,
    feature_mean_shift,
    kl_divergence,
    population_stability_index,
    prediction_distribution_shift,
)
from .explainability import (
    explainability_report,
    explanation_stability,
    local_ablation_explanation,
    permutation_importance,
)
from .fairness import (
    demographic_parity_difference,
    disparate_impact_ratio,
    equal_opportunity_difference,
    equalized_odds,
    fairness_report,
    group_metrics,
)
from .leakage import (
    leakage_report,
    near_duplicate_detection,
    target_leakage_scan,
    temporal_leakage_check,
    train_test_overlap,
)
from .report import (
    build_audit_report,
    html_dashboard,
    markdown_model_card,
    to_json,
)
from .risk import component_scores, grade, release_gates, trust_score
from .robustness import (
    feature_dropout_perturbation,
    numeric_noise_perturbation,
    perturbation_consistency,
    robustness_report,
    stability_score,
    text_consistency,
    text_perturbations,
    worst_group_accuracy,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "brier_score",
    "build_audit_report",
    "calibration_report",
    "component_scores",
    "confidence_accuracy_gap",
    "demographic_parity_difference",
    "disparate_impact_ratio",
    "distribution_kl",
    "drift_report",
    "equal_opportunity_difference",
    "equalized_odds",
    "expected_calibration_error",
    "explainability_report",
    "explanation_stability",
    "fairness_report",
    "feature_dropout_perturbation",
    "feature_mean_shift",
    "grade",
    "group_metrics",
    "html_dashboard",
    "kl_divergence",
    "leakage_report",
    "local_ablation_explanation",
    "markdown_model_card",
    "near_duplicate_detection",
    "numeric_noise_perturbation",
    "permutation_importance",
    "perturbation_consistency",
    "population_stability_index",
    "prediction_distribution_shift",
    "reliability_bins",
    "release_gates",
    "robustness_report",
    "selective_prediction_curve",
    "stability_score",
    "target_leakage_scan",
    "temporal_leakage_check",
    "text_consistency",
    "text_perturbations",
    "to_json",
    "train_test_overlap",
    "trust_score",
    "worst_group_accuracy",
]
