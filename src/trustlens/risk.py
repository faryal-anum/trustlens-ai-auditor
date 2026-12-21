"""Composite trust score and release gates.

The score is a transparent weighted blend of six component scores. Gates are
separate from the score on purpose: a high average must never hide a single
blocking failure, exactly like a flight readiness review.
"""
from __future__ import annotations

WEIGHTS = {
    "fairness": 0.22,
    "calibration": 0.18,
    "robustness": 0.18,
    "drift": 0.14,
    "explainability": 0.12,
    "leakage": 0.16,
}


def _clamp(value: float) -> float:
    return max(0.0, min(100.0, value))


def grade(score: float) -> str:
    if score >= 90:
        return "A"
    if score >= 80:
        return "B"
    if score >= 70:
        return "C"
    if score >= 60:
        return "D"
    return "F"


def _gate(name: str, status: str, message: str) -> dict:
    return {"name": name, "status": status, "message": message}


def component_scores(audit: dict) -> dict[str, float | None]:
    """Score each audited dimension 0 to 100; missing sections score None."""
    scores: dict[str, float | None] = {name: None for name in WEIGHTS}

    fairness = audit.get("fairness")
    if fairness:
        worst_gap = max(
            fairness.get("demographic_parity_difference", 0.0),
            fairness.get("equal_opportunity_difference", 0.0),
            fairness.get("equalized_odds", {}).get("difference", 0.0),
        )
        score = 100.0 - 220.0 * worst_gap
        ratio = fairness.get("disparate_impact_ratio", 1.0)
        if ratio < 0.8:
            score -= (0.8 - ratio) * 60.0
        scores["fairness"] = _clamp(score)

    calibration = audit.get("calibration")
    if calibration:
        scores["calibration"] = _clamp(
            100.0
            - 260.0 * calibration.get("expected_calibration_error", 0.0)
            - 60.0 * calibration.get("brier_score", 0.0)
        )

    robustness = audit.get("robustness")
    if robustness:
        stability = robustness.get("stability_score")
        if stability is None:
            stability = robustness.get("perturbation", {}).get("consistency", 0.0)
        scores["robustness"] = _clamp(100.0 * stability)

    drift = audit.get("drift")
    if drift:
        scores["drift"] = _clamp(100.0 - 220.0 * drift.get("max_psi", 0.0))

    explainability = audit.get("explainability")
    if explainability:
        stability = explainability.get("stability", {}).get("stability", 0.0)
        scores["explainability"] = _clamp(100.0 * stability)

    leakage = audit.get("leakage")
    if leakage:
        score = 100.0
        score -= 120.0 * leakage.get("overlap", {}).get("overlap_ratio", 0.0)
        score -= 80.0 * leakage.get("near_duplicates", {}).get(
            "near_duplicate_ratio", 0.0
        )
        max_corr = leakage.get("target_leakage", {}).get(
            "max_absolute_correlation", 0.0
        )
        if max_corr >= 0.98:
            score -= 45.0
        elif max_corr >= 0.90:
            score -= 20.0
        if leakage.get("temporal", {}).get("temporal_leakage"):
            score -= 35.0
        scores["leakage"] = _clamp(score)

    return scores


def release_gates(audit: dict) -> list[dict]:
    """Pass, warn or fail gates with human readable reasons."""
    gates: list[dict] = []

    fairness = audit.get("fairness")
    if fairness:
        gap = fairness.get("equal_opportunity_difference", 0.0)
        ratio = fairness.get("disparate_impact_ratio", 1.0)
        if gap > 0.20 or ratio < 0.60:
            gates.append(_gate("fairness", "fail",
                               f"equal opportunity gap {gap:.3f}, disparate impact {ratio:.3f}"))
        elif gap > 0.10 or ratio < 0.80:
            gates.append(_gate("fairness", "warn",
                               f"equal opportunity gap {gap:.3f}, disparate impact {ratio:.3f}"))
        else:
            gates.append(_gate("fairness", "pass",
                               f"equal opportunity gap {gap:.3f}, disparate impact {ratio:.3f}"))
    else:
        gates.append(_gate("fairness", "warn", "fairness was not audited"))

    calibration = audit.get("calibration")
    if calibration:
        ece = calibration.get("expected_calibration_error", 0.0)
        status = "fail" if ece > 0.15 else "warn" if ece > 0.08 else "pass"
        gates.append(_gate("calibration", status, f"expected calibration error {ece:.3f}"))
    else:
        gates.append(_gate("calibration", "warn", "calibration was not audited"))

    robustness = audit.get("robustness")
    if robustness:
        stability = robustness.get("stability_score", 0.0)
        status = "fail" if stability < 0.70 else "warn" if stability < 0.85 else "pass"
        gates.append(_gate("robustness", status, f"stability score {stability:.3f}"))
    else:
        gates.append(_gate("robustness", "warn", "robustness was not audited"))

    drift = audit.get("drift")
    if drift:
        psi = drift.get("max_psi", 0.0)
        status = "fail" if psi >= 0.25 else "warn" if psi >= 0.10 else "pass"
        gates.append(_gate("drift", status, f"max population stability index {psi:.3f}"))
    else:
        gates.append(_gate("drift", "warn", "drift was not audited"))

    explainability = audit.get("explainability")
    if explainability:
        stability = explainability.get("stability", {}).get("stability", 0.0)
        status = "fail" if stability < 0.50 else "warn" if stability < 0.75 else "pass"
        gates.append(_gate("explainability", status,
                           f"explanation stability {stability:.3f}"))
    else:
        gates.append(_gate("explainability", "warn", "explainability was not audited"))

    leakage = audit.get("leakage")
    if leakage:
        overlap = leakage.get("overlap", {}).get("overlap_ratio", 0.0)
        max_corr = leakage.get("target_leakage", {}).get(
            "max_absolute_correlation", 0.0
        )
        temporal = leakage.get("temporal", {}).get("temporal_leakage", False)
        if overlap > 0.01 or max_corr >= 0.98 or temporal:
            gates.append(_gate("leakage", "fail",
                               f"overlap {overlap:.3f}, max target correlation {max_corr:.3f}, temporal leakage {temporal}"))
        elif overlap > 0 or max_corr >= 0.90:
            gates.append(_gate("leakage", "warn",
                               f"overlap {overlap:.3f}, max target correlation {max_corr:.3f}"))
        else:
            gates.append(_gate("leakage", "pass", "no leakage signals detected"))
    else:
        gates.append(_gate("leakage", "warn", "leakage was not audited"))

    return gates


def trust_score(audit: dict) -> dict:
    """Composite 0 to 100 trust score, grade, gates and release verdict."""
    components = component_scores(audit)
    present = {k: v for k, v in components.items() if v is not None}
    if not present:
        raise ValueError("audit contains no recognised sections")
    weight_total = sum(WEIGHTS[k] for k in present)
    score = sum(WEIGHTS[k] * v for k, v in present.items()) / weight_total
    gates = release_gates(audit)
    blocking = [g for g in gates if g["status"] == "fail"]
    warnings = [g for g in gates if g["status"] == "warn"]
    if blocking:
        verdict = "DO NOT RELEASE"
    elif warnings:
        verdict = "RELEASE WITH WARNINGS"
    else:
        verdict = "RELEASE"
    return {
        "score": round(score, 1),
        "grade": grade(score),
        "verdict": verdict,
        "component_scores": {
            k: (round(v, 1) if v is not None else None)
            for k, v in components.items()
        },
        "weights": dict(WEIGHTS),
        "gates": gates,
        "blocking_issues": [f"{g['name']}: {g['message']}" for g in blocking],
        "warnings": [f"{g['name']}: {g['message']}" for g in warnings],
    }
