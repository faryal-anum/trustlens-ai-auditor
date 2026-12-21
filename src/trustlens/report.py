"""Audit orchestration and report rendering: JSON, model card, HTML."""
from __future__ import annotations

import html
import json
from typing import Hashable, Mapping, Sequence

from . import calibration as calibration_module
from . import drift as drift_module
from . import fairness as fairness_module
from .risk import trust_score


def build_audit_report(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_score: Sequence[float],
    groups: Sequence[Hashable] | None = None,
    reference_scores: Sequence[float] | None = None,
    reference_features: Mapping[str, Sequence[float]] | None = None,
    current_features: Mapping[str, Sequence[float]] | None = None,
    robustness: dict | None = None,
    explainability: dict | None = None,
    leakage: dict | None = None,
    model_name: str = "Unnamed model",
    dataset_note: str = "",
) -> dict:
    """Run the standard audit sections and attach the trust score."""
    if not (len(y_true) == len(y_pred) == len(y_score)) or not y_true:
        raise ValueError("y_true, y_pred and y_score must be non empty and equal")
    audit: dict = {
        "model_name": model_name,
        "dataset_note": dataset_note,
        "rows": len(y_true),
        "accuracy": sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true),
        "calibration": calibration_module.calibration_report(y_true, y_score),
    }
    if groups is not None:
        audit["fairness"] = fairness_module.fairness_report(y_true, y_pred, groups)
    if reference_features is not None and current_features is not None:
        audit["drift"] = drift_module.drift_report(
            reference_features, current_features, reference_scores, list(y_score)
        )
    elif reference_scores is not None:
        audit["drift"] = drift_module.drift_report(
            {}, {}, reference_scores, list(y_score)
        )
    if robustness is not None:
        audit["robustness"] = robustness
    if explainability is not None:
        audit["explainability"] = explainability
    if leakage is not None:
        audit["leakage"] = leakage
    audit["trust"] = trust_score(audit)
    return audit


def to_json(report: dict, indent: int = 2) -> str:
    """Serialise an audit report as JSON."""
    return json.dumps(report, indent=indent, default=str)


def _fmt(value: object) -> str:
    if value is None:
        return "not audited"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def markdown_model_card(report: dict) -> str:
    """Render a Markdown model card from an audit report."""
    trust = report.get("trust", {})
    lines = [
        f"# Model Card: {report.get('model_name', 'Unnamed model')}",
        "",
        f"**Trust score:** {trust.get('score', 'n/a')} / 100 "
        f"(grade {trust.get('grade', 'n/a')})  ",
        f"**Release verdict:** {trust.get('verdict', 'n/a')}  ",
        f"**Audit rows:** {report.get('rows', 'n/a')}  ",
        f"**Accuracy:** {_fmt(report.get('accuracy'))}",
        "",
    ]
    if report.get("dataset_note"):
        lines += [f"Dataset note: {report['dataset_note']}", ""]
    lines += ["## Component scores", "", "| Dimension | Score |", "|---|---|"]
    for name, score in trust.get("component_scores", {}).items():
        lines.append(f"| {name} | {_fmt(score)} |")
    lines += ["", "## Release gates", "", "| Gate | Status | Detail |", "|---|---|---|"]
    for gate in trust.get("gates", []):
        lines.append(f"| {gate['name']} | {gate['status'].upper()} | {gate['message']} |")

    fairness = report.get("fairness")
    if fairness:
        lines += [
            "",
            "## Fairness",
            "",
            f"- Demographic parity difference: {_fmt(fairness['demographic_parity_difference'])}",
            f"- Equal opportunity difference: {_fmt(fairness['equal_opportunity_difference'])}",
            f"- Equalized odds difference: {_fmt(fairness['equalized_odds']['difference'])}",
            f"- Disparate impact ratio: {_fmt(fairness['disparate_impact_ratio'])}",
        ]
    calibration = report.get("calibration")
    if calibration:
        lines += [
            "",
            "## Calibration",
            "",
            f"- Expected calibration error: {_fmt(calibration['expected_calibration_error'])}",
            f"- Brier score: {_fmt(calibration['brier_score'])}",
            f"- Confidence accuracy gap: {_fmt(calibration['confidence_accuracy_gap'])}",
        ]
    drift = report.get("drift")
    if drift:
        lines += ["", "## Drift", "", f"- Max PSI: {_fmt(drift['max_psi'])} ({drift['alert']})"]
    if trust.get("blocking_issues"):
        lines += ["", "## Blocking issues", ""]
        lines += [f"- {issue}" for issue in trust["blocking_issues"]]
    lines += [
        "",
        "## Limitations",
        "",
        "Metrics describe the audited sample only. Fairness metrics depend on "
        "the group labels supplied, calibration on the score distribution, "
        "and drift on the chosen reference window. A passing audit is "
        "evidence for release review, not a guarantee of safe behaviour.",
        "",
        "Generated by TrustLens AI Auditor.",
        "",
    ]
    return "\n".join(lines)


def _bar(label: str, value: float | None, colour: str) -> str:
    width = 0 if value is None else max(0.0, min(100.0, value))
    shown = "n/a" if value is None else f"{value:.1f}"
    return (
        f'<div class="row"><span>{html.escape(label)}</span>'
        f'<div class="track"><div class="fill" style="width:{width:.1f}%;'
        f'background:{colour}"></div></div><strong>{shown}</strong></div>'
    )


def html_dashboard(report: dict) -> str:
    """Self contained HTML dashboard with inline CSS and an SVG score ring."""
    trust = report.get("trust", {})
    score = float(trust.get("score", 0.0))
    circumference = 2 * 3.141592653589793 * 84
    filled = circumference * score / 100.0
    colours = {
        "fairness": "#8b7cf0",
        "calibration": "#38bdf8",
        "robustness": "#34d399",
        "drift": "#fbbf24",
        "explainability": "#f472b6",
        "leakage": "#fb7185",
    }
    bars = "\n".join(
        _bar(name.title(), value, colours.get(name, "#94a3b8"))
        for name, value in trust.get("component_scores", {}).items()
    )
    gate_rows = "\n".join(
        f'<tr><td>{html.escape(g["name"])}</td>'
        f'<td class="{g["status"]}">{g["status"].upper()}</td>'
        f'<td>{html.escape(g["message"])}</td></tr>'
        for g in trust.get("gates", [])
    )
    title = html.escape(str(report.get("model_name", "Unnamed model")))
    verdict = html.escape(str(trust.get("verdict", "n/a")))
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>TrustLens Audit: {title}</title>
<style>
body {{ margin:0; font-family: Inter, Segoe UI, Arial, sans-serif; background:#0b1020; color:#e5e7eb; }}
main {{ max-width:1080px; margin:0 auto; padding:40px 24px 64px; }}
h1 {{ font-size:34px; margin:0 0 6px; }} .sub {{ color:#94a3b8; margin-bottom:28px; }}
.grid {{ display:grid; grid-template-columns:300px 1fr; gap:24px; }}
.card {{ background:#111827; border:1px solid #1f2937; border-radius:18px; padding:24px; }}
.ring {{ display:block; margin:0 auto; }} .verdict {{ text-align:center; font-weight:700; letter-spacing:.08em; }}
.row {{ display:grid; grid-template-columns:150px 1fr 56px; gap:14px; align-items:center; margin:14px 0; }}
.track {{ height:12px; background:#1f2937; border-radius:999px; overflow:hidden; }}
.fill {{ height:100%; border-radius:999px; }}
table {{ width:100%; border-collapse:collapse; margin-top:16px; }}
td {{ padding:10px 8px; border-bottom:1px solid #1f2937; }}
.pass {{ color:#34d399; font-weight:700; }} .warn {{ color:#fbbf24; font-weight:700; }}
.fail {{ color:#fb7185; font-weight:700; }}
@media (max-width:760px) {{ .grid {{ grid-template-columns:1fr; }} }}
</style>
</head>
<body>
<main>
<h1>TrustLens AI Auditor</h1>
<div class="sub">{title} · {report.get('rows', 'n/a')} audit rows · accuracy {_fmt(report.get('accuracy'))}</div>
<div class="grid">
<section class="card">
<svg class="ring" width="220" height="220" viewBox="0 0 220 220" role="img" aria-label="Trust score {score:.1f} of 100">
<circle cx="110" cy="110" r="84" fill="none" stroke="#1f2937" stroke-width="16"/>
<circle cx="110" cy="110" r="84" fill="none" stroke="#8b7cf0" stroke-width="16"
 stroke-linecap="round" stroke-dasharray="{filled:.1f} {circumference:.1f}"
 transform="rotate(-90 110 110)"/>
<text x="110" y="108" text-anchor="middle" fill="#f9fafb" font-size="46" font-weight="700">{score:.1f}</text>
<text x="110" y="138" text-anchor="middle" fill="#94a3b8" font-size="15">grade {html.escape(str(trust.get('grade', 'n/a')))} / 100</text>
</svg>
<div class="verdict">{verdict}</div>
</section>
<section class="card"><h2>Component scores</h2>{bars}</section>
</div>
<section class="card" style="margin-top:24px"><h2>Release gates</h2>
<table>{gate_rows}</table></section>
</main>
</body>
</html>
"""
