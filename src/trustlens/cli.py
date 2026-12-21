"""Command line interface: audit a CSV of model predictions.

Expected columns: y_true, y_pred, y_score, plus an optional group column.
Exit code is 1 when the release verdict is DO NOT RELEASE or the trust score
is below --min-score, so the CLI can gate a deployment pipeline.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from .report import build_audit_report, html_dashboard, markdown_model_card, to_json


def _read_predictions(path: Path, group_column: str | None) -> dict:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path} contains no data rows")
    required = {"y_true", "y_pred", "y_score"}
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")
    data = {
        "y_true": [int(float(row["y_true"])) for row in rows],
        "y_pred": [int(float(row["y_pred"])) for row in rows],
        "y_score": [float(row["y_score"]) for row in rows],
        "groups": None,
    }
    if group_column:
        if group_column not in rows[0]:
            raise ValueError(f"group column {group_column!r} not found")
        data["groups"] = [row[group_column] for row in rows]
    return data


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="trustlens",
        description="Audit an ML or LLM classifier for trustworthiness.",
    )
    parser.add_argument("predictions", type=Path, help="CSV with y_true, y_pred, y_score")
    parser.add_argument("--group-col", default="group",
                        help="group column name (default: group; use '' to disable)")
    parser.add_argument("--reference", type=Path, default=None,
                        help="reference predictions CSV for drift comparison")
    parser.add_argument("--model-name", default="Unnamed model")
    parser.add_argument("--out-dir", type=Path, default=Path("trustlens-report"))
    parser.add_argument("--min-score", type=float, default=0.0,
                        help="fail when the trust score is below this value")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    group_column = args.group_col or None
    try:
        data = _read_predictions(args.predictions, group_column)
        reference_scores = None
        if args.reference is not None:
            reference_scores = _read_predictions(args.reference, None)["y_score"]
        report = build_audit_report(
            data["y_true"],
            data["y_pred"],
            data["y_score"],
            groups=data["groups"],
            reference_scores=reference_scores,
            model_name=args.model_name,
            dataset_note=f"Predictions audited from {args.predictions.name}.",
        )
    except (OSError, ValueError) as error:
        print(f"trustlens: {error}", file=sys.stderr)
        return 2

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "report.json").write_text(to_json(report), encoding="utf-8")
    (args.out_dir / "model-card.md").write_text(
        markdown_model_card(report), encoding="utf-8"
    )
    (args.out_dir / "dashboard.html").write_text(
        html_dashboard(report), encoding="utf-8"
    )

    trust = report["trust"]
    print(f"Trust score: {trust['score']} / 100 (grade {trust['grade']})")
    print(f"Verdict: {trust['verdict']}")
    for gate in trust["gates"]:
        print(f"  [{gate['status'].upper():4}] {gate['name']}: {gate['message']}")
    print(f"Reports written to {args.out_dir}/")

    if trust["verdict"] == "DO NOT RELEASE" or trust["score"] < args.min_score:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
