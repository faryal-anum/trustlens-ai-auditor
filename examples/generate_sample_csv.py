"""Write synthetic prediction CSVs for trying the TrustLens CLI.

Usage:
    python examples/generate_sample_csv.py
    python -m trustlens.cli examples/predictions.csv \
        --reference examples/reference.csv --out-dir trustlens-report

All data is synthetic. Requires PYTHONPATH=src for the CLI module form, or
install the package first with: pip install .
"""
from __future__ import annotations

import csv
from pathlib import Path

from demo import generate


def write_csv(path: Path, seed: int, income_shift: float = 0.0) -> None:
    _, groups, y_true, y_score, y_pred = generate(1200, seed, income_shift)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["y_true", "y_pred", "y_score", "group"])
        for truth, pred, score, group in zip(y_true, y_pred, y_score, groups):
            writer.writerow([truth, pred, f"{score:.6f}", group])
    print(f"wrote {path} (1200 synthetic rows)")


def main() -> int:
    here = Path(__file__).resolve().parent
    write_csv(here / "predictions.csv", seed=7)
    write_csv(here / "reference.csv", seed=11, income_shift=-4)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
