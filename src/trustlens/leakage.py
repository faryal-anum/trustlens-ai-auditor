"""Data leakage detection: overlap, near duplicates, target and time leaks."""
from __future__ import annotations

import math
from statistics import mean
from typing import Hashable, Mapping, Sequence


def train_test_overlap(
    train_rows: Sequence[Sequence[Hashable]],
    test_rows: Sequence[Sequence[Hashable]],
) -> dict:
    """Exact row overlap between train and test splits."""
    train_set = {tuple(row) for row in train_rows}
    test_set = {tuple(row) for row in test_rows}
    overlap = train_set & test_set
    return {
        "train_rows": len(train_rows),
        "test_rows": len(test_rows),
        "overlapping_rows": len(overlap),
        "overlap_ratio": len(overlap) / len(test_set) if test_set else 0.0,
    }


def _jaccard(a: set, b: set) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 1.0


def near_duplicate_detection(
    train_rows: Sequence[object],
    test_rows: Sequence[object],
    threshold: float = 0.9,
    numeric_tolerance: float = 1e-6,
) -> dict:
    """Near duplicates across splits for text (token Jaccard) or numeric rows."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    flagged = 0
    pairs: list[dict] = []
    for test_index, test_row in enumerate(test_rows):
        best = 0.0
        best_train = None
        for train_index, train_row in enumerate(train_rows):
            if isinstance(test_row, str) and isinstance(train_row, str):
                similarity = _jaccard(
                    set(test_row.lower().split()), set(train_row.lower().split())
                )
            elif isinstance(test_row, (list, tuple)) and isinstance(
                train_row, (list, tuple)
            ):
                if len(test_row) != len(train_row) or not test_row:
                    continue
                close = sum(
                    1
                    for a, b in zip(test_row, train_row)
                    if abs(float(a) - float(b)) <= numeric_tolerance
                    or abs(float(a) - float(b))
                    <= threshold * 0.01 * (abs(float(b)) + 1.0)
                )
                similarity = close / len(test_row)
            else:
                similarity = 1.0 if test_row == train_row else 0.0
            if similarity > best:
                best, best_train = similarity, train_index
        if best >= threshold:
            flagged += 1
            pairs.append(
                {
                    "test_index": test_index,
                    "train_index": best_train,
                    "similarity": best,
                }
            )
    return {
        "test_rows": len(test_rows),
        "near_duplicates": flagged,
        "near_duplicate_ratio": flagged / len(test_rows) if test_rows else 0.0,
        "pairs": pairs[:20],
    }


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    mean_x, mean_y = mean(xs), mean(ys)
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    denominator = math.sqrt(
        sum((x - mean_x) ** 2 for x in xs) * sum((y - mean_y) ** 2 for y in ys)
    )
    return numerator / denominator if denominator else 0.0


def target_leakage_scan(
    features: Mapping[str, Sequence[float]],
    y_true: Sequence[int],
    warn_threshold: float = 0.90,
    fail_threshold: float = 0.98,
) -> dict:
    """Flag features suspiciously correlated with the target."""
    scan: dict[str, dict] = {}
    for name, values in features.items():
        correlation = _pearson([float(v) for v in values], [float(v) for v in y_true])
        magnitude = abs(correlation)
        status = (
            "fail"
            if magnitude >= fail_threshold
            else "warn"
            if magnitude >= warn_threshold
            else "pass"
        )
        scan[name] = {"correlation": correlation, "status": status}
    flagged = [name for name, row in scan.items() if row["status"] != "pass"]
    return {
        "features": scan,
        "flagged_features": flagged,
        "max_absolute_correlation": max(
            (abs(row["correlation"]) for row in scan.values()), default=0.0
        ),
    }


def temporal_leakage_check(
    train_times: Sequence[float], test_times: Sequence[float]
) -> dict:
    """Train data must end before test data begins in time based splits."""
    if not train_times or not test_times:
        raise ValueError("train_times and test_times must be non empty")
    latest_train = max(train_times)
    earliest_test = min(test_times)
    leaking = sum(1 for t in train_times if t >= earliest_test)
    return {
        "latest_train_time": latest_train,
        "earliest_test_time": earliest_test,
        "temporal_leakage": latest_train >= earliest_test,
        "train_rows_at_or_after_test_start": leaking,
    }


def leakage_report(
    train_rows: Sequence[Sequence[Hashable]] | None = None,
    test_rows: Sequence[Sequence[Hashable]] | None = None,
    features: Mapping[str, Sequence[float]] | None = None,
    y_true: Sequence[int] | None = None,
    train_times: Sequence[float] | None = None,
    test_times: Sequence[float] | None = None,
) -> dict:
    """Complete leakage section; every check is optional but explicit."""
    report: dict = {"checks_run": []}
    if train_rows is not None and test_rows is not None:
        report["overlap"] = train_test_overlap(train_rows, test_rows)
        report["near_duplicates"] = near_duplicate_detection(
            [list(row) for row in train_rows], [list(row) for row in test_rows]
        )
        report["checks_run"] += ["overlap", "near_duplicates"]
    if features is not None and y_true is not None:
        report["target_leakage"] = target_leakage_scan(features, y_true)
        report["checks_run"].append("target_leakage")
    if train_times is not None and test_times is not None:
        report["temporal"] = temporal_leakage_check(train_times, test_times)
        report["checks_run"].append("temporal")
    return report
