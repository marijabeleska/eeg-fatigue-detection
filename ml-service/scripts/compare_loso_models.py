"""Paired Wilcoxon comparisons for subject-level LOSO result CSV files."""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from evaluation_protocol import METRIC_NAMES, atomic_write_csv, rank_biserial_effect, read_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        metavar="LABEL=CSV",
        help="Repeat for every model/configuration to compare.",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=METRIC_NAMES,
        default=["balanced_accuracy", "f1", "roc_auc"],
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def parse_inputs(values: list[str]) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected LABEL=CSV, received: {value}")
        label, raw_path = value.split("=", 1)
        if not label or label in parsed:
            raise ValueError(f"Missing or duplicate label: {label!r}")
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        parsed[label] = path
    if len(parsed) < 2:
        raise ValueError("At least two inputs are required")
    return parsed


def subject_metric_means(path: Path, metric: str) -> dict[str, float]:
    values: dict[str, list[float]] = {}
    for row in read_csv(path):
        subject = str(row["test_subject"])
        value = float(row[metric])
        if np.isfinite(value):
            values.setdefault(subject, []).append(value)
    return {subject: float(np.mean(items)) for subject, items in values.items()}


def holm_adjust(p_values: list[float]) -> list[float]:
    adjusted = [float("nan")] * len(p_values)
    finite = [(index, value) for index, value in enumerate(p_values) if np.isfinite(value)]
    ordered = sorted(finite, key=lambda item: item[1])
    running = 0.0
    total = len(ordered)
    for rank, (index, value) in enumerate(ordered):
        candidate = min(1.0, (total - rank) * value)
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted


def main() -> None:
    args = parse_args()
    inputs = parse_inputs(args.input)
    rows: list[dict[str, object]] = []
    for metric in args.metrics:
        metric_rows: list[dict[str, object]] = []
        series = {
            label: subject_metric_means(path, metric)
            for label, path in inputs.items()
        }
        for label_a, label_b in itertools.combinations(inputs, 2):
            common = sorted(set(series[label_a]).intersection(series[label_b]))
            values_a = np.asarray([series[label_a][subject] for subject in common])
            values_b = np.asarray([series[label_b][subject] for subject in common])
            differences = values_a - values_b
            if common and np.allclose(differences, 0.0, rtol=0.0, atol=0.0):
                statistic, p_value = 0.0, 1.0
            elif len(common) >= 2:
                result = wilcoxon(
                    values_a,
                    values_b,
                    zero_method="wilcox",
                    alternative="two-sided",
                    method="auto",
                )
                statistic, p_value = float(result.statistic), float(result.pvalue)
            else:
                statistic, p_value = float("nan"), float("nan")
            metric_rows.append(
                {
                    "metric": metric,
                    "model_a": label_a,
                    "model_b": label_b,
                    "n_paired_subjects": len(common),
                    "mean_a": float(values_a.mean()) if common else float("nan"),
                    "mean_b": float(values_b.mean()) if common else float("nan"),
                    "median_paired_difference_a_minus_b": (
                        float(np.median(differences)) if common else float("nan")
                    ),
                    "wilcoxon_statistic": statistic,
                    "p_value": p_value,
                    "rank_biserial_effect_a_minus_b": rank_biserial_effect(differences),
                }
            )
        adjusted = holm_adjust([float(row["p_value"]) for row in metric_rows])
        for row, corrected in zip(metric_rows, adjusted):
            row["p_value_holm"] = corrected
        rows.extend(metric_rows)
    atomic_write_csv(args.output, rows)
    print(f"Saved paired comparisons: {args.output}")


if __name__ == "__main__":
    main()
