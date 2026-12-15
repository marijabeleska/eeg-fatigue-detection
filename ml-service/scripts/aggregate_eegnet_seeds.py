"""Aggregate completed EEGNet LOSO seeds without treating seeds as subjects.

For every channel configuration, metrics are first averaged across seeds for
each held-out subject. Confidence intervals are then bootstrapped over the 50
subject-level means, preserving the subject as the statistical unit.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from evaluation_protocol import (
    METRIC_NAMES,
    atomic_write_csv,
    read_csv,
    summarize_metric_rows,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument(
        "--configurations",
        nargs="+",
        default=["O1", "O1-O2", "C3-C4-O1-O2"],
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    return parser.parse_args()


def group_by_subject(
    rows: Sequence[Mapping[str, object]],
) -> dict[str, list[Mapping[str, object]]]:
    grouped: dict[str, list[Mapping[str, object]]] = {}
    for row in rows:
        grouped.setdefault(str(row["test_subject"]), []).append(row)
    return grouped


def finite_values(rows: Sequence[Mapping[str, object]], metric: str) -> list[float]:
    values = [float(row[metric]) for row in rows]
    return [value for value in values if math.isfinite(value)]


def aggregate_configuration(
    results_root: Path,
    output_dir: Path,
    configuration: str,
    seeds: Sequence[int],
    bootstrap_resamples: int,
    bootstrap_seed: int,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    all_rows: list[dict[str, object]] = []
    reference_splits: dict[str, tuple[str, str]] = {}
    for seed in seeds:
        path = (
            results_root
            / f"seed_{seed}"
            / configuration
            / "loso_fold_metrics.csv"
        )
        rows = read_csv(path)
        if len(rows) != 50:
            raise ValueError(f"Expected 50 folds in {path}, found {len(rows)}")
        if {str(row["seed"]) for row in rows} != {str(seed)}:
            raise ValueError(f"Seed metadata mismatch in {path}")
        for row in rows:
            subject = str(row["test_subject"])
            split = (str(row["training_subjects"]), str(row["validation_subjects"]))
            if seed == seeds[0]:
                reference_splits[subject] = split
            elif reference_splits.get(subject) != split:
                raise ValueError(
                    f"Split mismatch for {configuration}, subject {subject}, seed {seed}"
                )
            all_rows.append(dict(row))

    grouped = group_by_subject(all_rows)
    if len(grouped) != 50 or any(len(rows) != len(seeds) for rows in grouped.values()):
        raise ValueError(f"Incomplete seed coverage for {configuration}")

    subject_rows: list[dict[str, object]] = []
    for subject in sorted(grouped):
        rows = grouped[subject]
        first = rows[0]
        subject_row: dict[str, object] = {
            "protocol_version": first["protocol_version"],
            "model": first["model"],
            "configuration": configuration,
            "channels": first["channels"],
            "quality": first["quality"],
            "test_subject": subject,
            "validation_subjects": first["validation_subjects"],
            "training_subjects": first["training_subjects"],
            "seeds": ";".join(str(seed) for seed in seeds),
            "n_seeds": len(seeds),
        }
        for metric in METRIC_NAMES:
            values = finite_values(rows, metric)
            subject_row[metric] = float(np.mean(values)) if values else float("nan")
            subject_row[f"{metric}_seed_std"] = (
                float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            )
            subject_row[f"{metric}_seed_n_valid"] = len(values)
        subject_rows.append(subject_row)

    config_dir = output_dir / configuration
    atomic_write_csv(config_dir / "loso_fold_metrics_all_seeds.csv", all_rows)
    atomic_write_csv(config_dir / "loso_subject_mean_metrics.csv", subject_rows)

    first = subject_rows[0]
    first_seed_rows = [
        row for row in all_rows if str(row["seed"]) == str(seeds[0])
    ]
    summary: dict[str, object] = {
        "protocol_version": first["protocol_version"],
        "model": first["model"],
        "configuration": configuration,
        "channels": first["channels"],
        "quality": first["quality"],
        "seeds": ";".join(str(seed) for seed in seeds),
        "n_seeds": len(seeds),
        "folds": len(subject_rows),
        "windows": sum(int(row["test_windows"]) for row in first_seed_rows),
        "aggregation": "mean-per-subject-across-seeds",
        "bootstrap_resamples": bootstrap_resamples,
    }
    summary.update(
        summarize_metric_rows(
            subject_rows,
            bootstrap_resamples=bootstrap_resamples,
            bootstrap_seed=bootstrap_seed,
        )
    )
    atomic_write_csv(config_dir / "loso_summary_ci_3seeds.csv", [summary])
    return subject_rows, summary


def aggregate_baseline(
    results_root: Path,
    output_dir: Path,
    bootstrap_resamples: int,
    bootstrap_seed: int,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows = read_csv(results_root / "majority_class_baseline" / "loso_fold_metrics.csv")
    if len(rows) != 50:
        raise ValueError("Expected 50 majority-baseline folds")
    subject_rows: list[dict[str, object]] = []
    for row in rows:
        subject_row: dict[str, object] = {
            "protocol_version": row["protocol_version"],
            "model": row["model"],
            "configuration": row["configuration"],
            "channels": "label-only",
            "quality": row["quality"],
            "test_subject": row["test_subject"],
            "validation_subjects": row["validation_subjects"],
            "training_subjects": row["training_subjects"],
            "seeds": "deterministic",
            "n_seeds": 1,
        }
        for metric in METRIC_NAMES:
            value = float(row[metric])
            subject_row[metric] = value
            subject_row[f"{metric}_seed_std"] = 0.0
            subject_row[f"{metric}_seed_n_valid"] = int(math.isfinite(value))
        subject_rows.append(subject_row)
    summary: dict[str, object] = {
        "protocol_version": rows[0]["protocol_version"],
        "model": rows[0]["model"],
        "configuration": rows[0]["configuration"],
        "channels": "label-only",
        "quality": rows[0]["quality"],
        "seeds": "deterministic",
        "n_seeds": 1,
        "folds": len(rows),
        "windows": "",
        "aggregation": "one-value-per-subject",
        "bootstrap_resamples": bootstrap_resamples,
    }
    summary.update(
        summarize_metric_rows(
            subject_rows,
            bootstrap_resamples=bootstrap_resamples,
            bootstrap_seed=bootstrap_seed,
        )
    )
    baseline_dir = output_dir / "majority_class_baseline"
    atomic_write_csv(baseline_dir / "loso_subject_mean_metrics.csv", subject_rows)
    atomic_write_csv(baseline_dir / "loso_summary_ci.csv", [summary])
    return subject_rows, summary


def main() -> None:
    args = parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Seeds must be unique")
    if args.bootstrap_resamples < 0:
        raise ValueError("Bootstrap resamples cannot be negative")

    configurations = args.configurations
    all_subject_rows: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    for configuration in configurations:
        subject_rows, summary = aggregate_configuration(
            args.results_root,
            args.output_dir,
            configuration,
            args.seeds,
            args.bootstrap_resamples,
            args.bootstrap_seed,
        )
        all_subject_rows.extend(subject_rows)
        summaries.append(summary)

    baseline_rows, baseline_summary = aggregate_baseline(
        args.results_root,
        args.output_dir,
        args.bootstrap_resamples,
        args.bootstrap_seed,
    )
    all_subject_rows.extend(baseline_rows)
    summaries.append(baseline_summary)
    atomic_write_csv(args.output_dir / "loso_subject_mean_metrics.csv", all_subject_rows)
    atomic_write_csv(args.output_dir / "loso_summary_ci_3seeds.csv", summaries)
    print(
        f"Aggregated {len(args.seeds)} seeds across {len(configurations)} "
        f"configurations: {args.output_dir}"
    )


if __name__ == "__main__":
    main()
