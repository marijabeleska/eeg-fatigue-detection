"""Aggregate Figshare EEGNet seeds with subject as the statistical unit."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from evaluation_protocol import (
    METRIC_NAMES,
    atomic_write_csv,
    metric_row_has_both_classes,
    read_csv,
    summarize_metric_rows,
)


CONFIGURATIONS = ("O1", "O1-O2", "C3-C4-O1-O2")
EXPECTED_TWO_CLASS_SUBJECTS = 19


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123])
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    return parser.parse_args()


def finite_mean(rows: Sequence[Mapping[str, object]], metric: str) -> tuple[float, int]:
    values = [float(row[metric]) for row in rows]
    finite = [value for value in values if math.isfinite(value)]
    return (float(np.mean(finite)) if finite else float("nan"), len(finite))


def aggregate_configuration(
    results_root: Path,
    output_dir: Path,
    configuration: str,
    seeds: Sequence[int],
    bootstrap_resamples: int,
    bootstrap_seed: int,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    seed_count = len(seeds)
    grouped: dict[str, list[dict[str, str]]] = {}
    reference_splits: dict[str, tuple[str, str]] = {}
    all_rows: list[dict[str, str]] = []
    for seed in seeds:
        path = results_root / f"seed_{seed}" / configuration / "loso_fold_metrics.csv"
        rows = read_csv(path)
        if len(rows) != 27:
            raise ValueError(f"Expected 27 folds in {path}, found {len(rows)}")
        if {row["seed"] for row in rows} != {str(seed)}:
            raise ValueError(f"Seed metadata mismatch: {path}")
        for row in rows:
            subject = row["test_subject"]
            split = (row["training_subjects"], row["validation_subjects"])
            if seed == seeds[0]:
                reference_splits[subject] = split
            elif reference_splits.get(subject) != split:
                raise ValueError(
                    f"Split mismatch for {configuration}, subject {subject}"
                )
            grouped.setdefault(subject, []).append(row)
            all_rows.append(row)
    if len(grouped) != 27 or any(len(rows) != len(seeds) for rows in grouped.values()):
        raise ValueError(f"Incomplete seed coverage for {configuration}")

    subject_rows: list[dict[str, object]] = []
    for subject in sorted(grouped):
        rows = grouped[subject]
        first = rows[0]
        eligibility = [metric_row_has_both_classes(row) for row in rows]
        if len(set(eligibility)) != 1:
            raise ValueError(f"Class-presence mismatch across seeds for subject {subject}")
        alert_windows = int(first["tn"]) + int(first["fp"])
        fatigue_windows = int(first["fn"]) + int(first["tp"])
        result: dict[str, object] = {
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
            "test_alert_windows": alert_windows,
            "test_fatigue_windows": fatigue_windows,
            "eligible_both_classes": int(eligibility[0]),
        }
        for metric in METRIC_NAMES:
            mean, count = finite_mean(rows, metric)
            result[metric] = mean
            result[f"{metric}_seed_n_valid"] = count
        subject_rows.append(result)

    eligible_subject_rows = [
        row for row in subject_rows if int(row["eligible_both_classes"]) == 1
    ]
    if len(eligible_subject_rows) != EXPECTED_TWO_CLASS_SUBJECTS:
        raise ValueError(
            f"Expected {EXPECTED_TWO_CLASS_SUBJECTS} two-class Figshare subjects, "
            f"found {len(eligible_subject_rows)}"
        )
    eligible_subjects = {str(row["test_subject"]) for row in eligible_subject_rows}
    eligible_seed_rows = [
        row for row in all_rows if str(row["test_subject"]) in eligible_subjects
    ]
    config_dir = output_dir / configuration
    atomic_write_csv(
        config_dir / "loso_fold_metrics_all_seeds_all_subjects_audit.csv", all_rows
    )
    atomic_write_csv(config_dir / "loso_fold_metrics_all_seeds.csv", eligible_seed_rows)
    atomic_write_csv(
        config_dir / "loso_subject_mean_metrics_all_subjects_audit.csv", subject_rows
    )
    atomic_write_csv(config_dir / "loso_subject_mean_metrics.csv", eligible_subject_rows)
    first = eligible_subject_rows[0]
    summary: dict[str, object] = {
        "protocol_version": first["protocol_version"],
        "model": first["model"],
        "configuration": configuration,
        "channels": first["channels"],
        "quality": first["quality"],
        "seeds": ";".join(str(seed) for seed in seeds),
        "n_seeds": len(seeds),
        "folds": len(eligible_subject_rows),
        "folds_all_subjects_audit": len(subject_rows),
        "evaluation_subject_rule": "both-classes-only",
        "windows": sum(
            int(row["test_windows"])
            for row in eligible_seed_rows
            if row["seed"] == str(seeds[0])
        ),
        "aggregation": "mean-per-subject-across-seeds",
        "bootstrap_resamples": bootstrap_resamples,
    }
    summary.update(
        summarize_metric_rows(
            eligible_subject_rows,
            bootstrap_resamples=bootstrap_resamples,
            bootstrap_seed=bootstrap_seed,
        )
    )
    atomic_write_csv(
        config_dir / f"loso_summary_ci_{seed_count}seeds.csv", [summary]
    )
    return eligible_subject_rows, summary


def aggregate_baseline(
    results_root: Path,
    output_dir: Path,
    first_seed: int,
    bootstrap_resamples: int,
    bootstrap_seed: int,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows = read_csv(
        results_root
        / f"seed_{first_seed}"
        / "majority_class_baseline"
        / "loso_fold_metrics.csv"
    )
    if len(rows) != 27:
        raise ValueError("Expected 27 majority-baseline folds")
    subject_rows: list[dict[str, object]] = []
    for row in rows:
        eligible = metric_row_has_both_classes(row)
        alert_windows = int(row["tn"]) + int(row["fp"])
        fatigue_windows = int(row["fn"]) + int(row["tp"])
        result: dict[str, object] = {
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
            "test_alert_windows": alert_windows,
            "test_fatigue_windows": fatigue_windows,
            "eligible_both_classes": int(eligible),
        }
        for metric in METRIC_NAMES:
            value = float(row[metric])
            result[metric] = value
            result[f"{metric}_seed_n_valid"] = int(math.isfinite(value))
        subject_rows.append(result)
    eligible_subject_rows = [
        row for row in subject_rows if int(row["eligible_both_classes"]) == 1
    ]
    if len(eligible_subject_rows) != EXPECTED_TWO_CLASS_SUBJECTS:
        raise ValueError("Majority baseline two-class cohort mismatch")
    summary: dict[str, object] = {
        "protocol_version": rows[0]["protocol_version"],
        "model": rows[0]["model"],
        "configuration": "label-only",
        "channels": "label-only",
        "quality": rows[0]["quality"],
        "seeds": "deterministic",
        "n_seeds": 1,
        "folds": len(eligible_subject_rows),
        "folds_all_subjects_audit": len(rows),
        "evaluation_subject_rule": "both-classes-only",
        "windows": "",
        "aggregation": "one-value-per-subject",
        "bootstrap_resamples": bootstrap_resamples,
    }
    summary.update(
        summarize_metric_rows(
            eligible_subject_rows,
            bootstrap_resamples=bootstrap_resamples,
            bootstrap_seed=bootstrap_seed,
        )
    )
    baseline_dir = output_dir / "majority_class_baseline"
    atomic_write_csv(
        baseline_dir / "loso_subject_mean_metrics_all_subjects_audit.csv",
        subject_rows,
    )
    atomic_write_csv(
        baseline_dir / "loso_subject_mean_metrics.csv", eligible_subject_rows
    )
    atomic_write_csv(baseline_dir / "loso_summary_ci.csv", [summary])
    return eligible_subject_rows, summary


def main() -> None:
    args = parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Seeds must be unique")
    all_subject_rows: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []
    for configuration in CONFIGURATIONS:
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
        args.seeds[0],
        args.bootstrap_resamples,
        args.bootstrap_seed,
    )
    all_subject_rows.extend(baseline_rows)
    summaries.append(baseline_summary)
    atomic_write_csv(args.output_dir / "loso_subject_mean_metrics.csv", all_subject_rows)
    atomic_write_csv(
        args.output_dir / f"loso_summary_ci_{len(args.seeds)}seeds.csv",
        summaries,
    )
    print(
        f"Aggregated seeds {args.seeds} across {EXPECTED_TWO_CLASS_SUBJECTS} "
        f"two-class test subjects: {args.output_dir}"
    )


if __name__ == "__main__":
    main()
