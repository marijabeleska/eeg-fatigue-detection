"""Shared subject-independent evaluation helpers for the fatigue benchmarks."""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


METRIC_NAMES = (
    "accuracy",
    "balanced_accuracy",
    "precision",
    "sensitivity_recall",
    "specificity",
    "f1",
    "roc_auc",
)


def metric_row_has_both_classes(row: Mapping[str, object]) -> bool:
    """Return whether a per-subject metric row contains both target classes.

    Confusion-matrix counts are used so the rule works for rows loaded from CSV
    as well as rows produced in memory. Class 0 is alert and class 1 is fatigue.
    """

    alert = int(row["tn"]) + int(row["fp"])
    fatigue = int(row["fn"]) + int(row["tp"])
    return alert > 0 and fatigue > 0


def both_class_metric_rows(
    rows: Sequence[Mapping[str, object]],
) -> list[Mapping[str, object]]:
    """Filter per-subject rows to the common two-class evaluation cohort."""

    return [row for row in rows if metric_row_has_both_classes(row)]


def choose_validation_subject(
    subject_counts: Mapping[str, tuple[int, int]],
    test_subject: str,
    min_class_windows: int = 20,
    prior_validation_uses: Mapping[str, int] | None = None,
) -> str:
    """Choose a deterministic validation subject with both classes represented.

    Validation use is balanced across eligible subjects first. Among equally
    used candidates, the subject whose fatigue ratio is closest to the
    aggregate ratio of all non-test subjects is selected. Subject ID is the
    deterministic final tie-breaker.
    """

    if test_subject not in subject_counts:
        raise ValueError(f"Unknown test subject: {test_subject}")
    if min_class_windows < 1:
        raise ValueError("min_class_windows must be positive")

    remaining = {
        subject: counts
        for subject, counts in subject_counts.items()
        if subject != test_subject
    }
    total_alert = sum(alert for alert, _ in remaining.values())
    total_fatigue = sum(fatigue for _, fatigue in remaining.values())
    if total_alert == 0 or total_fatigue == 0:
        raise ValueError("Non-test subjects must contain both classes")
    target_ratio = total_fatigue / (total_alert + total_fatigue)

    uses = prior_validation_uses or {}
    candidates: list[tuple[int, float, str]] = []
    for subject, (alert, fatigue) in remaining.items():
        if alert < min_class_windows or fatigue < min_class_windows:
            continue
        ratio = fatigue / (alert + fatigue)
        candidates.append(
            (int(uses.get(subject, 0)), abs(ratio - target_ratio), subject)
        )
    if not candidates:
        raise ValueError(
            f"No validation subject has at least {min_class_windows} windows "
            "from each class"
        )
    return min(candidates)[2]


def choose_validation_group(
    subject_counts: Mapping[str, tuple[int, int]],
    test_subject: str,
    group_size: int = 5,
    min_group_class_windows: int = 100,
    prior_validation_uses: Mapping[str, int] | None = None,
) -> tuple[str, ...]:
    """Choose a deterministic, reusable group of validation subjects.

    Selection first balances how often each subject has already appeared in a
    validation group.  Within the least-used candidates it greedily keeps the
    pooled validation fatigue ratio close to the non-test cohort ratio.  The
    test subject is never eligible.  Unlike single-subject validation, pooled
    groups may include a single-class subject as long as the complete group
    contains enough windows from both classes.
    """

    if test_subject not in subject_counts:
        raise ValueError(f"Unknown test subject: {test_subject}")
    if group_size < 1:
        raise ValueError("group_size must be positive")
    if min_group_class_windows < 1:
        raise ValueError("min_group_class_windows must be positive")
    if group_size >= len(subject_counts):
        raise ValueError("Validation group must leave at least one training subject")

    remaining = {
        subject: counts
        for subject, counts in subject_counts.items()
        if subject != test_subject
    }
    total_alert = sum(alert for alert, _ in remaining.values())
    total_fatigue = sum(fatigue for _, fatigue in remaining.values())
    if total_alert == 0 or total_fatigue == 0:
        raise ValueError("Non-test subjects must contain both classes")
    target_ratio = total_fatigue / (total_alert + total_fatigue)

    uses = prior_validation_uses or {}
    selected: list[str] = []
    selected_alert = 0
    selected_fatigue = 0
    for _ in range(group_size):
        candidates: list[tuple[int, float, str]] = []
        for subject, (alert, fatigue) in remaining.items():
            if subject in selected:
                continue
            pooled_alert = selected_alert + alert
            pooled_fatigue = selected_fatigue + fatigue
            pooled_ratio = pooled_fatigue / (pooled_alert + pooled_fatigue)
            candidates.append(
                (
                    int(uses.get(subject, 0)),
                    abs(pooled_ratio - target_ratio),
                    subject,
                )
            )
        chosen = min(candidates)[2]
        selected.append(chosen)
        alert, fatigue = remaining[chosen]
        selected_alert += alert
        selected_fatigue += fatigue

    if (
        selected_alert < min_group_class_windows
        or selected_fatigue < min_group_class_windows
    ):
        raise ValueError(
            "Selected validation group does not contain enough windows from "
            f"both classes: alert={selected_alert}, fatigue={selected_fatigue}"
        )
    return tuple(selected)


def select_validation_threshold(
    labels: np.ndarray, probabilities: np.ndarray
) -> tuple[float, float]:
    """Select the threshold that maximizes validation balanced accuracy.

    Ties are resolved by choosing the threshold closest to 0.5, then the lower
    threshold. The latter tie-breaker favors sensitivity without consulting the
    held-out test subject.
    """

    labels = np.asarray(labels, dtype=np.int8)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if labels.ndim != 1 or probabilities.ndim != 1 or labels.size != probabilities.size:
        raise ValueError("labels and probabilities must be equal-length 1D arrays")
    if labels.size == 0 or np.unique(labels).size != 2:
        raise ValueError("Threshold selection requires both validation classes")
    if not np.isfinite(probabilities).all():
        raise ValueError("Validation probabilities must be finite")
    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Validation probabilities must be in [0, 1]")

    false_positive_rate, true_positive_rate, thresholds = roc_curve(
        labels,
        probabilities,
        drop_intermediate=False,
    )
    thresholds = thresholds.astype(np.float64, copy=True)
    thresholds[~np.isfinite(thresholds)] = np.nextafter(
        probabilities.max(), np.inf
    )
    scores = (true_positive_rate + (1.0 - false_positive_rate)) / 2.0
    scored = [
        (float(score), float(threshold))
        for score, threshold in zip(scores, thresholds)
    ]
    conventional_predictions = (probabilities >= 0.5).astype(np.int8)
    scored.append(
        (
            float(balanced_accuracy_score(labels, conventional_predictions)),
            0.5,
        )
    )
    best_score = max(score for score, _ in scored)
    tied = [
        threshold
        for score, threshold in scored
        if np.isclose(score, best_score, rtol=0.0, atol=1e-12)
    ]
    threshold = min(tied, key=lambda value: (abs(value - 0.5), value))
    return threshold, best_score


def calculate_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    """Calculate binary metrics while preserving undefined single-class values."""

    labels = np.asarray(labels, dtype=np.int8)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predictions = (probabilities >= threshold).astype(np.int8)
    return calculate_metrics_from_predictions(labels, predictions, probabilities)


def calculate_metrics_from_predictions(
    labels: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, float | int]:
    labels = np.asarray(labels, dtype=np.int8)
    predictions = np.asarray(predictions, dtype=np.int8)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if not (labels.shape == predictions.shape == probabilities.shape) or labels.ndim != 1:
        raise ValueError("Metric inputs must be equal-length 1D arrays")
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    both_classes = np.unique(labels).size == 2
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": (
            float(balanced_accuracy_score(labels, predictions))
            if both_classes
            else float("nan")
        ),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "sensitivity_recall": float(recall_score(labels, predictions, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": (
            float(roc_auc_score(labels, probabilities))
            if both_classes
            else float("nan")
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def bootstrap_mean_ci(
    values: Iterable[float],
    resamples: int = 10_000,
    seed: int = 42,
) -> tuple[float, float, float, float, int]:
    """Return mean, sample SD, 95% subject-bootstrap CI, and valid N."""

    array = np.asarray(list(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return float("nan"), float("nan"), float("nan"), float("nan"), 0
    mean = float(array.mean())
    std = float(array.std(ddof=1)) if array.size > 1 else 0.0
    if array.size == 1 or resamples == 0:
        return mean, std, mean, mean, int(array.size)
    if resamples < 0:
        raise ValueError("resamples must be non-negative")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, array.size, size=(resamples, array.size))
    bootstrap_means = array[indices].mean(axis=1)
    low, high = np.quantile(bootstrap_means, [0.025, 0.975])
    return mean, std, float(low), float(high), int(array.size)


def summarize_metric_rows(
    rows: Sequence[Mapping[str, object]],
    bootstrap_resamples: int = 10_000,
    bootstrap_seed: int = 42,
) -> dict[str, float | int]:
    summary: dict[str, float | int] = {}
    for offset, metric in enumerate(METRIC_NAMES):
        mean, std, low, high, valid = bootstrap_mean_ci(
            (float(row[metric]) for row in rows),
            resamples=bootstrap_resamples,
            seed=bootstrap_seed + offset,
        )
        summary[f"{metric}_mean"] = mean
        summary[f"{metric}_std"] = std
        summary[f"{metric}_ci95_low"] = low
        summary[f"{metric}_ci95_high"] = high
        summary[f"{metric}_n_valid"] = valid
    return summary


def rank_biserial_effect(differences: np.ndarray) -> float:
    """Paired rank-biserial effect; positive values favor the first model."""

    differences = np.asarray(differences, dtype=np.float64)
    differences = differences[np.isfinite(differences) & (differences != 0)]
    if differences.size == 0:
        return 0.0
    ranks = rankdata(np.abs(differences))
    positive = float(ranks[differences > 0].sum())
    negative = float(ranks[differences < 0].sum())
    return (positive - negative) / (positive + negative)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def atomic_write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write an empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)
