"""Fair subject-independent LOSO benchmark for classical EEG classifiers.

Every fold reserves one complete subject for testing and a different complete
subject for validation.  The validation subject selects the probability
threshold; the held-out test subject is never consulted during model or
threshold selection.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluation_protocol import (
    atomic_write_csv,
    calculate_metrics,
    calculate_metrics_from_predictions,
    choose_validation_subject,
    read_csv,
    select_validation_threshold,
    summarize_metric_rows,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_VERSION = "mpd-df-loso-validation-threshold-v1"
CHANNEL_CONFIGURATIONS: dict[str, tuple[str, ...]] = {
    "O1": ("O1",),
    "O1-O2": ("O1", "O2"),
    "C3-C4-O1-O2": ("C3", "C4", "O1", "O2"),
}
MODEL_NAMES = ("logistic_regression", "random_forest")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features",
        type=Path,
        default=REPOSITORY_ROOT / "data" / "features" / "frequency_features_4ch_5s.npz",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPOSITORY_ROOT
        / "results"
        / "classical_loso_50subjects"
        / "all_50_subjects",
    )
    parser.add_argument(
        "--configurations",
        nargs="+",
        choices=tuple(CHANNEL_CONFIGURATIONS),
        default=list(CHANNEL_CONFIGURATIONS),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_NAMES,
        default=list(MODEL_NAMES),
    )
    parser.add_argument(
        "--subjects",
        nargs="+",
        help="Optional subject subset. By default all subjects in the feature file are used.",
    )
    parser.add_argument(
        "--exclude-subjects",
        nargs="*",
        default=[],
        help="Subjects to remove from the complete cohort before constructing folds.",
    )
    parser.add_argument("--quality", choices=("all", "good"), default="all")
    parser.add_argument("--min-validation-class-windows", type=int, default=20)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rf-estimators", type=int, default=200)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def select_feature_columns(
    feature_names: np.ndarray, channels: tuple[str, ...]
) -> np.ndarray:
    names = [str(name) for name in feature_names]
    indices = np.asarray(
        [
            index
            for index, name in enumerate(names)
            if any(name.startswith(f"{channel}_") for channel in channels)
        ],
        dtype=np.int64,
    )
    expected = 9 * len(channels)
    if indices.size != expected:
        raise ValueError(
            f"Expected {expected} features for channels {channels}, found {indices.size}"
        )
    return indices


def make_model(name: str, seed: int, rf_estimators: int):
    if name == "logistic_regression":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced",
                max_iter=2_000,
                random_state=seed,
            ),
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=rf_estimators,
            class_weight="balanced_subsample",
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=seed,
        )
    raise ValueError(f"Unknown model: {name}")


def class_counts(labels: np.ndarray) -> tuple[int, int]:
    labels = np.asarray(labels, dtype=np.int8)
    return int((labels == 0).sum()), int((labels == 1).sum())


def build_split_rows(
    subjects: np.ndarray,
    labels: np.ndarray,
    min_class_windows: int,
) -> list[dict[str, object]]:
    unique_subjects = sorted(str(subject) for subject in np.unique(subjects))
    subject_counts = {
        subject: class_counts(labels[subjects == subject])
        for subject in unique_subjects
    }
    validation_uses: Counter[str] = Counter()
    rows: list[dict[str, object]] = []
    for test_subject in unique_subjects:
        validation_subject = choose_validation_subject(
            subject_counts,
            test_subject,
            min_class_windows=min_class_windows,
            prior_validation_uses=validation_uses,
        )
        validation_uses[validation_subject] += 1
        training_subjects = [
            subject
            for subject in unique_subjects
            if subject not in (test_subject, validation_subject)
        ]
        rows.append(
            {
                "protocol_version": PROTOCOL_VERSION,
                "test_subject": test_subject,
                "validation_subject": validation_subject,
                "training_subjects": ";".join(training_subjects),
            }
        )
    return rows


def normalized_rows(rows: Sequence[Mapping[str, object]]) -> list[dict[str, str]]:
    return [
        {str(key): str(value) for key, value in row.items()}
        for row in rows
    ]


def save_or_validate_splits(
    path: Path,
    rows: Sequence[Mapping[str, object]],
    resume: bool,
) -> None:
    if path.exists():
        if not resume:
            raise FileExistsError(
                f"Split file already exists: {path}. Use --resume or a new output root."
            )
        if read_csv(path) != normalized_rows(rows):
            raise ValueError(f"Existing split file does not match this run: {path}")
        return
    atomic_write_csv(path, rows)


def save_predictions(
    path: Path,
    configuration: str,
    model_name: str,
    test_subject: str,
    validation_subject: str,
    threshold: float,
    starts: np.ndarray,
    quality_flags: np.ndarray,
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> None:
    predictions = (probabilities >= threshold).astype(np.int8)
    rows = [
        {
            "protocol_version": PROTOCOL_VERSION,
            "configuration": configuration,
            "model": model_name,
            "test_subject": test_subject,
            "validation_subject": validation_subject,
            "selected_threshold": threshold,
            "start_seconds": float(start),
            "quality_flag": int(quality_flag),
            "label": int(label),
            "probability_fatigue": float(probability),
            "prediction": int(prediction),
        }
        for start, quality_flag, label, probability, prediction in zip(
            starts, quality_flags, labels, probabilities, predictions
        )
    ]
    atomic_write_csv(path, rows)


def run_model_configuration(
    features: np.ndarray,
    labels: np.ndarray,
    subjects: np.ndarray,
    quality_flags: np.ndarray,
    starts: np.ndarray,
    split_rows: Sequence[Mapping[str, object]],
    output_root: Path,
    configuration: str,
    channels: tuple[str, ...],
    model_name: str,
    quality: str,
    seed: int,
    rf_estimators: int,
    bootstrap_resamples: int,
    resume: bool,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    model_dir = output_root / configuration / model_name
    folds_path = model_dir / "loso_fold_metrics.csv"
    prediction_dir = model_dir / "predictions"
    if folds_path.exists() and not resume:
        raise FileExistsError(
            f"Fold results already exist: {folds_path}. Use --resume or a new output root."
        )
    rows: list[dict[str, object]] = (
        [dict(row) for row in read_csv(folds_path)]
        if folds_path.exists()
        else []
    )
    subject_order = {
        str(item["test_subject"]): index for index, item in enumerate(split_rows)
    }

    for position, split in enumerate(split_rows, start=1):
        test_subject = str(split["test_subject"])
        validation_subject = str(split["validation_subject"])
        prediction_path = prediction_dir / f"test_subject_{test_subject}.csv"
        completed = next(
            (row for row in rows if str(row["test_subject"]) == test_subject),
            None,
        )
        if resume and completed is not None and prediction_path.is_file():
            print(
                f"[{position}/{len(split_rows)}] {configuration}, {model_name}, "
                f"subject {test_subject}: complete; skipping",
                flush=True,
            )
            continue
        rows = [row for row in rows if str(row["test_subject"]) != test_subject]

        test_mask = subjects == test_subject
        validation_mask = subjects == validation_subject
        train_mask = ~(test_mask | validation_mask)
        train_labels = labels[train_mask]
        validation_labels = labels[validation_mask]
        test_labels = labels[test_mask]
        if np.unique(train_labels).size != 2:
            raise ValueError(f"Training fold for subject {test_subject} has one class")
        if np.unique(validation_labels).size != 2:
            raise ValueError(
                f"Validation subject {validation_subject} has one class"
            )

        model = make_model(model_name, seed, rf_estimators)
        model.fit(features[train_mask], train_labels)
        validation_probabilities = model.predict_proba(features[validation_mask])[:, 1]
        threshold, validation_score = select_validation_threshold(
            validation_labels, validation_probabilities
        )
        test_probabilities = model.predict_proba(features[test_mask])[:, 1]
        metrics = calculate_metrics(test_labels, test_probabilities, threshold)
        train_alert, train_fatigue = class_counts(train_labels)
        validation_alert, validation_fatigue = class_counts(validation_labels)
        test_alert, test_fatigue = class_counts(test_labels)
        row: dict[str, object] = {
            "protocol_version": PROTOCOL_VERSION,
            "model": model_name,
            "configuration": configuration,
            "channels": ";".join(channels),
            "quality": quality,
            "seed": seed,
            "test_subject": test_subject,
            "validation_subject": validation_subject,
            "training_subjects": str(split["training_subjects"]),
            "train_windows": int(train_mask.sum()),
            "train_alert_windows": train_alert,
            "train_fatigue_windows": train_fatigue,
            "validation_windows": int(validation_mask.sum()),
            "validation_alert_windows": validation_alert,
            "validation_fatigue_windows": validation_fatigue,
            "test_windows": int(test_mask.sum()),
            "test_alert_windows": test_alert,
            "test_fatigue_windows": test_fatigue,
            "selected_threshold": threshold,
            "validation_balanced_accuracy": validation_score,
            **metrics,
        }
        rows.append(row)
        rows.sort(key=lambda item: subject_order[str(item["test_subject"])])
        atomic_write_csv(folds_path, rows)
        save_predictions(
            prediction_path,
            configuration,
            model_name,
            test_subject,
            validation_subject,
            threshold,
            starts[test_mask],
            quality_flags[test_mask],
            test_labels,
            test_probabilities,
        )
        print(
            f"[{position}/{len(split_rows)}] {configuration}, {model_name}, "
            f"subject {test_subject}: threshold={threshold:.4f}, "
            f"balanced accuracy={float(metrics['balanced_accuracy']):.3f}, "
            f"F1={float(metrics['f1']):.3f}",
            flush=True,
        )

    if len(rows) != len(split_rows):
        raise RuntimeError(
            f"Expected {len(split_rows)} folds for {configuration}/{model_name}, "
            f"found {len(rows)}"
        )
    summary: dict[str, object] = {
        "protocol_version": PROTOCOL_VERSION,
        "model": model_name,
        "configuration": configuration,
        "channels": ";".join(channels),
        "quality": quality,
        "seed": seed,
        "folds": len(rows),
        "windows": int(labels.size),
        "n_features": int(features.shape[1]),
        "bootstrap_resamples": bootstrap_resamples,
    }
    summary.update(
        summarize_metric_rows(
            rows,
            bootstrap_resamples=bootstrap_resamples,
            bootstrap_seed=seed,
        )
    )
    atomic_write_csv(model_dir / "loso_summary_ci.csv", [summary])
    return rows, summary


def run_majority_baseline(
    labels: np.ndarray,
    subjects: np.ndarray,
    split_rows: Sequence[Mapping[str, object]],
    output_root: Path,
    quality: str,
    seed: int,
    bootstrap_resamples: int,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    rows: list[dict[str, object]] = []
    for split in split_rows:
        test_subject = str(split["test_subject"])
        validation_subject = str(split["validation_subject"])
        train_mask = ~np.isin(subjects, [test_subject, validation_subject])
        test_mask = subjects == test_subject
        train_labels = labels[train_mask]
        test_labels = labels[test_mask]
        majority_class = int(train_labels.mean() >= 0.5)
        predictions = np.full(test_labels.size, majority_class, dtype=np.int8)
        probabilities = predictions.astype(np.float64)
        metrics = calculate_metrics_from_predictions(
            test_labels, predictions, probabilities
        )
        rows.append(
            {
                "protocol_version": PROTOCOL_VERSION,
                "model": "training_majority_baseline",
                "configuration": "label-only",
                "channels": "",
                "quality": quality,
                "seed": seed,
                "test_subject": test_subject,
                "validation_subject": validation_subject,
                "training_subjects": str(split["training_subjects"]),
                "train_windows": int(train_mask.sum()),
                "test_windows": int(test_mask.sum()),
                "majority_class": majority_class,
                **metrics,
            }
        )
    baseline_dir = output_root / "majority_class_baseline"
    atomic_write_csv(baseline_dir / "loso_fold_metrics.csv", rows)
    summary: dict[str, object] = {
        "protocol_version": PROTOCOL_VERSION,
        "model": "training_majority_baseline",
        "configuration": "label-only",
        "channels": "",
        "quality": quality,
        "seed": seed,
        "folds": len(rows),
        "windows": int(labels.size),
        "n_features": 0,
        "bootstrap_resamples": bootstrap_resamples,
    }
    summary.update(
        summarize_metric_rows(
            rows,
            bootstrap_resamples=bootstrap_resamples,
            bootstrap_seed=seed,
        )
    )
    atomic_write_csv(baseline_dir / "loso_summary_ci.csv", [summary])
    return rows, summary


def main() -> None:
    args = parse_args()
    if args.min_validation_class_windows < 1:
        raise ValueError("--min-validation-class-windows must be positive")
    if args.bootstrap_resamples < 0:
        raise ValueError("--bootstrap-resamples must be non-negative")
    if args.rf_estimators < 1:
        raise ValueError("--rf-estimators must be positive")

    with np.load(args.features, allow_pickle=False) as data:
        all_features = data["X"]
        all_labels = data["y"].astype(np.int8)
        all_subjects = data["subjects"].astype(str)
        all_quality_flags = data["quality_flags"].astype(bool)
        all_starts = data["start_seconds"]
        feature_names = data["feature_names"]

    available_subjects = sorted(str(subject) for subject in np.unique(all_subjects))
    selected_subjects = set(args.subjects or available_subjects)
    unknown = sorted(selected_subjects - set(available_subjects))
    if unknown:
        raise ValueError(f"Unknown requested subjects: {unknown}")
    excluded = set(args.exclude_subjects)
    unknown_excluded = sorted(excluded - set(available_subjects))
    if unknown_excluded:
        raise ValueError(f"Unknown excluded subjects: {unknown_excluded}")
    selected_subjects -= excluded
    cohort_mask = np.isin(all_subjects, sorted(selected_subjects))
    if args.quality == "good":
        cohort_mask &= ~all_quality_flags

    labels = all_labels[cohort_mask]
    subjects = all_subjects[cohort_mask]
    quality_flags = all_quality_flags[cohort_mask]
    starts = all_starts[cohort_mask]
    cohort_subjects = sorted(str(subject) for subject in np.unique(subjects))
    if len(cohort_subjects) < 3:
        raise ValueError("At least three subjects are required for train/validation/test")

    split_rows = build_split_rows(
        subjects,
        labels,
        min_class_windows=args.min_validation_class_windows,
    )
    args.output_root.mkdir(parents=True, exist_ok=True)
    save_or_validate_splits(
        args.output_root / "loso_splits.csv",
        split_rows,
        resume=args.resume,
    )
    print(
        f"Cohort: {len(cohort_subjects)} subjects, {labels.size} windows; "
        f"quality={args.quality}; excluded={sorted(excluded)}",
        flush=True,
    )

    summary_rows: list[dict[str, object]] = []
    for configuration in args.configurations:
        channels = CHANNEL_CONFIGURATIONS[configuration]
        column_indices = select_feature_columns(feature_names, channels)
        features = all_features[cohort_mask][:, column_indices]
        for model_name in args.models:
            _, summary = run_model_configuration(
                features,
                labels,
                subjects,
                quality_flags,
                starts,
                split_rows,
                args.output_root,
                configuration,
                channels,
                model_name,
                args.quality,
                args.seed,
                args.rf_estimators,
                args.bootstrap_resamples,
                args.resume,
            )
            summary_rows.append(summary)
            print(
                f"Summary {configuration}/{model_name}: balanced accuracy="
                f"{float(summary['balanced_accuracy_mean']):.3f} "
                f"[95% CI {float(summary['balanced_accuracy_ci95_low']):.3f}, "
                f"{float(summary['balanced_accuracy_ci95_high']):.3f}]",
                flush=True,
            )

    _, baseline_summary = run_majority_baseline(
        labels,
        subjects,
        split_rows,
        args.output_root,
        args.quality,
        args.seed,
        args.bootstrap_resamples,
    )
    summary_rows.append(baseline_summary)
    atomic_write_csv(args.output_root / "loso_summary_all_configurations.csv", summary_rows)
    print(f"Saved complete benchmark: {args.output_root}", flush=True)


if __name__ == "__main__":
    main()
