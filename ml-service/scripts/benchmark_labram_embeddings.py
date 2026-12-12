"""Fair LOSO benchmark for frozen LaBraM embeddings on MPD-DF.

Each outer fold holds out one test subject and one validation subject. The
linear probe and scaler are fitted only on the remaining subjects. A decision
threshold is selected on the validation subject and then applied once to the
held-out test subject.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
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


CHANNEL_CONFIGURATIONS: dict[str, tuple[str, ...]] = {
    "O1": ("O1",),
    "O1-O2": ("O1", "O2"),
    "C3-C4-O1-O2": ("C3", "C4", "O1", "O2"),
}
PROTOCOL_VERSION = "mpd-df-loso-validation-threshold-v1"
MODEL_NAME = "LaBraM frozen encoder + logistic regression"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--subjects",
        nargs="+",
        default=[f"{number:02d}" for number in range(1, 31)],
    )
    parser.add_argument(
        "--exclude-subjects",
        nargs="*",
        default=[],
        help="Subjects removed from train, validation, and test (for sensitivity analyses).",
    )
    parser.add_argument(
        "--configurations",
        nargs="+",
        choices=tuple(CHANNEL_CONFIGURATIONS),
        default=list(CHANNEL_CONFIGURATIONS),
    )
    parser.add_argument("--quality", choices=("all", "good"), default="all")
    parser.add_argument("--min-validation-class-windows", type=int, default=20)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Keep valid completed folds and continue the remaining folds.",
    )
    return parser.parse_args()


def class_counts(labels: np.ndarray) -> tuple[int, int]:
    fatigue = int(np.asarray(labels).sum())
    return int(labels.size - fatigue), fatigue


def load_configuration(
    embeddings_root: Path,
    configuration: str,
    subjects: Sequence[str],
    quality: str,
) -> dict[str, object]:
    feature_blocks: list[np.ndarray] = []
    label_blocks: list[np.ndarray] = []
    raw_label_blocks: list[np.ndarray] = []
    quality_blocks: list[np.ndarray] = []
    start_blocks: list[np.ndarray] = []
    subject_blocks: list[np.ndarray] = []
    expected_channels = CHANNEL_CONFIGURATIONS[configuration]

    for subject in subjects:
        path = embeddings_root / configuration / f"labram_embeddings_subject_{subject}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Embeddings not found: {path}")
        with np.load(path, allow_pickle=False) as data:
            features = data["X"].astype(np.float32, copy=True)
            labels = data["y"].astype(np.int8, copy=True)
            raw_labels = data["raw_labels"].astype(np.int8, copy=True)
            quality_flags = data["quality_flags"].astype(np.int8, copy=True)
            starts = data["start_seconds"].astype(np.float64, copy=True)
            channels = tuple(str(value) for value in data["channels"])
            if str(data["subject_id"]) != subject:
                raise ValueError(f"Subject mismatch in {path}")
            if str(data["configuration"]) != configuration:
                raise ValueError(f"Configuration mismatch in {path}")
            if channels != expected_channels:
                raise ValueError(
                    f"Expected channels {expected_channels}, found {channels} in {path}"
                )

        count = labels.size
        if features.ndim != 2 or features.shape != (count, 200):
            raise ValueError(f"Invalid embedding shape in {path}: {features.shape}")
        if not (raw_labels.shape == quality_flags.shape == starts.shape == labels.shape):
            raise ValueError(f"Metadata length mismatch in {path}")
        if not np.isfinite(features).all() or not np.isfinite(starts).all():
            raise ValueError(f"Non-finite data in {path}")

        keep = np.ones(count, dtype=bool) if quality == "all" else quality_flags == 0
        if not keep.any():
            raise ValueError(f"No {quality} windows remain for subject {subject}")
        feature_blocks.append(features[keep])
        label_blocks.append(labels[keep])
        raw_label_blocks.append(raw_labels[keep])
        quality_blocks.append(quality_flags[keep])
        start_blocks.append(starts[keep])
        subject_blocks.append(np.full(int(keep.sum()), subject, dtype="U2"))

    return {
        "features": np.vstack(feature_blocks),
        "labels": np.concatenate(label_blocks),
        "raw_labels": np.concatenate(raw_label_blocks),
        "quality_flags": np.concatenate(quality_blocks),
        "start_seconds": np.concatenate(start_blocks),
        "subjects": np.concatenate(subject_blocks),
        "channels": expected_channels,
    }


def build_split_rows(
    labels: np.ndarray,
    window_subjects: np.ndarray,
    active_subjects: Sequence[str],
    min_class_windows: int,
) -> list[dict[str, object]]:
    counts = {
        subject: class_counts(labels[window_subjects == subject])
        for subject in active_subjects
    }
    validation_uses = {subject: 0 for subject in active_subjects}
    rows: list[dict[str, object]] = []
    for fold, test_subject in enumerate(active_subjects, start=1):
        validation_subject = choose_validation_subject(
            counts,
            test_subject,
            min_class_windows=min_class_windows,
            prior_validation_uses=validation_uses,
        )
        validation_uses[validation_subject] += 1
        training_subjects = [
            subject
            for subject in active_subjects
            if subject not in {test_subject, validation_subject}
        ]
        rows.append(
            {
                "protocol_version": PROTOCOL_VERSION,
                "fold": fold,
                "test_subject": test_subject,
                "validation_subject": validation_subject,
                "validation_use_number": validation_uses[validation_subject],
                "training_subjects": ";".join(training_subjects),
                "n_training_subjects": len(training_subjects),
                "test_alert_windows": counts[test_subject][0],
                "test_fatigue_windows": counts[test_subject][1],
                "validation_alert_windows": counts[validation_subject][0],
                "validation_fatigue_windows": counts[validation_subject][1],
            }
        )
    return rows


def normalized_rows(rows: Sequence[Mapping[str, object]]) -> list[dict[str, str]]:
    return [{key: str(value) for key, value in row.items()} for row in rows]


def save_or_validate_splits(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if path.exists():
        existing = read_csv(path)
        if existing != normalized_rows(rows):
            raise ValueError(
                f"Existing split manifest does not match this run: {path}. "
                "Use a new output root."
            )
    else:
        atomic_write_csv(path, rows)


def save_window_predictions(
    path: Path,
    configuration: str,
    test_subject: str,
    validation_subject: str,
    threshold: float,
    labels: np.ndarray,
    raw_labels: np.ndarray,
    quality_flags: np.ndarray,
    starts: np.ndarray,
    probabilities: np.ndarray,
) -> None:
    predictions = (probabilities >= threshold).astype(np.int8)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    fieldnames = (
        "protocol_version", "model", "configuration", "test_subject",
        "validation_subject", "window_index", "start_seconds", "raw_label",
        "binary_label", "quality_flag", "probability", "threshold", "prediction",
    )
    with temporary.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for index in range(labels.size):
            writer.writerow(
                {
                    "protocol_version": PROTOCOL_VERSION,
                    "model": MODEL_NAME,
                    "configuration": configuration,
                    "test_subject": test_subject,
                    "validation_subject": validation_subject,
                    "window_index": index,
                    "start_seconds": float(starts[index]),
                    "raw_label": int(raw_labels[index]),
                    "binary_label": int(labels[index]),
                    "quality_flag": int(quality_flags[index]),
                    "probability": float(probabilities[index]),
                    "threshold": threshold,
                    "prediction": int(predictions[index]),
                }
            )
    os.replace(temporary, path)


def run_configuration(
    dataset: Mapping[str, object],
    configuration: str,
    split_rows: Sequence[Mapping[str, object]],
    output_root: Path,
    quality: str,
    seed: int,
    bootstrap_resamples: int,
    resume: bool,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    features = np.asarray(dataset["features"])
    labels = np.asarray(dataset["labels"])
    raw_labels = np.asarray(dataset["raw_labels"])
    quality_flags = np.asarray(dataset["quality_flags"])
    starts = np.asarray(dataset["start_seconds"])
    window_subjects = np.asarray(dataset["subjects"])
    channels = tuple(dataset["channels"])

    configuration_dir = output_root / configuration
    folds_path = configuration_dir / "loso_fold_metrics.csv"
    prediction_dir = configuration_dir / "predictions"
    if folds_path.exists() and not resume:
        raise FileExistsError(
            f"Fold results already exist: {folds_path}. Use --resume or a new output root."
        )
    rows: list[dict[str, object]] = (
        [dict(row) for row in read_csv(folds_path)] if folds_path.exists() else []
    )
    subject_order = {
        str(item["test_subject"]): index for index, item in enumerate(split_rows)
    }

    for position, split in enumerate(split_rows, start=1):
        test_subject = str(split["test_subject"])
        validation_subject = str(split["validation_subject"])
        prediction_path = prediction_dir / f"test_subject_{test_subject}.csv"
        completed = next(
            (row for row in rows if str(row["test_subject"]) == test_subject), None
        )
        if resume and completed is not None and prediction_path.is_file():
            print(
                f"[{position}/{len(split_rows)}] {configuration}, subject "
                f"{test_subject}: complete; skipping", flush=True
            )
            continue
        rows = [row for row in rows if str(row["test_subject"]) != test_subject]

        test_mask = window_subjects == test_subject
        validation_mask = window_subjects == validation_subject
        train_mask = ~(test_mask | validation_mask)
        train_labels = labels[train_mask]
        validation_labels = labels[validation_mask]
        test_labels = labels[test_mask]
        if np.unique(train_labels).size != 2:
            raise ValueError(f"Training fold for subject {test_subject} has one class")
        if np.unique(validation_labels).size != 2:
            raise ValueError(f"Validation subject {validation_subject} has one class")

        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2_000, random_state=seed),
        )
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
            "model": MODEL_NAME,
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
        save_window_predictions(
            prediction_path, configuration, test_subject, validation_subject,
            threshold, test_labels, raw_labels[test_mask], quality_flags[test_mask],
            starts[test_mask], test_probabilities,
        )
        print(
            f"[{position}/{len(split_rows)}] {configuration}, subject {test_subject}: "
            f"threshold={threshold:.4f}, balanced accuracy="
            f"{float(metrics['balanced_accuracy']):.3f}, F1={float(metrics['f1']):.3f}",
            flush=True,
        )

    if len(rows) != len(split_rows):
        raise RuntimeError(
            f"Expected {len(split_rows)} folds for {configuration}, found {len(rows)}"
        )
    summary: dict[str, object] = {
        "protocol_version": PROTOCOL_VERSION,
        "model": MODEL_NAME,
        "configuration": configuration,
        "channels": ";".join(channels),
        "quality": quality,
        "folds": len(rows),
        "windows": int(labels.size),
        "embedding_dim": int(features.shape[1]),
        "bootstrap_resamples": bootstrap_resamples,
    }
    summary.update(
        summarize_metric_rows(rows, bootstrap_resamples=bootstrap_resamples, bootstrap_seed=seed)
    )
    atomic_write_csv(configuration_dir / "loso_summary_ci.csv", [summary])
    print(
        f"Summary {configuration}: balanced accuracy="
        f"{float(summary['balanced_accuracy_mean']):.3f} "
        f"[95% CI {float(summary['balanced_accuracy_ci95_low']):.3f}, "
        f"{float(summary['balanced_accuracy_ci95_high']):.3f}]", flush=True
    )
    return rows, summary


def run_majority_baseline(
    labels: np.ndarray,
    window_subjects: np.ndarray,
    split_rows: Sequence[Mapping[str, object]],
    output_root: Path,
    quality: str,
    bootstrap_resamples: int,
    seed: int,
) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    for split in split_rows:
        test_subject = str(split["test_subject"])
        validation_subject = str(split["validation_subject"])
        test_mask = window_subjects == test_subject
        train_mask = ~(
            (window_subjects == test_subject) | (window_subjects == validation_subject)
        )
        train_labels = labels[train_mask]
        test_labels = labels[test_mask]
        train_alert, train_fatigue = class_counts(train_labels)
        majority_label = int(train_fatigue > train_alert)
        train_prevalence = float(train_fatigue / train_labels.size)
        predictions = np.full(test_labels.size, majority_label, dtype=np.int8)
        probabilities = np.full(test_labels.size, train_prevalence, dtype=np.float64)
        metrics = calculate_metrics_from_predictions(test_labels, predictions, probabilities)
        rows.append(
            {
                "protocol_version": PROTOCOL_VERSION,
                "model": "training-majority baseline",
                "configuration": "label-only",
                "quality": quality,
                "test_subject": test_subject,
                "validation_subject": validation_subject,
                "train_windows": int(train_mask.sum()),
                "test_windows": int(test_mask.sum()),
                "training_majority_label": majority_label,
                "training_fatigue_prevalence": train_prevalence,
                **metrics,
            }
        )
    baseline_dir = output_root / "majority_class_baseline"
    atomic_write_csv(baseline_dir / "loso_fold_metrics.csv", rows)
    summary: dict[str, object] = {
        "protocol_version": PROTOCOL_VERSION,
        "model": "training-majority baseline",
        "configuration": "label-only",
        "quality": quality,
        "folds": len(rows),
        "windows": int(labels.size),
        "bootstrap_resamples": bootstrap_resamples,
    }
    summary.update(
        summarize_metric_rows(rows, bootstrap_resamples=bootstrap_resamples, bootstrap_seed=seed)
    )
    atomic_write_csv(baseline_dir / "loso_summary_ci.csv", [summary])
    return summary


def main() -> None:
    args = parse_args()
    if args.min_validation_class_windows < 1:
        raise ValueError("--min-validation-class-windows must be positive")
    if args.bootstrap_resamples < 0:
        raise ValueError("--bootstrap-resamples must be non-negative")
    if len(args.subjects) != len(set(args.subjects)):
        raise ValueError("Duplicate subject IDs")
    excluded = set(args.exclude_subjects)
    unknown_exclusions = sorted(excluded - set(args.subjects))
    if unknown_exclusions:
        raise ValueError(f"Unknown excluded subjects: {unknown_exclusions}")
    active_subjects = [subject for subject in args.subjects if subject not in excluded]
    if len(active_subjects) < 3:
        raise ValueError("At least three active subjects are required")

    print(f"Protocol: {PROTOCOL_VERSION}")
    print(f"Active subjects ({len(active_subjects)}): {active_subjects}")
    print(f"Excluded subjects: {sorted(excluded)}")
    print(f"Quality: {args.quality}")

    reference = load_configuration(
        args.embeddings_root, args.configurations[0], active_subjects, args.quality
    )
    labels = np.asarray(reference["labels"])
    window_subjects = np.asarray(reference["subjects"])
    split_rows = build_split_rows(
        labels, window_subjects, active_subjects, args.min_validation_class_windows
    )
    args.output_root.mkdir(parents=True, exist_ok=True)
    save_or_validate_splits(args.output_root / "loso_splits.csv", split_rows)
    majority_summary = run_majority_baseline(
        labels, window_subjects, split_rows, args.output_root, args.quality,
        args.bootstrap_resamples, args.seed,
    )

    summaries: list[dict[str, object]] = []
    for configuration in args.configurations:
        dataset = reference if configuration == args.configurations[0] else load_configuration(
            args.embeddings_root, configuration, active_subjects, args.quality
        )
        if not np.array_equal(np.asarray(dataset["labels"]), labels) or not np.array_equal(
            np.asarray(dataset["subjects"]), window_subjects
        ):
            raise ValueError(f"Labels or window order differ for {configuration}")
        _, configuration_summary = run_configuration(
            dataset, configuration, split_rows, args.output_root, args.quality,
            args.seed, args.bootstrap_resamples, args.resume,
        )
        summaries.append(configuration_summary)
    summaries.append(majority_summary)
    atomic_write_csv(args.output_root / "loso_summary_all_configurations.csv", summaries)
    print(f"Complete. Results: {args.output_root}")


if __name__ == "__main__":
    main()
