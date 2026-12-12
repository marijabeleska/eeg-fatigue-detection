"""Build deterministic outer-LOSO splits with grouped validation subjects."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from evaluation_protocol import atomic_write_csv, choose_validation_group, read_csv


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_VERSION = "mpd-df-loso-5validation-threshold-v2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features",
        type=Path,
        default=REPOSITORY_ROOT / "data" / "features" / "frequency_features_4ch_5s.npz",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPOSITORY_ROOT
        / "results"
        / "fair_loso_5val_50subjects"
        / "loso_splits.csv",
    )
    parser.add_argument("--validation-subject-count", type=int, default=5)
    parser.add_argument("--min-validation-class-windows", type=int, default=100)
    parser.add_argument("--quality", choices=("all", "good"), default="all")
    parser.add_argument("--subjects", nargs="+")
    parser.add_argument("--exclude-subjects", nargs="*", default=[])
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def class_counts(labels: np.ndarray) -> tuple[int, int]:
    return int((labels == 0).sum()), int((labels == 1).sum())


def main() -> None:
    args = parse_args()
    with np.load(args.features, allow_pickle=False) as data:
        labels = data["y"].astype(np.int8)
        subjects = data["subjects"].astype(str)
        quality_flags = data["quality_flags"].astype(bool)

    available_subjects = sorted(str(subject) for subject in np.unique(subjects))
    selected_subjects = set(args.subjects or available_subjects)
    selected_subjects -= set(args.exclude_subjects)
    unknown = sorted(selected_subjects - set(available_subjects))
    if unknown:
        raise ValueError(f"Unknown requested subjects: {unknown}")
    keep = np.isin(subjects, sorted(selected_subjects))
    if args.quality == "good":
        keep &= ~quality_flags
    labels = labels[keep]
    subjects = subjects[keep]

    unique_subjects = sorted(str(subject) for subject in np.unique(subjects))
    subject_counts = {
        subject: class_counts(labels[subjects == subject])
        for subject in unique_subjects
    }
    validation_uses: Counter[str] = Counter()
    rows: list[dict[str, object]] = []
    for test_subject in unique_subjects:
        validation_subjects = choose_validation_group(
            subject_counts,
            test_subject,
            group_size=args.validation_subject_count,
            min_group_class_windows=args.min_validation_class_windows,
            prior_validation_uses=validation_uses,
        )
        validation_uses.update(validation_subjects)
        validation_set = set(validation_subjects)
        training_subjects = [
            subject
            for subject in unique_subjects
            if subject != test_subject and subject not in validation_set
        ]
        validation_alert = sum(subject_counts[item][0] for item in validation_subjects)
        validation_fatigue = sum(subject_counts[item][1] for item in validation_subjects)
        rows.append(
            {
                "protocol_version": PROTOCOL_VERSION,
                "quality": args.quality,
                "test_subject": test_subject,
                "validation_subjects": ";".join(validation_subjects),
                "training_subjects": ";".join(training_subjects),
                "n_training_subjects": len(training_subjects),
                "n_validation_subjects": len(validation_subjects),
                "validation_alert_windows": validation_alert,
                "validation_fatigue_windows": validation_fatigue,
            }
        )

    if args.output.exists() and not args.overwrite:
        existing = read_csv(args.output)
        normalized = [
            {str(key): str(value) for key, value in row.items()}
            for row in rows
        ]
        if existing != normalized:
            raise FileExistsError(
                f"Existing split manifest differs: {args.output}. Use --overwrite."
            )
        print(f"Existing split manifest is identical: {args.output}")
        return
    atomic_write_csv(args.output, rows)
    print(
        f"Saved {len(rows)} folds with {args.validation_subject_count} validation "
        f"subjects per fold: {args.output}"
    )


if __name__ == "__main__":
    main()
