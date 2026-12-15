"""Build the fixed 27-fold LOSO manifest for the Figshare driving dataset."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from evaluation_protocol import atomic_write_csv, choose_validation_group, read_csv


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_VERSION = "figshare-driving-loso-5validation-threshold-v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=(
            REPOSITORY_ROOT
            / "data"
            / "figshare_driving"
            / "eegnet_processed"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            REPOSITORY_ROOT
            / "results"
            / "figshare_driving_loso_5val_27subjects"
            / "loso_splits.csv"
        ),
    )
    parser.add_argument("--validation-subject-count", type=int, default=5)
    parser.add_argument("--min-validation-class-windows", type=int, default=100)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_subject_counts(data_root: Path) -> dict[str, tuple[int, int]]:
    counts: dict[str, tuple[int, int]] = {}
    paths = sorted(data_root.glob("subject_*/*.npz"))
    if len(paths) != 62:
        raise ValueError(f"Expected 62 session files, found {len(paths)}")
    labels_by_subject: dict[str, list[np.ndarray]] = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            subject = str(data["subject_id"])
            labels = data["y"].astype(np.int8, copy=False)
        labels_by_subject.setdefault(subject, []).append(labels)
    if len(labels_by_subject) != 27:
        raise ValueError(f"Expected 27 subjects, found {len(labels_by_subject)}")
    for subject, blocks in labels_by_subject.items():
        labels = np.concatenate(blocks)
        counts[subject] = (int(np.sum(labels == 0)), int(np.sum(labels == 1)))
    return counts


def main() -> None:
    args = parse_args()
    counts = load_subject_counts(args.data_root)
    subjects = sorted(counts)
    validation_uses: Counter[str] = Counter()
    rows: list[dict[str, object]] = []
    for fold, test_subject in enumerate(subjects, start=1):
        validation_subjects = choose_validation_group(
            counts,
            test_subject,
            group_size=args.validation_subject_count,
            min_group_class_windows=args.min_validation_class_windows,
            prior_validation_uses=validation_uses,
        )
        validation_uses.update(validation_subjects)
        validation_set = set(validation_subjects)
        training_subjects = [
            subject
            for subject in subjects
            if subject != test_subject and subject not in validation_set
        ]
        validation_alert = sum(counts[subject][0] for subject in validation_subjects)
        validation_fatigue = sum(counts[subject][1] for subject in validation_subjects)
        rows.append(
            {
                "protocol_version": PROTOCOL_VERSION,
                "fold": fold,
                "quality": "all",
                "test_subject": test_subject,
                "validation_subjects": ";".join(validation_subjects),
                "training_subjects": ";".join(training_subjects),
                "n_training_subjects": len(training_subjects),
                "n_validation_subjects": len(validation_subjects),
                "test_alert_windows": counts[test_subject][0],
                "test_fatigue_windows": counts[test_subject][1],
                "validation_alert_windows": validation_alert,
                "validation_fatigue_windows": validation_fatigue,
            }
        )

    if (
        sum(validation_uses.values()) != len(subjects) * args.validation_subject_count
        or min(validation_uses.values()) < 4
        or max(validation_uses.values()) > 6
    ):
        raise ValueError(
            "Validation rotation is unexpectedly imbalanced: "
            f"{dict(validation_uses)}"
        )
    if any(
        int(row["n_training_subjects"]) != 21
        or int(row["n_validation_subjects"]) != 5
        for row in rows
    ):
        raise ValueError("Every fold must contain 21 train, 5 validation, 1 test")

    normalized = [
        {str(key): str(value) for key, value in row.items()} for row in rows
    ]
    if args.output.exists() and not args.overwrite:
        if read_csv(args.output) != normalized:
            raise FileExistsError(
                f"Existing manifest differs: {args.output}. Use --overwrite."
            )
        print(f"Existing split manifest is identical: {args.output}")
        return
    atomic_write_csv(args.output, rows)
    print(
        f"Saved {len(rows)} folds (21 train + 5 validation + 1 test): "
        f"{args.output}; validation-use range="
        f"{min(validation_uses.values())}-{max(validation_uses.values())}"
    )


if __name__ == "__main__":
    main()
