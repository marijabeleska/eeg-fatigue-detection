"""Build deterministic five-fold subject-grouped LaBraM fine-tuning splits."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from evaluation_protocol import atomic_write_csv, read_csv


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_VERSION = "mpd-df-5fold-5validation-threshold-v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=REPOSITORY_ROOT / "data" / "labram_processed",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            REPOSITORY_ROOT
            / "results"
            / "labram_finetune_5fold_50subjects"
            / "grouped_cv_splits.csv"
        ),
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--validation-subject-count", type=int, default=5)
    parser.add_argument("--subjects", nargs="+")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def subject_class_counts(data_root: Path, subject: str) -> tuple[int, int]:
    path = (
        data_root
        / f"participant_{subject}"
        / "eeg_windows_4ch_5s_200hz_uv.npz"
    )
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as data:
        labels = data["y"].astype(np.int8)
    return int((labels == 0).sum()), int((labels == 1).sum())


def make_test_groups(
    counts: dict[str, tuple[int, int]], number_of_folds: int
) -> list[list[str]]:
    """Distribute the full range of fatigue ratios across equal-sized folds."""

    subjects = sorted(
        counts,
        key=lambda subject: (
            -(counts[subject][1] / sum(counts[subject])),
            -sum(counts[subject]),
            subject,
        ),
    )
    if len(subjects) % number_of_folds:
        raise ValueError("Subject count must be divisible by the number of folds")
    groups = [[] for _ in range(number_of_folds)]
    block_size = number_of_folds
    for block_start in range(0, len(subjects), block_size):
        block = subjects[block_start : block_start + block_size]
        if (block_start // block_size) % 2:
            block = list(reversed(block))
        for fold_index, subject in enumerate(block):
            groups[fold_index].append(subject)
    return [sorted(group) for group in groups]


def choose_validation_group(
    counts: dict[str, tuple[int, int]],
    excluded: set[str],
    group_size: int,
    prior_uses: Counter[str],
) -> list[str]:
    eligible = [subject for subject in counts if subject not in excluded]
    alert_total = sum(counts[subject][0] for subject in eligible)
    fatigue_total = sum(counts[subject][1] for subject in eligible)
    target_ratio = fatigue_total / (alert_total + fatigue_total)
    selected: list[str] = []
    pooled_alert = 0
    pooled_fatigue = 0
    for _ in range(group_size):
        candidates: list[tuple[int, float, str]] = []
        for subject in eligible:
            if subject in selected:
                continue
            alert, fatigue = counts[subject]
            ratio = (pooled_fatigue + fatigue) / (
                pooled_alert + pooled_fatigue + alert + fatigue
            )
            candidates.append(
                (prior_uses[subject], abs(ratio - target_ratio), subject)
            )
        chosen = min(candidates)[2]
        selected.append(chosen)
        alert, fatigue = counts[chosen]
        pooled_alert += alert
        pooled_fatigue += fatigue
    if pooled_alert == 0 or pooled_fatigue == 0:
        raise ValueError("Validation group must contain both classes")
    return sorted(selected)


def main() -> None:
    args = parse_args()
    subjects = args.subjects or [f"{number:02d}" for number in range(1, 51)]
    if len(subjects) != len(set(subjects)):
        raise ValueError("Subjects must be unique")
    if args.folds < 2:
        raise ValueError("At least two folds are required")
    if args.validation_subject_count < 1:
        raise ValueError("At least one validation subject is required")

    counts = {
        subject: subject_class_counts(args.data_root, subject)
        for subject in sorted(subjects)
    }
    test_groups = make_test_groups(counts, args.folds)
    validation_uses: Counter[str] = Counter()
    rows: list[dict[str, object]] = []
    for fold_index, test_subjects in enumerate(test_groups, start=1):
        test_set = set(test_subjects)
        validation_subjects = choose_validation_group(
            counts,
            test_set,
            args.validation_subject_count,
            validation_uses,
        )
        validation_uses.update(validation_subjects)
        validation_set = set(validation_subjects)
        training_subjects = sorted(set(subjects) - test_set - validation_set)
        if set(training_subjects) & test_set or set(training_subjects) & validation_set:
            raise RuntimeError("Subject leakage detected while building splits")
        rows.append(
            {
                "protocol_version": PROTOCOL_VERSION,
                "fold": fold_index,
                "training_subjects": ";".join(training_subjects),
                "validation_subjects": ";".join(validation_subjects),
                "test_subjects": ";".join(test_subjects),
                "n_training_subjects": len(training_subjects),
                "n_validation_subjects": len(validation_subjects),
                "n_test_subjects": len(test_subjects),
                "train_alert_windows": sum(counts[item][0] for item in training_subjects),
                "train_fatigue_windows": sum(counts[item][1] for item in training_subjects),
                "validation_alert_windows": sum(
                    counts[item][0] for item in validation_subjects
                ),
                "validation_fatigue_windows": sum(
                    counts[item][1] for item in validation_subjects
                ),
                "test_alert_windows": sum(counts[item][0] for item in test_subjects),
                "test_fatigue_windows": sum(counts[item][1] for item in test_subjects),
            }
        )

    flattened_tests = [
        subject for group in test_groups for subject in group
    ]
    if sorted(flattened_tests) != sorted(subjects):
        raise RuntimeError("Every subject must appear in exactly one test fold")

    if args.output.exists() and not args.overwrite:
        existing = read_csv(args.output)
        normalized = [
            {str(key): str(value) for key, value in row.items()} for row in rows
        ]
        if existing != normalized:
            raise FileExistsError(
                f"Existing split manifest differs: {args.output}. Use --overwrite."
            )
        print(f"Existing split manifest is identical: {args.output}")
        return
    atomic_write_csv(args.output, rows)
    print(f"Saved {len(rows)} grouped folds: {args.output}")


if __name__ == "__main__":
    main()
