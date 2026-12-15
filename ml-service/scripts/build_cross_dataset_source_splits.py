"""Build the fixed source-only splits for bidirectional zero-shot transfer."""

from __future__ import annotations

import argparse
from pathlib import Path

from evaluation_protocol import atomic_write_csv, read_csv


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_VERSION = "mpd-figshare-zero-shot-source-5validation-v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mpd-loso-splits",
        type=Path,
        default=(
            REPOSITORY_ROOT
            / "results"
            / "fair_loso_5val_50subjects"
            / "loso_splits.csv"
        ),
    )
    parser.add_argument(
        "--figshare-loso-splits",
        type=Path,
        default=(
            REPOSITORY_ROOT
            / "results"
            / "figshare_driving_loso_5val_27subjects"
            / "loso_splits.csv"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            REPOSITORY_ROOT
            / "ml-service"
            / "protocols"
            / "cross_dataset_source_splits.csv"
        ),
    )
    return parser.parse_args()


def parse_subjects(value: object) -> list[str]:
    return [subject for subject in str(value).split(";") if subject]


def build_source_row(
    loso_path: Path,
    source_dataset: str,
    target_dataset: str,
    expected_subjects: int,
) -> dict[str, object]:
    rows = read_csv(loso_path)
    if not rows:
        raise ValueError(f"Empty LOSO manifest: {loso_path}")
    first = rows[0]
    validation = parse_subjects(first["validation_subjects"])
    all_subjects = sorted(
        {
            subject
            for row in rows
            for subject in (
                parse_subjects(row["training_subjects"])
                + parse_subjects(row["validation_subjects"])
                + [str(row["test_subject"])]
            )
        }
    )
    if len(all_subjects) != expected_subjects:
        raise ValueError(
            f"Expected {expected_subjects} {source_dataset} subjects, "
            f"found {len(all_subjects)}"
        )
    if len(validation) != 5 or len(set(validation)) != 5:
        raise ValueError("Source validation group must contain five subjects")
    training = [subject for subject in all_subjects if subject not in validation]
    if set(training) & set(validation) or set(training) | set(validation) != set(all_subjects):
        raise RuntimeError("Training/validation source partition is invalid")
    return {
        "protocol_version": PROTOCOL_VERSION,
        "direction": f"{source_dataset}-to-{target_dataset}",
        "source_dataset": source_dataset,
        "target_dataset": target_dataset,
        "training_subjects": ";".join(training),
        "validation_subjects": ";".join(validation),
        "n_training_subjects": len(training),
        "n_validation_subjects": len(validation),
        "n_source_subjects": len(all_subjects),
        "source_loso_manifest": loso_path.name,
        "source_loso_reference_test_subject": str(first["test_subject"]),
        "label_harmonization": "binary alert=0 fatigue=1; source-native labels",
    }


def main() -> None:
    args = parse_args()
    rows = [
        build_source_row(args.mpd_loso_splits, "mpd-df", "figshare-driving", 50),
        build_source_row(
            args.figshare_loso_splits, "figshare-driving", "mpd-df", 27
        ),
    ]
    atomic_write_csv(args.output, rows)
    print(f"Saved fixed cross-dataset source splits: {args.output}")
    for row in rows:
        print(
            f"  {row['direction']}: {row['n_training_subjects']} train + "
            f"{row['n_validation_subjects']} validation"
        )


if __name__ == "__main__":
    main()
