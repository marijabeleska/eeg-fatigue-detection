from __future__ import annotations

import csv
import sys
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from build_cross_dataset_source_splits import (  # noqa: E402
    PROTOCOL_VERSION,
    build_source_row,
)


def write_manifest(path: Path, subject_count: int, validation: list[str]) -> None:
    subjects = [f"{number:02d}" for number in range(1, subject_count + 1)]
    test_subject = subjects[0]
    training = [
        subject
        for subject in subjects
        if subject != test_subject and subject not in validation
    ]
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=(
                "protocol_version",
                "test_subject",
                "validation_subjects",
                "training_subjects",
            ),
        )
        writer.writeheader()
        writer.writerow(
            {
                "protocol_version": "source-loso",
                "test_subject": test_subject,
                "validation_subjects": ";".join(validation),
                "training_subjects": ";".join(training),
            }
        )


def test_source_split_returns_loso_test_subject_to_training(tmp_path: Path) -> None:
    manifest = tmp_path / "loso.csv"
    validation = ["02", "03", "04", "05", "06"]
    write_manifest(manifest, 10, validation)

    row = build_source_row(manifest, "source", "target", 10)

    training = row["training_subjects"].split(";")
    observed_validation = row["validation_subjects"].split(";")
    assert row["protocol_version"] == PROTOCOL_VERSION
    assert row["n_training_subjects"] == 5
    assert row["n_validation_subjects"] == 5
    assert "01" in training
    assert set(training).isdisjoint(observed_validation)
    assert set(training) | set(observed_validation) == {
        f"{number:02d}" for number in range(1, 11)
    }
