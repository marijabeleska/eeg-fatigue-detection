from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
AGGREGATOR = SCRIPTS_DIR / "aggregate_figshare_eegnet_seeds.py"
TEMP_PARENT = Path(__file__).resolve().parents[2] / "tmp"
CONFIGURATIONS = ("O1", "O1-O2", "C3-C4-O1-O2")


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class AggregateFigshareEEGNetSeedsTest(unittest.TestCase):
    def test_two_seed_subject_level_aggregation(self) -> None:
        TEMP_PARENT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TEMP_PARENT) as temporary:
            root = Path(temporary)
            results_root = root / "results"
            for seed in (42, 123):
                for configuration in CONFIGURATIONS:
                    rows = []
                    for subject_number in range(1, 28):
                        subject = f"{subject_number:02d}"
                        value = 0.6 + 0.001 * subject_number + 0.0001 * seed
                        both_classes = subject_number <= 19
                        rows.append(
                            {
                                "protocol_version": "figshare-driving-loso-5validation-threshold-v1",
                                "model": "EEGNet-8,2",
                                "configuration": configuration,
                                "channels": configuration.replace("-", ";"),
                                "quality": "all",
                                "seed": seed,
                                "test_subject": subject,
                                "validation_subjects": "02;03;04;05;06",
                                "training_subjects": "07;08;09",
                                "test_windows": 10,
                                "accuracy": value,
                                "balanced_accuracy": value,
                                "precision": value,
                                "sensitivity_recall": value,
                                "specificity": value,
                                "f1": value,
                                "roc_auc": value,
                                "tn": 4,
                                "fp": 1,
                                "fn": 1 if both_classes else 0,
                                "tp": 4 if both_classes else 0,
                            }
                        )
                    write_rows(
                        results_root
                        / f"seed_{seed}"
                        / configuration
                        / "loso_fold_metrics.csv",
                        rows,
                    )
                baseline_rows = []
                for subject_number in range(1, 28):
                    subject = f"{subject_number:02d}"
                    both_classes = subject_number <= 19
                    baseline_rows.append(
                        {
                            "protocol_version": "figshare-driving-loso-5validation-threshold-v1",
                            "model": "training_majority_baseline",
                            "configuration": "label-only",
                            "quality": "all",
                            "seed": seed,
                            "test_subject": subject,
                            "validation_subjects": "02;03;04;05;06",
                            "training_subjects": "07;08;09",
                            "accuracy": 0.5,
                            "balanced_accuracy": 0.5,
                            "precision": 0.0,
                            "sensitivity_recall": 0.0,
                            "specificity": 1.0,
                            "f1": 0.0,
                            "roc_auc": 0.5,
                            "tn": 5,
                            "fp": 0,
                            "fn": 5 if both_classes else 0,
                            "tp": 0,
                        }
                    )
                write_rows(
                    results_root
                    / f"seed_{seed}"
                    / "majority_class_baseline"
                    / "loso_fold_metrics.csv",
                    baseline_rows,
                )

            output_dir = root / "combined"
            subprocess.run(
                [
                    sys.executable,
                    str(AGGREGATOR),
                    "--results-root",
                    str(results_root),
                    "--output-dir",
                    str(output_dir),
                    "--seeds",
                    "42",
                    "123",
                    "--bootstrap-resamples",
                    "20",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            with (output_dir / "loso_summary_ci_2seeds.csv").open(
                encoding="utf-8", newline=""
            ) as handle:
                summaries = list(csv.DictReader(handle))
            self.assertEqual(len(summaries), 4)
            self.assertEqual(summaries[0]["n_seeds"], "2")
            self.assertEqual(summaries[0]["folds"], "19")
            self.assertEqual(
                summaries[0]["evaluation_subject_rule"], "both-classes-only"
            )


if __name__ == "__main__":
    unittest.main()
