from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ML_ROOT = Path(__file__).resolve().parents[1]
AGGREGATOR = ML_ROOT / "scripts" / "aggregate_figshare_labram_seeds.py"
TEMP_PARENT = ML_ROOT.parent / "tmp"
CONFIGURATIONS = ("O1", "O1-O2", "C3-C4-O1-O2")


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class AggregateFigshareLabramSeedsTest(unittest.TestCase):
    def test_subject_level_two_seed_aggregation(self) -> None:
        TEMP_PARENT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TEMP_PARENT) as temporary:
            root = Path(temporary)
            results_root = root / "results"
            for seed in (42, 123):
                for configuration in CONFIGURATIONS:
                    rows: list[dict[str, object]] = []
                    for number in range(1, 28):
                        subject = f"{number:02d}"
                        value = 0.55 + number * 0.002 + seed * 0.0001
                        both_classes = number <= 19
                        rows.append(
                            {
                                "protocol_version": "figshare-driving-loso-5validation-threshold-v1",
                                "model": "LaBraM-base full fine-tuning",
                                "configuration": configuration,
                                "channels": configuration.replace("-", ";"),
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
                        / "test_subject_metrics_all_folds.csv",
                        rows,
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
            self.assertEqual(len(summaries), 3)
            self.assertEqual({row["n_seeds"] for row in summaries}, {"2"})
            self.assertEqual({row["folds"] for row in summaries}, {"19"})
            self.assertEqual({row["windows"] for row in summaries}, {"190"})
            self.assertEqual(
                {row["evaluation_subject_rule"] for row in summaries},
                {"both-classes-only"},
            )


if __name__ == "__main__":
    unittest.main()
