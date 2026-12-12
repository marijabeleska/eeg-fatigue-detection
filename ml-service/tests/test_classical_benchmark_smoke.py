from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


ML_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ML_ROOT / "scripts" / "benchmark_classical_loso.py"


class ClassicalBenchmarkSmokeTest(unittest.TestCase):
    def test_end_to_end_synthetic_features_and_resume(self) -> None:
        with tempfile.TemporaryDirectory(dir=ML_ROOT.parent) as temporary_directory:
            root = Path(temporary_directory)
            feature_path = root / "features.npz"
            output_root = root / "results"
            rng = np.random.default_rng(17)
            subjects = ["01", "02", "03", "04"]
            labels = np.tile(np.asarray([0, 1], dtype=np.int8), 20)
            feature_names = np.asarray(
                [
                    f"{channel}_feature_{index}"
                    for channel in ("C3", "C4", "O1", "O2")
                    for index in range(9)
                ]
            )
            blocks = []
            for _ in subjects:
                block = rng.normal(size=(labels.size, feature_names.size)).astype(np.float32)
                block[:, 18] += labels * 1.5
                blocks.append(block)
            np.savez_compressed(
                feature_path,
                X=np.vstack(blocks),
                y=np.tile(labels, len(subjects)),
                subjects=np.repeat(np.asarray(subjects), labels.size),
                quality_flags=np.zeros(labels.size * len(subjects), dtype=np.int8),
                start_seconds=np.tile(np.arange(labels.size) * 5, len(subjects)),
                feature_names=feature_names,
            )

            command = [
                sys.executable,
                str(SCRIPT),
                "--features",
                str(feature_path),
                "--output-root",
                str(output_root),
                "--configurations",
                "O1",
                "--models",
                "logistic_regression",
                "random_forest",
                "--min-validation-class-windows",
                "5",
                "--bootstrap-resamples",
                "100",
                "--rf-estimators",
                "10",
                "--resume",
            ]
            subprocess.run(command, check=True, capture_output=True, text=True)
            subprocess.run(command, check=True, capture_output=True, text=True)

            with (output_root / "loso_splits.csv").open(
                "r", encoding="utf-8", newline=""
            ) as csv_file:
                self.assertEqual(len(list(csv.DictReader(csv_file))), 4)
            for model_name in ("logistic_regression", "random_forest"):
                model_dir = output_root / "O1" / model_name
                with (model_dir / "loso_fold_metrics.csv").open(
                    "r", encoding="utf-8", newline=""
                ) as csv_file:
                    rows = list(csv.DictReader(csv_file))
                self.assertEqual(len(rows), 4)
                self.assertTrue(all("selected_threshold" in row for row in rows))
                self.assertEqual(
                    len(list((model_dir / "predictions").glob("test_subject_*.csv"))),
                    4,
                )
                self.assertTrue((model_dir / "loso_summary_ci.csv").is_file())
            self.assertTrue(
                (output_root / "majority_class_baseline" / "loso_summary_ci.csv").is_file()
            )
            self.assertTrue((output_root / "loso_summary_all_configurations.csv").is_file())


if __name__ == "__main__":
    unittest.main()
