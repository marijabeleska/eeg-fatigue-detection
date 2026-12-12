from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


ML_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ML_ROOT / "scripts" / "benchmark_labram_embeddings.py"
CONFIGURATIONS = {
    "O1": ("O1",),
    "O1-O2": ("O1", "O2"),
    "C3-C4-O1-O2": ("C3", "C4", "O1", "O2"),
}


class LabramBenchmarkSmokeTest(unittest.TestCase):
    def test_end_to_end_synthetic_embeddings_and_resume(self) -> None:
        with tempfile.TemporaryDirectory(dir=ML_ROOT.parent) as temporary_directory:
            root = Path(temporary_directory)
            embeddings_root = root / "embeddings"
            output_root = root / "results"
            rng = np.random.default_rng(11)
            subjects = ["01", "02", "03", "04"]
            labels = np.tile(np.asarray([0, 1], dtype=np.int8), 20)
            for configuration, channels in CONFIGURATIONS.items():
                directory = embeddings_root / configuration
                directory.mkdir(parents=True)
                for subject in subjects:
                    features = rng.normal(size=(labels.size, 200)).astype(np.float32)
                    features[:, 0] += labels * 1.5
                    np.savez_compressed(
                        directory / f"labram_embeddings_subject_{subject}.npz",
                        X=features,
                        y=labels,
                        raw_labels=labels,
                        quality_flags=np.zeros(labels.size, dtype=np.int8),
                        start_seconds=np.arange(labels.size, dtype=np.float32) * 5,
                        subject_id=np.asarray(subject),
                        configuration=np.asarray(configuration),
                        channels=np.asarray(channels),
                    )

            command = [
                sys.executable,
                str(SCRIPT),
                "--embeddings-root",
                str(embeddings_root),
                "--output-root",
                str(output_root),
                "--subjects",
                *subjects,
                "--configurations",
                *CONFIGURATIONS,
                "--min-validation-class-windows",
                "5",
                "--bootstrap-resamples",
                "100",
                "--resume",
            ]
            subprocess.run(command, check=True, capture_output=True, text=True)
            subprocess.run(command, check=True, capture_output=True, text=True)

            with (output_root / "loso_splits.csv").open(
                "r", encoding="utf-8", newline=""
            ) as csv_file:
                self.assertEqual(len(list(csv.DictReader(csv_file))), 4)
            for configuration in CONFIGURATIONS:
                with (output_root / configuration / "loso_fold_metrics.csv").open(
                    "r", encoding="utf-8", newline=""
                ) as csv_file:
                    rows = list(csv.DictReader(csv_file))
                self.assertEqual(len(rows), 4)
                predictions = list(
                    (output_root / configuration / "predictions").glob(
                        "test_subject_*.csv"
                    )
                )
                self.assertEqual(len(predictions), 4)
            self.assertTrue(
                (output_root / "majority_class_baseline" / "loso_summary_ci.csv").is_file()
            )
            self.assertTrue((output_root / "loso_summary_all_configurations.csv").is_file())


if __name__ == "__main__":
    unittest.main()
