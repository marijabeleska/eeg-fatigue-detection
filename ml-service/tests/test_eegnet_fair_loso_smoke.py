from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


ML_ROOT = Path(__file__).resolve().parents[1]
BUILD_SPLITS = ML_ROOT / "scripts" / "build_grouped_loso_splits.py"
BENCHMARK = ML_ROOT / "scripts" / "benchmark_eegnet_fair_loso.py"


class EEGNetFairLosoSmokeTest(unittest.TestCase):
    def test_one_fold_end_to_end_and_resume(self) -> None:
        with tempfile.TemporaryDirectory(dir=ML_ROOT.parent) as temporary_directory:
            root = Path(temporary_directory)
            data_root = root / "processed"
            feature_path = root / "features.npz"
            split_path = root / "loso_splits.csv"
            output_root = root / "results"
            rng = np.random.default_rng(23)
            subject_ids = [f"{number:02d}" for number in range(1, 51)]
            labels = np.asarray([0, 0, 1, 1], dtype=np.int8)
            channels = np.asarray(["C3", "C4", "O1", "O2"])
            feature_names = np.asarray(
                [
                    f"{channel}_feature_{index}"
                    for channel in channels
                    for index in range(9)
                ]
            )
            feature_blocks = []
            for subject in subject_ids:
                directory = data_root / f"participant_{subject}"
                directory.mkdir(parents=True)
                windows = rng.normal(size=(4, 4, 64)).astype(np.float32)
                windows[labels == 1, 2, :] += 0.4
                np.savez_compressed(
                    directory / "eeg_windows_4ch_5s.npz",
                    X=windows,
                    y=labels,
                    raw_labels=labels,
                    quality_flags=np.zeros(4, dtype=np.int8),
                    start_seconds=np.arange(4, dtype=np.float32) * 5,
                    channels=channels,
                    sampling_rate=np.asarray(128.0),
                )
                features = rng.normal(size=(4, 36)).astype(np.float32)
                feature_blocks.append(features)
            np.savez_compressed(
                feature_path,
                X=np.vstack(feature_blocks),
                y=np.tile(labels, len(subject_ids)),
                subjects=np.repeat(np.asarray(subject_ids), labels.size),
                quality_flags=np.zeros(labels.size * len(subject_ids), dtype=np.int8),
                start_seconds=np.tile(np.arange(4, dtype=np.float32) * 5, len(subject_ids)),
                feature_names=feature_names,
            )

            subprocess.run(
                [
                    sys.executable,
                    str(BUILD_SPLITS),
                    "--features",
                    str(feature_path),
                    "--output",
                    str(split_path),
                    "--validation-subject-count",
                    "5",
                    "--min-validation-class-windows",
                    "2",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            command = [
                sys.executable,
                str(BENCHMARK),
                "--data-root",
                str(data_root),
                "--split-file",
                str(split_path),
                "--output-root",
                str(output_root),
                "--configuration",
                "O1",
                "--test-subjects",
                "01",
                "--epochs",
                "1",
                "--patience",
                "1",
                "--batch-size",
                "32",
                "--num-workers",
                "0",
                "--bootstrap-resamples",
                "10",
                "--device",
                "cpu",
                "--resume",
            ]
            subprocess.run(command, check=True, capture_output=True, text=True)
            subprocess.run(command, check=True, capture_output=True, text=True)

            run_dir = output_root / "seed_42" / "O1"
            with (run_dir / "loso_fold_metrics.csv").open(
                "r", encoding="utf-8", newline=""
            ) as csv_file:
                rows = list(csv.DictReader(csv_file))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["n_training_subjects"], "44")
            self.assertEqual(rows[0]["n_validation_subjects"], "5")
            self.assertTrue((run_dir / "predictions" / "test_subject_01.csv").is_file())
            self.assertTrue((run_dir / "models" / "eegnet_test_subject_01.pt").is_file())


if __name__ == "__main__":
    unittest.main()
