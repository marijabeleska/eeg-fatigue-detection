from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
RUNNER = SCRIPTS_DIR / "benchmark_eegnet_figshare_loso.py"
PROTOCOL = "figshare-driving-loso-5validation-threshold-v1"
TEMP_PARENT = Path(__file__).resolve().parents[2] / "tmp"


class EEGNetFigshareLosoSmokeTest(unittest.TestCase):
    def test_one_fold_end_to_end(self) -> None:
        rng = np.random.default_rng(7)
        TEMP_PARENT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TEMP_PARENT) as temporary:
            root = Path(temporary)
            data_root = root / "data"
            session_number = 0
            for subject_number in range(1, 28):
                subject = f"{subject_number:02d}"
                n_sessions = 3 if subject_number <= 8 else 2
                subject_dir = data_root / f"subject_{subject}"
                subject_dir.mkdir(parents=True)
                for _ in range(n_sessions):
                    session_number += 1
                    session = f"s{subject}_session_{session_number:02d}"
                    labels = np.asarray([0, 1], dtype=np.int8)
                    windows = rng.normal(size=(2, 4, 640)).astype(np.float32)
                    np.savez_compressed(
                        subject_dir / f"{session}.npz",
                        X=windows,
                        y=labels,
                        quality_flags=np.zeros(2, dtype=np.uint8),
                        start_seconds=np.asarray([0, 5], dtype=np.float32),
                        deviation_onsets=np.asarray([5, 10], dtype=np.float32),
                        local_rt=np.asarray([0.5, 2.5], dtype=np.float32),
                        global_rt=np.asarray([0.5, 2.5], dtype=np.float32),
                        alert_rt=np.asarray([0.5, 0.5], dtype=np.float32),
                        channels=np.asarray(["C3", "C4", "O1", "O2"]),
                        sampling_rate=np.asarray(128, dtype=np.float32),
                        window_seconds=np.asarray(5, dtype=np.float32),
                        subject_id=np.asarray(subject),
                        session_id=np.asarray(session),
                        profile=np.asarray("eegnet"),
                        unit=np.asarray("V"),
                    )
            self.assertEqual(session_number, 62)

            split_path = root / "loso_splits.csv"
            subjects = [f"{number:02d}" for number in range(1, 28)]
            with split_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=(
                        "protocol_version",
                        "test_subject",
                        "validation_subjects",
                        "training_subjects",
                        "n_training_subjects",
                        "n_validation_subjects",
                    ),
                )
                writer.writeheader()
                for index, test_subject in enumerate(subjects):
                    remaining = [item for item in subjects if item != test_subject]
                    validation = remaining[:5]
                    training = remaining[5:]
                    writer.writerow(
                        {
                            "protocol_version": PROTOCOL,
                            "test_subject": test_subject,
                            "validation_subjects": ";".join(validation),
                            "training_subjects": ";".join(training),
                            "n_training_subjects": 21,
                            "n_validation_subjects": 5,
                        }
                    )

            output_root = root / "results"
            command = [
                sys.executable,
                str(RUNNER),
                "--data-root",
                str(data_root),
                "--split-file",
                str(split_path),
                "--output-root",
                str(output_root),
                "--configurations",
                "O1",
                "--test-subjects",
                "01",
                "--epochs",
                "1",
                "--patience",
                "1",
                "--batch-size",
                "8",
                "--num-workers",
                "0",
                "--bootstrap-resamples",
                "10",
                "--device",
                "cpu",
                "--seed",
                "42",
            ]
            subprocess.run(command, check=True, capture_output=True, text=True)
            run_dir = output_root / "seed_42" / "O1"
            self.assertTrue((run_dir / "loso_fold_metrics.csv").is_file())
            self.assertTrue(
                (run_dir / "predictions" / "test_subject_01.csv").is_file()
            )
            self.assertTrue(
                (run_dir / "models" / "eegnet_test_subject_01.pt").is_file()
            )


if __name__ == "__main__":
    unittest.main()
