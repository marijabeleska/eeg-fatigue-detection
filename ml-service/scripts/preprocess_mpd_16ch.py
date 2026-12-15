"""Audit and preprocess all MPD-DF subjects with the fixed 16-channel montage."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import mne
import numpy as np

from mpd_montages import MPD_EDF_32_CHANNELS, MPD_EXPANDED_16_CHANNELS


SCRIPT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_SUBJECTS = tuple(f"{number:02d}" for number in range(1, 51))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", nargs="+", default=list(DEFAULT_SUBJECTS))
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("eegnet", "labram"),
        default=["eegnet", "labram"],
        help="Preprocess one or both model-specific signal representations.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate valid existing 16-channel outputs.",
    )
    return parser.parse_args()


def raw_paths(subject: str) -> tuple[Path, Path]:
    directory = REPOSITORY_ROOT / "data" / "raw" / f"participant_{subject}"
    return (
        directory / f"MPDDF_raw_{subject}_EEG.edf",
        directory / f"MPDDF_raw_{subject}_Annotation.txt",
    )


def output_path(subject: str, model: str) -> Path:
    if model == "eegnet":
        return (
            REPOSITORY_ROOT
            / "data"
            / "processed"
            / f"participant_{subject}"
            / "eeg_windows_16ch_5s.npz"
        )
    return (
        REPOSITORY_ROOT
        / "data"
        / "labram_processed"
        / f"participant_{subject}"
        / "eeg_windows_16ch_5s_200hz_uv.npz"
    )


def valid_output(path: Path, subject: str, model: str) -> bool:
    metadata_path = path.with_name(f"{path.stem}_metadata.csv")
    if not path.is_file() or not metadata_path.is_file():
        return False
    expected_samples = 640 if model == "eegnet" else 1000
    expected_rate = 128.0 if model == "eegnet" else 200.0
    try:
        with np.load(path, allow_pickle=False) as data:
            required = {
                "X",
                "y",
                "raw_labels",
                "start_seconds",
                "quality_flags",
                "channels",
                "sampling_rate",
                "subject_id",
            }
            if not required.issubset(data.files):
                return False
            windows = data["X"]
            labels = data["y"]
            return bool(
                windows.ndim == 3
                and windows.shape[0] == labels.size
                and windows.shape[1:] == (16, expected_samples)
                and [str(value) for value in data["channels"]]
                == list(MPD_EXPANDED_16_CHANNELS)
                and np.isclose(float(data["sampling_rate"]), expected_rate)
                and str(data["subject_id"]) == subject
                and np.isfinite(windows).all()
            )
    except (OSError, ValueError, KeyError):
        return False


def audit_raw_inputs(subjects: list[str]) -> None:
    for position, subject in enumerate(subjects, start=1):
        eeg_path, annotation_path = raw_paths(subject)
        if not eeg_path.is_file():
            raise FileNotFoundError(eeg_path)
        if not annotation_path.is_file():
            raise FileNotFoundError(annotation_path)
        raw = mne.io.read_raw_edf(eeg_path, preload=False, verbose="ERROR")
        channels = tuple(raw.ch_names)
        if channels != MPD_EDF_32_CHANNELS:
            raise ValueError(
                f"Participant {subject} has an unexpected EDF layout: {channels}"
            )
        if not np.isclose(float(raw.info["sfreq"]), 500.0):
            raise ValueError(
                f"Participant {subject} has sampling rate {raw.info['sfreq']} Hz"
            )
        raw.close()
        print(
            f"[{position:02d}/{len(subjects)}] raw participant {subject}: "
            "32 channels, 500 Hz, annotation present",
            flush=True,
        )


def command_for(subject: str, model: str, overwrite: bool) -> list[str]:
    if model == "eegnet":
        return [
            sys.executable,
            str(SCRIPT_DIR / "preprocess_subject.py"),
            "--subject",
            subject,
            "--channels",
            *MPD_EXPANDED_16_CHANNELS,
        ]
    command = [
        sys.executable,
        str(SCRIPT_DIR / "preprocess_labram_subject.py"),
        "--subject",
        subject,
        "--channels",
        *MPD_EXPANDED_16_CHANNELS,
    ]
    if overwrite:
        command.append("--overwrite")
    return command


def main() -> None:
    args = parse_args()
    subjects = [str(subject).zfill(2) for subject in args.subjects]
    unknown = sorted(set(subjects) - set(DEFAULT_SUBJECTS))
    if unknown:
        raise ValueError(f"MPD-DF subject IDs must be 01-50: {unknown}")
    if len(subjects) != len(set(subjects)):
        raise ValueError("Duplicate subject IDs were requested")

    print("Step 1/3: auditing raw MPD-DF inputs", flush=True)
    audit_raw_inputs(subjects)
    print(
        "16-channel montage: " + ", ".join(MPD_EXPANDED_16_CHANNELS),
        flush=True,
    )

    print("Step 2/3: model-specific preprocessing", flush=True)
    started = time.perf_counter()
    total = len(subjects) * len(args.models)
    completed = 0
    for model in args.models:
        for subject in subjects:
            completed += 1
            path = output_path(subject, model)
            if not args.overwrite and valid_output(path, subject, model):
                print(
                    f"[{completed:03d}/{total}] {model} participant {subject}: "
                    "valid output exists; skipping",
                    flush=True,
                )
                continue
            print(
                f"[{completed:03d}/{total}] {model} participant {subject}: processing",
                flush=True,
            )
            subprocess.run(
                command_for(subject, model, args.overwrite),
                check=True,
                cwd=REPOSITORY_ROOT,
            )
            if not valid_output(path, subject, model):
                raise RuntimeError(f"Generated output failed validation: {path}")

    print("Step 3/3: cross-representation verification", flush=True)
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT_DIR / "verify_mpd_16ch_preprocessing.py"),
            "--subjects",
            *subjects,
            "--require-models",
            *args.models,
        ],
        check=True,
        cwd=REPOSITORY_ROOT,
    )
    elapsed = (time.perf_counter() - started) / 60.0
    print(
        f"MPD-DF 16-channel preprocessing complete in {elapsed:.1f} minutes.",
        flush=True,
    )


if __name__ == "__main__":
    main()
