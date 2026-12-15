"""Verify MPD-DF 16-channel outputs before any GPU training is started."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from mpd_montages import MPD_EXPANDED_16_CHANNELS


SCRIPT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_SUBJECTS = tuple(f"{number:02d}" for number in range(1, 51))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", nargs="+", default=list(DEFAULT_SUBJECTS))
    parser.add_argument(
        "--require-models",
        nargs="+",
        choices=("eegnet", "labram"),
        default=["eegnet", "labram"],
    )
    return parser.parse_args()


def path_for(subject: str, model: str) -> Path:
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


def load_and_validate(path: Path, subject: str, model: str) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    metadata_path = path.with_name(f"{path.stem}_metadata.csv")
    if not metadata_path.is_file():
        raise FileNotFoundError(metadata_path)
    expected_rate = 128.0 if model == "eegnet" else 200.0
    expected_samples = 640 if model == "eegnet" else 1000
    with np.load(path, allow_pickle=False) as source:
        data = {name: source[name] for name in source.files}
    required = {
        "X",
        "y",
        "raw_labels",
        "start_seconds",
        "quality_flags",
        "channels",
        "sampling_rate",
        "window_seconds",
        "subject_id",
    }
    missing = sorted(required - set(data))
    if missing:
        raise ValueError(f"{path} is missing arrays: {missing}")
    windows = data["X"]
    labels = data["y"]
    if windows.shape != (labels.size, 16, expected_samples):
        raise ValueError(f"Unexpected {model} shape for {subject}: {windows.shape}")
    if [str(value) for value in data["channels"]] != list(
        MPD_EXPANDED_16_CHANNELS
    ):
        raise ValueError(f"Unexpected channel order in {path}")
    if not np.isclose(float(data["sampling_rate"]), expected_rate):
        raise ValueError(f"Unexpected sampling rate in {path}")
    if not np.isclose(float(data["window_seconds"]), 5.0):
        raise ValueError(f"Unexpected window length in {path}")
    if str(data["subject_id"]) != subject:
        raise ValueError(f"Subject ID mismatch in {path}")
    if not np.isfinite(windows).all():
        raise ValueError(f"NaN or infinite EEG values in {path}")
    if not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError(f"Non-binary labels in {path}")
    return data


def main() -> None:
    args = parse_args()
    subjects = [str(subject).zfill(2) for subject in args.subjects]
    total_windows = 0
    total_alert = 0
    total_fatigue = 0
    for subject in subjects:
        representations = {
            model: load_and_validate(path_for(subject, model), subject, model)
            for model in args.require_models
        }
        reference = next(iter(representations.values()))
        for model, data in representations.items():
            for field in ("y", "raw_labels", "start_seconds"):
                if not np.array_equal(data[field], reference[field]):
                    raise ValueError(
                        f"{field} differs between representations for subject {subject} "
                        f"({model})"
                    )
        labels = reference["y"]
        total_windows += int(labels.size)
        total_fatigue += int(labels.sum())
        total_alert += int(labels.size - labels.sum())
        counts = np.bincount(labels.astype(int), minlength=2)
        print(
            f"participant {subject}: windows={labels.size}, "
            f"alert={counts[0]}, fatigue={counts[1]}",
            flush=True,
        )
    print(
        f"VERIFIED: subjects={len(subjects)}, windows={total_windows}, "
        f"alert={total_alert}, fatigue={total_fatigue}, "
        f"channels={len(MPD_EXPANDED_16_CHANNELS)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
