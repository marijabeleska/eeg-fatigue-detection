"""Build a model-specific Kaggle bundle from verified MPD-DF 16-channel data."""

from __future__ import annotations

import argparse
import json
import tarfile
from io import BytesIO
from pathlib import Path

from verify_mpd_16ch_preprocessing import load_and_validate


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SUBJECTS = tuple(f"{number:02d}" for number in range(1, 51))
MODEL_SETTINGS = {
    "eegnet": {
        "data_root": REPOSITORY_ROOT / "data" / "processed",
        "filename": "eeg_windows_16ch_5s.npz",
        "archive_root": "data/processed",
        "scripts": (
            "mpd_montages.py",
            "evaluation_protocol.py",
            "train_eegnet.py",
            "benchmark_eegnet_fair_loso.py",
        ),
    },
    "labram": {
        "data_root": REPOSITORY_ROOT / "data" / "labram_processed",
        "filename": "eeg_windows_16ch_5s_200hz_uv.npz",
        "archive_root": "data/labram_processed",
        "scripts": (
            "mpd_montages.py",
            "evaluation_protocol.py",
            "benchmark_labram_finetune_grouped_cv.py",
            "benchmark_labram_finetune_loso.py",
        ),
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(MODEL_SETTINGS), required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--split-file",
        type=Path,
        default=(
            REPOSITORY_ROOT
            / "results"
            / "fair_loso_5val_50subjects"
            / "loso_splits.csv"
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def add_bytes(archive: tarfile.TarFile, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(payload)
    archive.addfile(info, BytesIO(payload))


def main() -> None:
    args = parse_args()
    settings = MODEL_SETTINGS[args.model]
    data_root = args.data_root or settings["data_root"]
    output = args.output or (
        REPOSITORY_ROOT
        / "artifacts"
        / "kaggle"
        / f"mpd_16ch_{args.model}_loso_kaggle_bundle.tar"
    )
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; use --overwrite: {output}")
    if not args.split_file.is_file():
        raise FileNotFoundError(args.split_file)

    files: list[tuple[Path, str]] = []
    filename = str(settings["filename"])
    archive_root = str(settings["archive_root"])
    for subject in SUBJECTS:
        path = data_root / f"participant_{subject}" / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        load_and_validate(path, subject, args.model)
        files.append(
            (
                path,
                f"{archive_root}/participant_{subject}/{filename}",
            )
        )

    script_paths = [
        REPOSITORY_ROOT / "ml-service" / "scripts" / str(name)
        for name in settings["scripts"]
    ]
    for path in script_paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, "w") as archive:
        for path, archive_name in files:
            archive.add(path, arcname=archive_name, recursive=False)
        for path in script_paths:
            archive.add(
                path,
                arcname=f"ml-service/scripts/{path.name}",
                recursive=False,
            )
        archive.add(
            args.split_file,
            arcname="results/fair_loso_5val_50subjects/loso_splits.csv",
            recursive=False,
        )
        metadata = {
            "purpose": f"MPD-DF 16-channel {args.model} LOSO benchmark",
            "configuration": "MPD-16CH",
            "subjects": list(SUBJECTS),
            "protocol_version": "mpd-df-loso-5validation-threshold-v2",
            "training_subjects_per_fold": 44,
            "validation_subjects_per_fold": 5,
            "test_subjects_per_fold": 1,
            "seeds": [42, 123, 2026],
        }
        add_bytes(
            archive,
            "bundle_metadata.json",
            json.dumps(metadata, indent=2).encode("utf-8"),
        )
    print(
        f"Saved {args.model} 16-channel bundle: {output} "
        f"({output.stat().st_size / 1_000_000_000:.2f} GB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
