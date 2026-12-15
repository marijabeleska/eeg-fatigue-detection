"""Build the Figshare LaBraM data/code TAR for Kaggle."""

from __future__ import annotations

import argparse
import json
import tarfile
from io import BytesIO
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_NAMES = (
    "evaluation_protocol.py",
    "benchmark_labram_finetune_grouped_cv.py",
    "benchmark_labram_figshare_loso.py",
    "aggregate_figshare_labram_seeds.py",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=(
            REPOSITORY_ROOT
            / "data"
            / "figshare_driving"
            / "labram_processed"
        ),
    )
    parser.add_argument(
        "--split-file",
        type=Path,
        default=(
            REPOSITORY_ROOT
            / "results"
            / "figshare_driving_loso_5val_27subjects"
            / "loso_splits.csv"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            REPOSITORY_ROOT
            / "artifacts"
            / "kaggle"
            / "figshare_labram_loso_2seeds_kaggle_bundle.tar"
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
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite: {args.output}")
    if not args.split_file.is_file():
        raise FileNotFoundError(args.split_file)

    data_files = sorted(args.data_root.glob("subject_*/*.npz"))
    if len(data_files) != 62:
        raise ValueError(f"Expected 62 session NPZ files, found {len(data_files)}")
    subjects = sorted(path.parent.name.removeprefix("subject_") for path in data_files)
    unique_subjects = sorted(set(subjects))
    if len(unique_subjects) != 27:
        raise ValueError(f"Expected 27 subjects, found {len(unique_subjects)}")

    script_files = [
        REPOSITORY_ROOT / "ml-service" / "scripts" / name
        for name in SCRIPT_NAMES
    ]
    missing_scripts = [str(path) for path in script_files if not path.is_file()]
    if missing_scripts:
        raise FileNotFoundError(f"Missing scripts: {missing_scripts}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.output, "w") as archive:
        for path in data_files:
            archive.add(
                path,
                arcname=(
                    "data/figshare_driving/labram_processed/"
                    f"{path.parent.name}/{path.name}"
                ),
                recursive=False,
            )
        for path in script_files:
            archive.add(
                path,
                arcname=f"ml-service/scripts/{path.name}",
                recursive=False,
            )
        archive.add(
            args.split_file,
            arcname=(
                "results/figshare_driving_loso_5val_27subjects/"
                "loso_splits.csv"
            ),
            recursive=False,
        )
        metadata = {
            "purpose": "LaBraM fine-tuning on Figshare driving LOSO",
            "sessions": 62,
            "subjects": unique_subjects,
            "windows": 8582,
            "protocol_version": "figshare-driving-loso-5validation-threshold-v1",
            "seeds": [42, 123],
            "configurations": ["O1", "O1-O2", "C3-C4-O1-O2"],
            "checkpoint": "Pinned official LaBraM repository checkpoint",
        }
        add_bytes(
            archive,
            "bundle_metadata.json",
            json.dumps(metadata, indent=2).encode("utf-8"),
        )
    print(
        f"Saved {len(data_files)} sessions from {len(unique_subjects)} subjects "
        f"to {args.output} ({args.output.stat().st_size / 1_000_000:.1f} MB)"
    )


if __name__ == "__main__":
    main()
