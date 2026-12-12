"""Build the self-contained data/code TAR used by the Kaggle fine-tuning notebook."""

from __future__ import annotations

import argparse
import json
import tarfile
from io import BytesIO
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SUBJECTS = [f"{number:02d}" for number in range(1, 51)]
SCRIPT_NAMES = (
    "evaluation_protocol.py",
    "benchmark_labram_finetune_grouped_cv.py",
    "benchmark_labram_finetune_loso.py",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=REPOSITORY_ROOT / "data" / "labram_processed",
    )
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
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            REPOSITORY_ROOT
            / "artifacts"
            / "kaggle"
            / "labram_finetune_loso_kaggle_bundle.tar"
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

    data_files: list[tuple[Path, str]] = []
    for subject in SUBJECTS:
        path = (
            args.data_root
            / f"participant_{subject}"
            / "eeg_windows_4ch_5s_200hz_uv.npz"
        )
        if not path.is_file():
            raise FileNotFoundError(path)
        data_files.append(
            (
                path,
                f"data/labram_processed/participant_{subject}/{path.name}",
            )
        )

    script_files = [
        REPOSITORY_ROOT / "ml-service" / "scripts" / name
        for name in SCRIPT_NAMES
    ]
    missing_scripts = [str(path) for path in script_files if not path.is_file()]
    if missing_scripts:
        raise FileNotFoundError(f"Missing scripts: {missing_scripts}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.output, "w") as archive:
        for path, archive_name in data_files:
            archive.add(path, arcname=archive_name, recursive=False)
        for path in script_files:
            archive.add(
                path,
                arcname=f"ml-service/scripts/{path.name}",
                recursive=False,
            )
        archive.add(
            args.split_file,
            arcname=(
                "results/fair_loso_5val_50subjects/"
                "loso_splits.csv"
            ),
            recursive=False,
        )
        metadata = {
            "purpose": "LaBraM full fine-tuning LOSO pilot for MPD-DF",
            "subjects": SUBJECTS,
            "protocol_version": "mpd-df-loso-5validation-threshold-v2",
            "checkpoint": "Cloned from the pinned official LaBraM repository",
        }
        add_bytes(
            archive,
            "bundle_metadata.json",
            json.dumps(metadata, indent=2).encode("utf-8"),
        )
    print(
        f"Saved {len(data_files)} subjects to {args.output} "
        f"({args.output.stat().st_size / 1_000_000:.1f} MB)"
    )


if __name__ == "__main__":
    main()
