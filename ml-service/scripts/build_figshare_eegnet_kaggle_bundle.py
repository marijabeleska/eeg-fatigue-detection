"""Build the self-contained Figshare EEGNet Kaggle input bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from io import BytesIO
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_NAMES = (
    "evaluation_protocol.py",
    "train_eegnet.py",
    "benchmark_eegnet_fair_loso.py",
    "benchmark_eegnet_figshare_loso.py",
    "aggregate_figshare_eegnet_seeds.py",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=REPOSITORY_ROOT / "data" / "figshare_driving" / "eegnet_processed",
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
            / "figshare_eegnet_loso_2seeds_kaggle_bundle.tar"
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def add_bytes(archive: tarfile.TarFile, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(payload)
    archive.addfile(info, BytesIO(payload))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for block in iter(lambda: input_file.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite: {args.output}")
    data_files = sorted(args.data_root.glob("subject_*/*.npz"))
    if len(data_files) != 62:
        raise ValueError(f"Expected 62 session NPZ files, found {len(data_files)}")
    subject_dirs = {path.parent.name for path in data_files}
    if len(subject_dirs) != 27:
        raise ValueError(f"Expected 27 subject directories, found {len(subject_dirs)}")
    if not args.split_file.is_file():
        raise FileNotFoundError(args.split_file)
    script_files = [
        REPOSITORY_ROOT / "ml-service" / "scripts" / name for name in SCRIPT_NAMES
    ]
    missing = [str(path) for path in script_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing scripts: {missing}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.output, "w") as archive:
        for path in data_files:
            relative = path.relative_to(args.data_root)
            archive.add(
                path,
                arcname=f"data/figshare_driving/eegnet_processed/{relative.as_posix()}",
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
                "results/figshare_driving_loso_5val_27subjects/loso_splits.csv"
            ),
            recursive=False,
        )
        metadata = {
            "purpose": "Figshare driving EEGNet 27-fold LOSO, seeds 42 and 123",
            "protocol_version": "figshare-driving-loso-5validation-threshold-v1",
            "subjects": 27,
            "sessions": 62,
            "windows": 8582,
            "configurations": ["O1", "O1-O2", "C3-C4-O1-O2"],
            "seeds": [42, 123],
        }
        add_bytes(
            archive,
            "bundle_metadata.json",
            json.dumps(metadata, indent=2).encode("utf-8"),
        )
    print(
        f"Saved bundle: {args.output} ({args.output.stat().st_size / 1_000_000:.1f} MB)"
    )
    print(f"SHA-256: {sha256(args.output).upper()}")


if __name__ == "__main__":
    main()
