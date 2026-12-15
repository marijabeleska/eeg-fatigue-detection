"""Build the self-contained Kaggle bundle for the cross-dataset pilot."""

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
    "benchmark_eegnet_cross_dataset.py",
    "benchmark_labram_finetune_grouped_cv.py",
    "benchmark_labram_cross_dataset.py",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            REPOSITORY_ROOT
            / "artifacts"
            / "kaggle"
            / "cross_dataset_pilot_4ch_seed42_kaggle_bundle.tar"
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
    return digest.hexdigest().upper()


def add_tree_files(
    archive: tarfile.TarFile,
    paths: list[Path],
    root: Path,
    archive_root: str,
) -> None:
    for path in paths:
        relative = path.relative_to(root).as_posix()
        archive.add(path, arcname=f"{archive_root}/{relative}", recursive=False)


def main() -> None:
    args = parse_args()
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite: {args.output}")

    mpd_eegnet_root = REPOSITORY_ROOT / "data" / "processed"
    mpd_labram_root = REPOSITORY_ROOT / "data" / "labram_processed"
    fig_eegnet_root = REPOSITORY_ROOT / "data" / "figshare_driving" / "eegnet_processed"
    fig_labram_root = REPOSITORY_ROOT / "data" / "figshare_driving" / "labram_processed"
    mpd_eegnet = sorted(mpd_eegnet_root.glob("participant_*/eeg_windows_4ch_5s.npz"))
    mpd_labram = sorted(
        mpd_labram_root.glob("participant_*/eeg_windows_4ch_5s_200hz_uv.npz")
    )
    fig_eegnet = sorted(fig_eegnet_root.glob("subject_*/*.npz"))
    fig_labram = sorted(fig_labram_root.glob("subject_*/*.npz"))
    observed = tuple(map(len, (mpd_eegnet, mpd_labram, fig_eegnet, fig_labram)))
    if observed != (50, 50, 62, 62):
        raise ValueError(
            "Expected MPD EEGNet/LaBraM and Figshare EEGNet/LaBraM file counts "
            f"(50, 50, 62, 62), found {observed}"
        )

    split_file = (
        REPOSITORY_ROOT
        / "ml-service"
        / "protocols"
        / "cross_dataset_source_splits.csv"
    )
    cohort_file = (
        REPOSITORY_ROOT
        / "ml-service"
        / "protocols"
        / "two_class_evaluation_subjects.csv"
    )
    script_files = [
        REPOSITORY_ROOT / "ml-service" / "scripts" / name for name in SCRIPT_NAMES
    ]
    missing = [
        str(path)
        for path in [split_file, cohort_file, *script_files]
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(f"Missing bundle inputs: {missing}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.output, "w") as archive:
        add_tree_files(archive, mpd_eegnet, mpd_eegnet_root, "data/processed")
        add_tree_files(archive, mpd_labram, mpd_labram_root, "data/labram_processed")
        add_tree_files(
            archive,
            fig_eegnet,
            fig_eegnet_root,
            "data/figshare_driving/eegnet_processed",
        )
        add_tree_files(
            archive,
            fig_labram,
            fig_labram_root,
            "data/figshare_driving/labram_processed",
        )
        for path in script_files:
            archive.add(
                path,
                arcname=f"ml-service/scripts/{path.name}",
                recursive=False,
            )
        archive.add(
            split_file,
            arcname="ml-service/protocols/cross_dataset_source_splits.csv",
            recursive=False,
        )
        archive.add(
            cohort_file,
            arcname="ml-service/protocols/two_class_evaluation_subjects.csv",
            recursive=False,
        )
        metadata = {
            "purpose": "Bidirectional zero-shot cross-dataset pilot",
            "protocol_version": "mpd-figshare-zero-shot-source-5validation-v1",
            "models": ["EEGNet-8,2", "LaBraM-base full fine-tuning"],
            "directions": ["mpd-df-to-figshare-driving", "figshare-driving-to-mpd-df"],
            "configuration": "C3-C4-O1-O2",
            "seed": 42,
            "source_splits": {
                "mpd-df": "45 training + 5 validation subjects",
                "figshare-driving": "22 training + 5 validation subjects",
            },
            "target_rule": "target data never used for training, normalization, early stopping, or threshold selection",
            "evaluation_rule": "all primary metrics use the fixed target-subject cohort with both classes",
        }
        add_bytes(
            archive,
            "bundle_metadata.json",
            json.dumps(metadata, indent=2).encode("utf-8"),
        )
    print(
        f"Saved pilot bundle: {args.output} "
        f"({args.output.stat().st_size / 1_000_000:.1f} MB)"
    )
    print(f"SHA-256: {sha256(args.output)}")


if __name__ == "__main__":
    main()
