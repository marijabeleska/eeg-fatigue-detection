"""Build the self-contained data/code archive used by the Colab LOSO notebook."""

from __future__ import annotations

import argparse
import json
import os
import tarfile
from io import BytesIO
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SUBJECTS = [f"{number:02d}" for number in range(1, 31)]
SCRIPT_NAMES = (
    "evaluation_protocol.py",
    "extract_labram_embeddings.py",
    "benchmark_labram_embeddings.py",
    "compare_loso_models.py",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=REPOSITORY_ROOT / "data" / "labram_processed",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            REPOSITORY_ROOT
            / "artifacts"
            / "colab_upload"
            / "labram_frozen_loso_bundle.tar"
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite: {args.output}")

    data_files: list[tuple[Path, str]] = []
    for subject in DEFAULT_SUBJECTS:
        path = (
            args.data_root
            / f"participant_{subject}"
            / "eeg_windows_4ch_5s_200hz_uv.npz"
        )
        if not path.is_file():
            raise FileNotFoundError(path)
        archive_name = (
            f"data/labram_processed/participant_{subject}/"
            "eeg_windows_4ch_5s_200hz_uv.npz"
        )
        data_files.append((path, archive_name))

    code_files: list[tuple[Path, str]] = []
    scripts_dir = REPOSITORY_ROOT / "ml-service" / "scripts"
    for name in SCRIPT_NAMES:
        path = scripts_dir / name
        if not path.is_file():
            raise FileNotFoundError(path)
        code_files.append((path, f"ml-service/scripts/{name}"))
    notebook = (
        REPOSITORY_ROOT
        / "ml-service"
        / "notebooks"
        / "LaBraM_Frozen_LOSO_Colab.ipynb"
    )
    if not notebook.is_file():
        raise FileNotFoundError(notebook)
    code_files.append((notebook, f"ml-service/notebooks/{notebook.name}"))

    manifest = {
        "purpose": "Frozen LaBraM LOSO benchmark for MPD-DF",
        "subjects": DEFAULT_SUBJECTS,
        "data_files": len(data_files),
        "scripts": list(SCRIPT_NAMES),
        "notebook": notebook.name,
    }
    manifest_bytes = json.dumps(manifest, indent=2).encode("utf-8")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".part")
    if temporary.exists():
        temporary.unlink()
    try:
        with tarfile.open(temporary, mode="w") as archive:
            for path, archive_name in data_files + code_files:
                print(f"Adding {archive_name}", flush=True)
                archive.add(path, arcname=archive_name, recursive=False)
            info = tarfile.TarInfo("bundle_manifest.json")
            info.size = len(manifest_bytes)
            archive.addfile(info, BytesIO(manifest_bytes))
        os.replace(temporary, args.output)
    finally:
        if temporary.exists():
            temporary.unlink()
    print(
        f"Created {args.output} ({args.output.stat().st_size / 1_000_000:.1f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
