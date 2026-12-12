"""Audit MPD-DF EDF headers and channel layouts without preloading recordings."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import mne


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--subjects",
        nargs="+",
        default=[f"{number:02d}" for number in range(1, 51)],
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPOSITORY_ROOT / "artifacts" / "edf_channel_inventory_50subjects.csv",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records: list[dict[str, object]] = []
    channel_layouts: list[tuple[str, ...]] = []

    for subject in args.subjects:
        path = (
            REPOSITORY_ROOT
            / "data"
            / "raw"
            / f"participant_{subject}"
            / f"MPDDF_raw_{subject}_EEG.edf"
        )
        if not path.is_file():
            raise FileNotFoundError(f"EDF file not found: {path}")

        raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
        channels = tuple(raw.ch_names)
        types = tuple(raw.get_channel_types())
        channel_layouts.append(channels)
        records.append(
            {
                "subject_id": subject,
                "n_channels": len(channels),
                "sampling_rate_hz": float(raw.info["sfreq"]),
                "duration_minutes": round(raw.n_times / float(raw.info["sfreq"]) / 60, 3),
                "all_channels_inferred_eeg": all(kind == "eeg" for kind in types),
                "channel_names": ";".join(channels),
            }
        )
        print(
            f"{subject}: {len(channels)} channels, {raw.info['sfreq']:g} Hz, "
            f"{records[-1]['duration_minutes']} min",
            flush=True,
        )
        raw.close()

    reference_layout = channel_layouts[0]
    common_channels = tuple(
        channel for channel in reference_layout if all(channel in layout for layout in channel_layouts)
    )
    union_channels = set().union(*(set(layout) for layout in channel_layouts))
    for record, layout in zip(records, channel_layouts):
        record["matches_reference_layout"] = layout == reference_layout

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)

    print(f"Subjects audited: {len(records)}")
    print(f"Unique ordered channel layouts: {len(set(channel_layouts))}")
    print(f"Common channels ({len(common_channels)}): {', '.join(common_channels)}")
    print(f"Union channels: {len(union_channels)}")
    print(f"Sampling rates: {sorted({record['sampling_rate_hz'] for record in records})}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
