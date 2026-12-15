"""Audit reaction-time labels for all Figshare driving sessions.

This command reads the original archive session by session and writes compact
session- and subject-level CSV inventories. It does not filter or save EEG data.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

import mne
import numpy as np

from preprocess_figshare_driving import (
    DEFAULT_ARCHIVE,
    REPOSITORY_ROOT,
    SHARED_CHANNELS,
    assign_reaction_time_labels,
    atomic_write_csv,
    parse_trials,
    select_window_trials,
    session_identity,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPOSITORY_ROOT / "artifacts" / "figshare_driving_qc",
    )
    parser.add_argument(
        "--temporary-root", type=Path, default=REPOSITORY_ROOT / "tmp"
    )
    parser.add_argument("--window-seconds", type=float, default=5.0)
    parser.add_argument("--global-rt-seconds", type=float, default=90.0)
    parser.add_argument("--minimum-global-trials", type=int, default=2)
    parser.add_argument("--alert-percentile", type=float, default=5.0)
    parser.add_argument("--alert-multiplier", type=float, default=1.5)
    parser.add_argument("--fatigue-multiplier", type=float, default=2.5)
    return parser.parse_args()


def audit_session(
    archive: zipfile.ZipFile,
    entry: zipfile.ZipInfo,
    temporary_root: Path,
    args: argparse.Namespace,
) -> dict[str, object]:
    subject, session = session_identity(entry.filename)
    temporary_set = temporary_root / Path(entry.filename).name
    with archive.open(entry) as source, temporary_set.open("wb") as target:
        shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
    try:
        raw = mne.io.read_raw_eeglab(temporary_set, preload=False, verbose="ERROR")
        missing = sorted(set(SHARED_CHANNELS) - set(raw.ch_names))
        trials, event_qc = parse_trials(
            raw.annotations.description, raw.annotations.onset
        )
        labeled = assign_reaction_time_labels(
            trials,
            global_rt_seconds=args.global_rt_seconds,
            minimum_global_trials=args.minimum_global_trials,
            alert_percentile=args.alert_percentile,
            alert_multiplier=args.alert_multiplier,
            fatigue_multiplier=args.fatigue_multiplier,
        )
        selected, exclusions = select_window_trials(
            labeled,
            window_seconds=args.window_seconds,
            recording_duration=raw.times[-1],
        )
        local_rts = np.asarray([trial.local_rt for trial in trials])
        selected_alert = sum(trial.label == 0 for trial in selected)
        selected_fatigue = sum(trial.label == 1 for trial in selected)
        return {
            "subject_id": subject,
            "session_id": session,
            "status": "ok",
            "source_size_bytes": entry.file_size,
            "sampling_rate": float(raw.info["sfreq"]),
            "duration_seconds": f"{float(raw.times[-1]):.6f}",
            "n_channels": len(raw.ch_names),
            "missing_shared_channels": ";".join(missing),
            "n_events": len(raw.annotations),
            "complete_trials": len(trials),
            "event_qc_issues": sum(
                count
                for name, count in event_qc.items()
                if name != "complete_trials"
            ),
            "alert_rt_seconds": (
                f"{labeled[0].alert_rt:.6f}" if labeled else ""
            ),
            "local_rt_min": f"{float(np.min(local_rts)):.6f}",
            "local_rt_median": f"{float(np.median(local_rts)):.6f}",
            "local_rt_max": f"{float(np.max(local_rts)):.6f}",
            "labeled_alert": sum(trial.label == 0 for trial in labeled),
            "labeled_fatigue": sum(trial.label == 1 for trial in labeled),
            "transition_excluded": sum(
                trial.label_status == "transition_excluded" for trial in labeled
            ),
            "insufficient_global_history": sum(
                trial.label_status == "insufficient_global_rt_history"
                for trial in labeled
            ),
            "overlap_excluded": sum(
                reason == "window_overlaps_previous_response"
                for reason in exclusions.values()
            ),
            "usable_alert_windows": selected_alert,
            "usable_fatigue_windows": selected_fatigue,
            "usable_total_windows": len(selected),
            "minimum_class_windows": min(selected_alert, selected_fatigue),
            "error": "",
        }
    finally:
        temporary_set.unlink(missing_ok=True)


def subject_rows(session_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in session_rows:
        if row["status"] == "ok":
            grouped[str(row["subject_id"])].append(row)
    rows: list[dict[str, object]] = []
    for subject, sessions in sorted(grouped.items()):
        best = max(
            sessions,
            key=lambda row: (
                int(row["minimum_class_windows"]),
                int(row["usable_total_windows"]),
                str(row["session_id"]),
            ),
        )
        total_alert = sum(int(row["usable_alert_windows"]) for row in sessions)
        total_fatigue = sum(int(row["usable_fatigue_windows"]) for row in sessions)
        rows.append(
            {
                "subject_id": subject,
                "n_sessions": len(sessions),
                "all_sessions_alert": total_alert,
                "all_sessions_fatigue": total_fatigue,
                "all_sessions_total": total_alert + total_fatigue,
                "all_sessions_minimum_class": min(total_alert, total_fatigue),
                "all_sessions_at_least_50_each": int(
                    min(total_alert, total_fatigue) >= 50
                ),
                "best_balanced_session": best["session_id"],
                "best_session_alert": best["usable_alert_windows"],
                "best_session_fatigue": best["usable_fatigue_windows"],
                "best_session_minimum_class": best["minimum_class_windows"],
                "best_session_at_least_50_each": int(
                    int(best["minimum_class_windows"]) >= 50
                ),
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    if not args.archive.is_file():
        raise FileNotFoundError(f"Archive not found: {args.archive}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    args.temporary_root.mkdir(parents=True, exist_ok=True)
    session_rows: list[dict[str, object]] = []

    with zipfile.ZipFile(args.archive) as archive:
        entries = sorted(
            (
                entry
                for entry in archive.infolist()
                if entry.filename.lower().endswith(".set")
            ),
            key=lambda entry: session_identity(entry.filename),
        )
        if len(entries) != 62:
            raise ValueError(f"Expected 62 sessions, found {len(entries)}")
        with tempfile.TemporaryDirectory(
            prefix="figshare_audit_", dir=args.temporary_root
        ) as temporary:
            temporary_root = Path(temporary)
            for index, entry in enumerate(entries, start=1):
                subject, session = session_identity(entry.filename)
                print(
                    f"[{index}/62] subject={subject} session={session}", flush=True
                )
                try:
                    row = audit_session(
                        archive, entry, temporary_root, args
                    )
                except Exception as error:  # retain the failure in the audit
                    row = {
                        "subject_id": subject,
                        "session_id": session,
                        "status": "error",
                        "source_size_bytes": entry.file_size,
                        "sampling_rate": "",
                        "duration_seconds": "",
                        "n_channels": "",
                        "missing_shared_channels": "",
                        "n_events": "",
                        "complete_trials": "",
                        "event_qc_issues": "",
                        "alert_rt_seconds": "",
                        "local_rt_min": "",
                        "local_rt_median": "",
                        "local_rt_max": "",
                        "labeled_alert": "",
                        "labeled_fatigue": "",
                        "transition_excluded": "",
                        "insufficient_global_history": "",
                        "overlap_excluded": "",
                        "usable_alert_windows": "",
                        "usable_fatigue_windows": "",
                        "usable_total_windows": "",
                        "minimum_class_windows": "",
                        "error": f"{type(error).__name__}: {error}",
                    }
                session_rows.append(row)
                print(
                    f"  status={row['status']} usable="
                    f"{row['usable_alert_windows']}/{row['usable_fatigue_windows']}",
                    flush=True,
                )
                atomic_write_csv(
                    args.output_root / "session_label_inventory.csv", session_rows
                )

    subjects = subject_rows(session_rows)
    atomic_write_csv(args.output_root / "subject_label_inventory.csv", subjects)
    print(
        f"Complete: {len(session_rows)} sessions, {len(subjects)} subjects; "
        f"outputs={args.output_root}",
        flush=True,
    )


if __name__ == "__main__":
    main()
