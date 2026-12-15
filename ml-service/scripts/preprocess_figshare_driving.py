"""Preprocess the Figshare sustained-attention driving EEG dataset.

The input is the original ``6427334.zip`` archive. Sessions are extracted one at
a time into a temporary directory, so the complete 18 GB archive never needs to
be unpacked. The output contains five-second, pre-deviation windows for the four
channels shared with MPD-DF: C3, C4, O1, and O2.

Binary labels follow the reaction-time procedure used in prior work on this
dataset. For each session, alert RT is the fifth percentile of local reaction
times. Global RT is the mean local RT over preceding trials whose deviation
onsets fall in the previous 90 seconds. A trial is alert when both RT values are
below 1.5 times alert RT, fatigued when both exceed 2.5 times alert RT, and is
otherwise excluded from the binary benchmark.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import tempfile
import zipfile
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Sequence

import mne
import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARCHIVE = Path.home() / "Downloads" / "6427334.zip"
SHARED_CHANNELS = ("C3", "C4", "O1", "O2")
SESSION_PATTERN = re.compile(r"^s(?P<subject>\d+)_(?P<session>.+)\.set$", re.I)
DEVIATION_CODES = {251, 252}
RESPONSE_ONSET_CODE = 253
RESPONSE_OFFSET_CODES = {254, 255}


@dataclass(frozen=True)
class SignalProfile:
    name: str
    target_sfreq: float
    l_freq: float
    h_freq: float
    notch_freq: float | None
    output_unit: str


PROFILES = {
    "eegnet": SignalProfile(
        name="eegnet",
        target_sfreq=128.0,
        l_freq=0.5,
        h_freq=40.0,
        notch_freq=None,
        output_unit="V",
    ),
    "labram": SignalProfile(
        name="labram",
        target_sfreq=200.0,
        l_freq=0.1,
        h_freq=75.0,
        notch_freq=60.0,
        output_unit="uV",
    ),
}


@dataclass(frozen=True)
class Trial:
    trial_index: int
    deviation_code: int
    deviation_onset: float
    response_onset: float
    response_offset: float
    local_rt: float
    global_rt: float = float("nan")
    alert_rt: float = float("nan")
    label: int = -1
    label_status: str = "unlabeled"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--profile", choices=tuple(PROFILES), required=True)
    parser.add_argument(
        "--output-root",
        type=Path,
        help="Default: data/figshare_driving/<profile>_processed",
    )
    parser.add_argument(
        "--temporary-root",
        type=Path,
        default=REPOSITORY_ROOT / "tmp",
        help="Parent directory for the one-session temporary extraction.",
    )
    parser.add_argument("--subjects", nargs="+")
    parser.add_argument("--sessions", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--window-seconds", type=float, default=5.0)
    parser.add_argument("--global-rt-seconds", type=float, default=90.0)
    parser.add_argument("--minimum-global-trials", type=int, default=2)
    parser.add_argument("--alert-percentile", type=float, default=5.0)
    parser.add_argument("--alert-multiplier", type=float, default=1.5)
    parser.add_argument("--fatigue-multiplier", type=float, default=2.5)
    parser.add_argument("--artifact-peak-to-peak-uv", type=float, default=200.0)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def session_identity(entry_name: str) -> tuple[str, str]:
    name = Path(entry_name).name
    match = SESSION_PATTERN.fullmatch(name)
    if match is None:
        raise ValueError(f"Unexpected session filename: {entry_name}")
    return match.group("subject").zfill(2), Path(name).stem


def event_code(description: object) -> int | None:
    try:
        return int(float(str(description))) % 1000
    except ValueError:
        return None


def parse_trials(
    descriptions: Sequence[object], onsets: Sequence[float]
) -> tuple[list[Trial], dict[str, int]]:
    """Parse strict deviation -> response-onset -> response-offset triples."""

    if len(descriptions) != len(onsets):
        raise ValueError("Descriptions and onsets must have the same length")
    trials: list[Trial] = []
    counts: Counter[str] = Counter()
    pending_deviation: tuple[int, float] | None = None
    pending_response: float | None = None

    for description, onset_value in zip(descriptions, onsets):
        code = event_code(description)
        onset = float(onset_value)
        if code in DEVIATION_CODES:
            if pending_deviation is not None:
                status = (
                    "missing_response_onset"
                    if pending_response is None
                    else "missing_response_offset"
                )
                counts[status] += 1
            pending_deviation = (int(code), onset)
            pending_response = None
        elif code == RESPONSE_ONSET_CODE:
            if pending_deviation is None or pending_response is not None:
                counts["orphan_or_duplicate_response_onset"] += 1
            else:
                pending_response = onset
        elif code in RESPONSE_OFFSET_CODES:
            if pending_deviation is None or pending_response is None:
                counts["orphan_response_offset"] += 1
                continue
            deviation_code, deviation_onset = pending_deviation
            local_rt = pending_response - deviation_onset
            if local_rt <= 0 or onset < pending_response:
                counts["invalid_event_timing"] += 1
            else:
                trials.append(
                    Trial(
                        trial_index=len(trials),
                        deviation_code=deviation_code,
                        deviation_onset=deviation_onset,
                        response_onset=pending_response,
                        response_offset=onset,
                        local_rt=local_rt,
                    )
                )
            pending_deviation = None
            pending_response = None
        elif code is not None:
            counts[f"ignored_event_{code}"] += 1

    if pending_deviation is not None:
        status = (
            "missing_response_onset"
            if pending_response is None
            else "missing_response_offset"
        )
        counts[status] += 1
    counts["complete_trials"] = len(trials)
    return trials, dict(counts)


def assign_reaction_time_labels(
    trials: Sequence[Trial],
    *,
    global_rt_seconds: float = 90.0,
    minimum_global_trials: int = 2,
    alert_percentile: float = 5.0,
    alert_multiplier: float = 1.5,
    fatigue_multiplier: float = 2.5,
) -> list[Trial]:
    if not trials:
        return []
    if not 0 < alert_percentile < 100:
        raise ValueError("Alert percentile must be between 0 and 100")
    if not 0 < alert_multiplier < fatigue_multiplier:
        raise ValueError("Expected 0 < alert multiplier < fatigue multiplier")
    if global_rt_seconds <= 0 or minimum_global_trials < 1:
        raise ValueError("Global RT settings must be positive")

    local_rts = np.asarray([trial.local_rt for trial in trials], dtype=np.float64)
    alert_rt = float(np.percentile(local_rts, alert_percentile))
    if not np.isfinite(alert_rt) or alert_rt <= 0:
        raise ValueError(f"Invalid alert RT: {alert_rt}")

    labeled: list[Trial] = []
    for index, trial in enumerate(trials):
        preceding = [
            previous.local_rt
            for previous in trials[:index]
            if 0 < trial.deviation_onset - previous.deviation_onset <= global_rt_seconds
        ]
        if len(preceding) < minimum_global_trials:
            labeled.append(
                replace(
                    trial,
                    alert_rt=alert_rt,
                    label=-1,
                    label_status="insufficient_global_rt_history",
                )
            )
            continue
        global_rt = float(np.mean(preceding))
        if (
            trial.local_rt < alert_multiplier * alert_rt
            and global_rt < alert_multiplier * alert_rt
        ):
            label = 0
            status = "alert"
        elif (
            trial.local_rt > fatigue_multiplier * alert_rt
            and global_rt > fatigue_multiplier * alert_rt
        ):
            label = 1
            status = "fatigue"
        else:
            label = -1
            status = "transition_excluded"
        labeled.append(
            replace(
                trial,
                global_rt=global_rt,
                alert_rt=alert_rt,
                label=label,
                label_status=status,
            )
        )
    return labeled


def select_window_trials(
    trials: Sequence[Trial],
    *,
    window_seconds: float,
    recording_duration: float,
) -> tuple[list[Trial], dict[int, str]]:
    """Choose labeled trials with a clean five-second pre-deviation interval."""

    selected: list[Trial] = []
    exclusions: dict[int, str] = {}
    previous_response_offset: float | None = None
    for trial in trials:
        window_start = trial.deviation_onset - window_seconds
        if trial.label not in (0, 1):
            exclusions[trial.trial_index] = trial.label_status
        elif window_start < 0 or trial.deviation_onset > recording_duration:
            exclusions[trial.trial_index] = "window_outside_recording"
        elif (
            previous_response_offset is not None
            and window_start < previous_response_offset
        ):
            exclusions[trial.trial_index] = "window_overlaps_previous_response"
        else:
            selected.append(trial)
        previous_response_offset = trial.response_offset
    return selected, exclusions


def build_windows(
    data: np.ndarray,
    sampling_rate: float,
    trials: Sequence[Trial],
    window_seconds: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    window_samples = int(round(window_seconds * sampling_rate))
    windows: list[np.ndarray] = []
    labels: list[int] = []
    starts: list[float] = []
    for trial in trials:
        end_sample = int(round(trial.deviation_onset * sampling_rate))
        start_sample = end_sample - window_samples
        window = data[:, start_sample:end_sample]
        if window.shape[1] != window_samples:
            raise ValueError(
                f"Trial {trial.trial_index} produced {window.shape[1]} samples; "
                f"expected {window_samples}"
            )
        windows.append(window.astype(np.float32, copy=True))
        labels.append(trial.label)
        starts.append(start_sample / sampling_rate)
    if not windows:
        raise ValueError("No labeled EEG windows remained after trial selection")
    return (
        np.stack(windows),
        np.asarray(labels, dtype=np.int8),
        np.asarray(starts, dtype=np.float32),
    )


def atomic_save_npz(path: Path, **arrays: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("wb") as output_file:
        np.savez_compressed(output_file, **arrays)
    os.replace(temporary, path)


def atomic_write_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    materialized = list(rows)
    if not materialized:
        raise ValueError(f"Cannot write empty CSV: {path}")
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(materialized[0]))
        writer.writeheader()
        writer.writerows(materialized)
    os.replace(temporary, path)


def valid_existing_output(path: Path, profile: SignalProfile) -> bool:
    if not path.is_file():
        return False
    required = {
        "X",
        "y",
        "channels",
        "sampling_rate",
        "window_seconds",
        "profile",
        "unit",
    }
    try:
        with np.load(path, allow_pickle=False) as data:
            return bool(
                required.issubset(data.files)
                and data["X"].ndim == 3
                and data["X"].shape[0] == data["y"].size
                and data["X"].shape[1] == len(SHARED_CHANNELS)
                and [str(value) for value in data["channels"]]
                == list(SHARED_CHANNELS)
                and np.isclose(float(data["sampling_rate"]), profile.target_sfreq)
                and str(data["profile"]) == profile.name
                and np.isfinite(data["X"]).all()
            )
    except (OSError, ValueError, KeyError):
        return False


def process_session(
    archive: zipfile.ZipFile,
    entry: zipfile.ZipInfo,
    args: argparse.Namespace,
    profile: SignalProfile,
    output_root: Path,
    temporary_root: Path,
) -> dict[str, object]:
    subject, session = session_identity(entry.filename)
    subject_dir = output_root / f"subject_{subject}"
    npz_path = subject_dir / f"{session}.npz"
    metadata_path = subject_dir / f"{session}_metadata.csv"
    if args.resume and valid_existing_output(npz_path, profile):
        with np.load(npz_path, allow_pickle=False) as data:
            labels = data["y"]
            return {
                "subject_id": subject,
                "session_id": session,
                "profile": profile.name,
                "status": "existing_valid_output",
                "source_size_bytes": entry.file_size,
                "source_events": "",
                "complete_trials": "",
                "event_qc_issues": "",
                "n_windows": labels.size,
                "n_alert": int(np.sum(labels == 0)),
                "n_fatigue": int(np.sum(labels == 1)),
                "n_possible_artifact": int(np.sum(data["quality_flags"])),
                "output_bytes": npz_path.stat().st_size,
            }

    temporary_set = temporary_root / Path(entry.filename).name
    with archive.open(entry) as source, temporary_set.open("wb") as target:
        shutil.copyfileobj(source, target, length=8 * 1024 * 1024)

    try:
        raw = mne.io.read_raw_eeglab(temporary_set, preload=False, verbose="ERROR")
        original_sfreq = float(raw.info["sfreq"])
        if not np.isclose(original_sfreq, 500.0):
            raise ValueError(
                f"{session}: expected 500 Hz source data, found {original_sfreq:g}"
            )
        missing = sorted(set(SHARED_CHANNELS) - set(raw.ch_names))
        if missing:
            raise ValueError(f"{session}: missing channels {missing}")

        trials, event_qc = parse_trials(
            raw.annotations.description, raw.annotations.onset
        )
        labeled_trials = assign_reaction_time_labels(
            trials,
            global_rt_seconds=args.global_rt_seconds,
            minimum_global_trials=args.minimum_global_trials,
            alert_percentile=args.alert_percentile,
            alert_multiplier=args.alert_multiplier,
            fatigue_multiplier=args.fatigue_multiplier,
        )
        selected_trials, exclusions = select_window_trials(
            labeled_trials,
            window_seconds=args.window_seconds,
            recording_duration=raw.times[-1],
        )

        raw.pick(list(SHARED_CHANNELS))
        raw.load_data(verbose="ERROR")
        raw.filter(profile.l_freq, profile.h_freq, n_jobs=1, verbose="ERROR")
        if profile.notch_freq is not None:
            raw.notch_filter(profile.notch_freq, n_jobs=1, verbose="ERROR")
        raw.resample(profile.target_sfreq, npad="auto", n_jobs=1, verbose="ERROR")

        windows, labels, start_seconds = build_windows(
            raw.get_data(),
            float(raw.info["sfreq"]),
            selected_trials,
            args.window_seconds,
        )
        if profile.output_unit == "uV":
            windows = (windows * 1_000_000.0).astype(np.float32, copy=False)
            windows_uv = windows
        else:
            windows_uv = windows * 1_000_000.0
        if not np.isfinite(windows).all():
            raise ValueError(f"{session}: processed EEG contains non-finite values")

        peak_to_peak_uv = np.max(np.ptp(windows_uv, axis=2), axis=1).astype(
            np.float32
        )
        quality_flags = (
            peak_to_peak_uv > args.artifact_peak_to_peak_uv
        ).astype(np.uint8)
        trial_by_index = {trial.trial_index: trial for trial in selected_trials}
        window_index_by_trial = {
            trial.trial_index: index for index, trial in enumerate(selected_trials)
        }

        subject_dir.mkdir(parents=True, exist_ok=True)
        atomic_save_npz(
            npz_path,
            X=windows,
            y=labels,
            start_seconds=start_seconds,
            deviation_onsets=np.asarray(
                [trial.deviation_onset for trial in selected_trials],
                dtype=np.float32,
            ),
            local_rt=np.asarray(
                [trial.local_rt for trial in selected_trials], dtype=np.float32
            ),
            global_rt=np.asarray(
                [trial.global_rt for trial in selected_trials], dtype=np.float32
            ),
            alert_rt=np.asarray(
                [trial.alert_rt for trial in selected_trials], dtype=np.float32
            ),
            peak_to_peak_uv=peak_to_peak_uv,
            quality_flags=quality_flags,
            channels=np.asarray(SHARED_CHANNELS),
            sampling_rate=np.asarray(profile.target_sfreq, dtype=np.float32),
            source_sampling_rate=np.asarray(original_sfreq, dtype=np.float32),
            window_seconds=np.asarray(args.window_seconds, dtype=np.float32),
            subject_id=np.asarray(subject),
            session_id=np.asarray(session),
            profile=np.asarray(profile.name),
            unit=np.asarray(profile.output_unit),
            l_freq=np.asarray(profile.l_freq, dtype=np.float32),
            h_freq=np.asarray(profile.h_freq, dtype=np.float32),
            notch_freq=np.asarray(
                np.nan if profile.notch_freq is None else profile.notch_freq,
                dtype=np.float32,
            ),
            label_method=np.asarray("lrt-grt-alert-rt-5pct-1.5x-2.5x-v1"),
            global_rt_seconds=np.asarray(args.global_rt_seconds, dtype=np.float32),
            minimum_global_trials=np.asarray(
                args.minimum_global_trials, dtype=np.int16
            ),
            alert_percentile=np.asarray(args.alert_percentile, dtype=np.float32),
            alert_multiplier=np.asarray(args.alert_multiplier, dtype=np.float32),
            fatigue_multiplier=np.asarray(
                args.fatigue_multiplier, dtype=np.float32
            ),
        )

        metadata_rows: list[dict[str, object]] = []
        for trial in labeled_trials:
            window_index = window_index_by_trial.get(trial.trial_index)
            included = window_index is not None
            metadata_rows.append(
                {
                    "subject_id": subject,
                    "session_id": session,
                    "trial_index": trial.trial_index,
                    "deviation_code": trial.deviation_code,
                    "deviation_onset_seconds": f"{trial.deviation_onset:.6f}",
                    "response_onset_seconds": f"{trial.response_onset:.6f}",
                    "response_offset_seconds": f"{trial.response_offset:.6f}",
                    "local_rt_seconds": f"{trial.local_rt:.6f}",
                    "global_rt_seconds": (
                        f"{trial.global_rt:.6f}"
                        if np.isfinite(trial.global_rt)
                        else ""
                    ),
                    "alert_rt_seconds": f"{trial.alert_rt:.6f}",
                    "model_label": trial.label if trial.label in (0, 1) else "",
                    "label_status": trial.label_status,
                    "included": int(included),
                    "exclusion_reason": exclusions.get(trial.trial_index, ""),
                    "window_index": window_index if included else "",
                    "window_start_seconds": (
                        f"{float(start_seconds[window_index]):.6f}"
                        if included
                        else ""
                    ),
                    "window_end_seconds": (
                        f"{trial_by_index[trial.trial_index].deviation_onset:.6f}"
                        if included
                        else ""
                    ),
                    "peak_to_peak_uv": (
                        f"{float(peak_to_peak_uv[window_index]):.6f}"
                        if included
                        else ""
                    ),
                    "quality_flag": (
                        "possible_artifact"
                        if included and quality_flags[window_index]
                        else "good" if included else ""
                    ),
                }
            )
        atomic_write_csv(metadata_path, metadata_rows)

        label_counts = Counter(labels.tolist())
        return {
            "subject_id": subject,
            "session_id": session,
            "profile": profile.name,
            "status": "processed",
            "source_size_bytes": entry.file_size,
            "source_events": len(raw.annotations),
            "complete_trials": event_qc.get("complete_trials", 0),
            "event_qc_issues": sum(
                count
                for name, count in event_qc.items()
                if name != "complete_trials"
            ),
            "n_windows": labels.size,
            "n_alert": label_counts.get(0, 0),
            "n_fatigue": label_counts.get(1, 0),
            "n_possible_artifact": int(quality_flags.sum()),
            "output_bytes": npz_path.stat().st_size,
        }
    finally:
        temporary_set.unlink(missing_ok=True)


def main() -> None:
    args = parse_args()
    if not args.archive.is_file():
        raise FileNotFoundError(f"Archive not found: {args.archive}")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    if args.window_seconds <= 0 or args.artifact_peak_to_peak_uv <= 0:
        raise ValueError("Window and artifact threshold must be positive")

    profile = PROFILES[args.profile]
    output_root = args.output_root or (
        REPOSITORY_ROOT
        / "data"
        / "figshare_driving"
        / f"{profile.name}_processed"
    )
    requested_subjects = {
        str(subject).removeprefix("s").zfill(2) for subject in args.subjects or []
    }
    requested_sessions = set(args.sessions or [])

    with zipfile.ZipFile(args.archive) as archive:
        entries = [
            entry
            for entry in archive.infolist()
            if entry.filename.lower().endswith(".set")
        ]
        entries.sort(key=lambda item: session_identity(item.filename))
        if len(entries) != 62:
            raise ValueError(f"Expected 62 .set sessions, found {len(entries)}")
        if requested_subjects:
            entries = [
                entry
                for entry in entries
                if session_identity(entry.filename)[0] in requested_subjects
            ]
        if requested_sessions:
            entries = [
                entry
                for entry in entries
                if session_identity(entry.filename)[1] in requested_sessions
            ]
        if args.limit is not None:
            entries = entries[: args.limit]
        if not entries:
            raise ValueError("No sessions matched the requested filters")

        output_root.mkdir(parents=True, exist_ok=True)
        args.temporary_root.mkdir(parents=True, exist_ok=True)
        summaries: list[dict[str, object]] = []
        with tempfile.TemporaryDirectory(
            prefix="figshare_driving_", dir=args.temporary_root
        ) as temporary:
            temporary_root = Path(temporary)
            for index, entry in enumerate(entries, start=1):
                subject, session = session_identity(entry.filename)
                print(
                    f"[{index}/{len(entries)}] {profile.name}: "
                    f"subject={subject} session={session}",
                    flush=True,
                )
                summary = process_session(
                    archive,
                    entry,
                    args,
                    profile,
                    output_root,
                    temporary_root,
                )
                summaries.append(summary)
                print(
                    f"  windows={summary['n_windows']} "
                    f"alert={summary['n_alert']} fatigue={summary['n_fatigue']} "
                    f"artifacts={summary['n_possible_artifact']}",
                    flush=True,
                )
                atomic_write_csv(output_root / "preprocessing_summary.csv", summaries)

    print(f"Complete: {output_root}", flush=True)


if __name__ == "__main__":
    main()
