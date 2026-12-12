"""Aggregate LaBraM LOSO metrics directly from Kaggle ZIP archives.

Only the small CSV members are read; checkpoints and predictions stay compressed.
Seeds are averaged within each test subject before the final subject-level CI.
"""

from __future__ import annotations

import argparse
import csv
import io
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np


METRICS = ("accuracy", "balanced_accuracy", "precision", "sensitivity_recall", "specificity", "f1", "roc_auc")
PROTOCOL = "mpd-df-loso-5validation-threshold-v2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archives", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    return parser.parse_args()


def read_fold_metrics(path: Path) -> list[dict[str, str]]:
    with zipfile.ZipFile(path) as archive:
        members = [name for name in archive.namelist() if name.endswith("test_subject_metrics_all_folds.csv")]
        if len(members) != 1:
            raise ValueError(f"{path}: expected one all-fold metrics CSV, found {len(members)}")
        with archive.open(members[0]) as raw:
            return list(csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig")))


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator, n: int) -> tuple[float, float]:
    samples = rng.choice(values, size=(n, len(values)), replace=True).mean(axis=1)
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(low), float(high)


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    sources: list[dict[str, object]] = []

    for archive_path in args.archives:
        rows = read_fold_metrics(archive_path)
        if len(rows) != 50 or len({row["test_subject"] for row in rows}) != 50:
            raise ValueError(f"{archive_path}: expected 50 unique test subjects")
        configuration = rows[0]["configuration"]
        seed = int(rows[0]["seed"])
        if any(row["protocol_version"] != PROTOCOL for row in rows):
            raise ValueError(f"{archive_path}: unexpected protocol")
        if any(row["configuration"] != configuration or int(row["seed"]) != seed for row in rows):
            raise ValueError(f"{archive_path}: mixed configuration or seed")
        grouped[configuration].extend(rows)
        sources.append({"archive": str(archive_path.resolve()), "configuration": configuration, "seed": seed, "folds": 50})

    combined_subject_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    rng = np.random.default_rng(args.bootstrap_seed)

    for configuration, rows in sorted(grouped.items()):
        by_subject: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in rows:
            by_subject[row["test_subject"]].append(row)
        seeds = sorted({int(row["seed"]) for row in rows})
        if len(by_subject) != 50:
            raise ValueError(f"{configuration}: expected 50 subjects")

        config_subject_rows: list[dict[str, object]] = []
        for subject, subject_rows in sorted(by_subject.items()):
            if sorted(int(row["seed"]) for row in subject_rows) != seeds:
                raise ValueError(f"{configuration}/{subject}: missing or duplicate seed")
            split_signatures = {(row["training_subjects"], row["validation_subjects"]) for row in subject_rows}
            if len(split_signatures) != 1:
                raise ValueError(f"{configuration}/{subject}: split differs across seeds")
            result: dict[str, object] = {
                "protocol_version": PROTOCOL,
                "model": "LaBraM-base full fine-tuning",
                "configuration": configuration,
                "channels": subject_rows[0]["channels"],
                "test_subject": subject,
                "seeds": ";".join(map(str, seeds)),
                "n_seeds": len(seeds),
            }
            for metric in METRICS:
                values = np.asarray([float(row[metric]) for row in subject_rows], dtype=float)
                finite = values[np.isfinite(values)]
                result[metric] = float(finite.mean()) if len(finite) else float("nan")
                result[f"{metric}_seed_std"] = float(finite.std(ddof=1)) if len(finite) > 1 else 0.0
            config_subject_rows.append(result)

        combined_subject_rows.extend(config_subject_rows)
        summary: dict[str, object] = {
            "protocol_version": PROTOCOL,
            "model": "LaBraM-base full fine-tuning",
            "configuration": configuration,
            "channels": config_subject_rows[0]["channels"],
            "seeds": ";".join(map(str, seeds)),
            "n_seeds": len(seeds),
            "subjects": len(config_subject_rows),
            "aggregation": "mean seeds within test subject, then summarize subjects",
            "bootstrap_resamples": args.bootstrap_resamples,
        }
        for metric in METRICS:
            values = np.asarray([float(row[metric]) for row in config_subject_rows], dtype=float)
            values = values[np.isfinite(values)]
            if not len(values):
                raise ValueError(f"{configuration}: no finite values for {metric}")
            low, high = bootstrap_ci(values, rng, args.bootstrap_resamples)
            summary[f"{metric}_n_subjects"] = len(values)
            summary[f"{metric}_mean"] = float(values.mean())
            summary[f"{metric}_std"] = float(values.std(ddof=1))
            summary[f"{metric}_ci95_low"] = low
            summary[f"{metric}_ci95_high"] = high
        summary_rows.append(summary)

    subject_fields = list(combined_subject_rows[0])
    summary_fields = list(summary_rows[0])
    write_csv(args.output_dir / "labram_subject_metrics_3seeds.csv", combined_subject_rows, subject_fields)
    write_csv(args.output_dir / "labram_summary_ci_3seeds.csv", summary_rows, summary_fields)
    write_csv(args.output_dir / "source_archives.csv", sorted(sources, key=lambda row: (str(row["configuration"]), int(row["seed"]))), list(sources[0]))
    print(f"Wrote {len(combined_subject_rows)} subject rows and {len(summary_rows)} summaries to {args.output_dir}")


if __name__ == "__main__":
    main()
