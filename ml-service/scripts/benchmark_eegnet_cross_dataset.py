"""Train EEGNet on one dataset and evaluate zero-shot on the other dataset."""

from __future__ import annotations

import argparse
import copy
import os
import time
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
from torch import nn

from benchmark_eegnet_fair_loso import (
    CHANNEL_CONFIGURATIONS,
    load_windows as load_mpd_windows,
    make_loader,
    predict,
    resolve_device,
    seed_everything,
)
from benchmark_eegnet_figshare_loso import load_windows as load_figshare_windows
from evaluation_protocol import (
    atomic_write_csv,
    both_class_metric_rows,
    calculate_metrics,
    calculate_metrics_from_predictions,
    metric_row_has_both_classes,
    read_csv,
    select_validation_threshold,
    summarize_metric_rows,
)
from train_eegnet import EEGNet, EEGWindowDataset


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_VERSION = "mpd-figshare-zero-shot-source-5validation-v1"
DATASETS = ("mpd-df", "figshare-driving")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dataset", choices=DATASETS, required=True)
    parser.add_argument("--target-dataset", choices=DATASETS, required=True)
    parser.add_argument(
        "--mpd-data-root",
        type=Path,
        default=REPOSITORY_ROOT / "data" / "processed",
    )
    parser.add_argument(
        "--figshare-data-root",
        type=Path,
        default=REPOSITORY_ROOT / "data" / "figshare_driving" / "eegnet_processed",
    )
    parser.add_argument(
        "--split-file",
        type=Path,
        default=(
            REPOSITORY_ROOT
            / "ml-service"
            / "protocols"
            / "cross_dataset_source_splits.csv"
        ),
    )
    parser.add_argument(
        "--evaluation-cohort-file",
        type=Path,
        default=(
            REPOSITORY_ROOT
            / "ml-service"
            / "protocols"
            / "two_class_evaluation_subjects.csv"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "cross_dataset_eegnet",
    )
    parser.add_argument(
        "--configuration",
        choices=tuple(CHANNEL_CONFIGURATIONS),
        default="C3-C4-O1-O2",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quality", choices=("all", "good"), default="all")
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--discard-checkpoint", action="store_true")
    return parser.parse_args()


def parse_subjects(value: object) -> list[str]:
    return [subject for subject in str(value).split(";") if subject]


def all_mpd_subjects(data_root: Path) -> list[str]:
    return sorted(
        path.name.removeprefix("participant_")
        for path in data_root.glob("participant_*")
        if (path / "eeg_windows_4ch_5s.npz").is_file()
    )


def load_dataset(name: str, mpd_root: Path, figshare_root: Path) -> dict[str, object]:
    if name == "mpd-df":
        subjects = all_mpd_subjects(mpd_root)
        if len(subjects) != 50:
            raise ValueError(f"Expected 50 MPD-DF subjects, found {len(subjects)}")
        dataset = load_mpd_windows(mpd_root, subjects)
        dataset["sessions"] = np.full(
            np.asarray(dataset["labels"]).size, "", dtype="U1"
        )
        return dataset
    if name == "figshare-driving":
        return load_figshare_windows(figshare_root)
    raise ValueError(f"Unsupported dataset: {name}")


def select_channels(dataset: Mapping[str, object], configuration: str) -> np.ndarray:
    available = [str(channel) for channel in dataset["channels"]]
    requested = CHANNEL_CONFIGURATIONS[configuration]
    indices = [available.index(channel) for channel in requested]
    windows = np.asarray(dataset["windows"])
    selected = windows[:, indices, :]
    if selected.shape[-1] != 640:
        raise ValueError(f"EEGNet expects 640 samples, found {selected.shape[-1]}")
    return selected


def read_direction_split(
    path: Path, source_dataset: str, target_dataset: str
) -> dict[str, str]:
    matches = [
        row
        for row in read_csv(path)
        if row["source_dataset"] == source_dataset
        and row["target_dataset"] == target_dataset
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one split for {source_dataset} -> {target_dataset}, "
            f"found {len(matches)}"
        )
    row = matches[0]
    if row["protocol_version"] != PROTOCOL_VERSION:
        raise ValueError("Cross-dataset protocol version mismatch")
    return row


def read_evaluation_subjects(path: Path, dataset: str) -> set[str]:
    matches = [row for row in read_csv(path) if row["dataset"] == dataset]
    if len(matches) != 1:
        raise ValueError(f"Expected one evaluation cohort for {dataset}")
    row = matches[0]
    if row["protocol_version"] != "common-two-class-evaluation-v1":
        raise ValueError("Evaluation cohort protocol version mismatch")
    subjects = set(parse_subjects(row["eligible_subjects"]))
    if len(subjects) != int(row["n_eligible"]):
        raise ValueError("Evaluation cohort subject count mismatch")
    return subjects


def save_checkpoint(value: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    torch.save(value, temporary)
    os.replace(temporary, path)


def metadata_value(dataset: Mapping[str, object], field: str, index: int) -> object | None:
    if field not in dataset:
        return None
    return np.asarray(dataset[field])[index]


def save_target_predictions(
    path: Path,
    base_metadata: Mapping[str, object],
    dataset: Mapping[str, object],
    indices: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> None:
    rows: list[dict[str, object]] = []
    predictions = (probabilities >= threshold).astype(np.int8)
    for index, probability, prediction in zip(indices, probabilities, predictions):
        row: dict[str, object] = {
            **base_metadata,
            "start_seconds": float(np.asarray(dataset["start_seconds"])[index]),
            "quality_flag": int(np.asarray(dataset["quality_flags"])[index]),
            "label": int(np.asarray(dataset["labels"])[index]),
            "probability_fatigue": float(probability),
            "prediction": int(prediction),
        }
        optional = {
            "raw_label": "raw_labels",
            "session_id": "sessions",
            "deviation_onset_seconds": "deviation_onsets",
            "local_rt_seconds": "local_rt",
            "global_rt_seconds": "global_rt",
            "alert_rt_seconds": "alert_rt",
        }
        for output_name, dataset_name in optional.items():
            value = metadata_value(dataset, dataset_name, int(index))
            if value is None or (dataset_name == "sessions" and str(value) == ""):
                continue
            row[output_name] = (
                str(value)
                if dataset_name == "sessions"
                else int(value)
                if dataset_name == "raw_labels"
                else float(value)
            )
        rows.append(row)
    atomic_write_csv(path, rows)


def main() -> None:
    args = parse_args()
    if args.source_dataset == args.target_dataset:
        raise ValueError("Source and target datasets must be different")
    if min(args.epochs, args.patience, args.batch_size) < 1:
        raise ValueError("Epochs, patience, and batch size must be positive")
    if args.num_workers < 0 or args.bootstrap_resamples < 0:
        raise ValueError("Workers and bootstrap resamples cannot be negative")

    split = read_direction_split(
        args.split_file, args.source_dataset, args.target_dataset
    )
    training_subjects = parse_subjects(split["training_subjects"])
    validation_subjects = parse_subjects(split["validation_subjects"])
    source = load_dataset(
        args.source_dataset, args.mpd_data_root, args.figshare_data_root
    )
    target = load_dataset(
        args.target_dataset, args.mpd_data_root, args.figshare_data_root
    )
    source_subjects = np.asarray(source["subjects"])
    target_subjects = np.asarray(target["subjects"])
    if set(training_subjects) & set(validation_subjects):
        raise ValueError("Source training and validation subjects overlap")
    if set(training_subjects) | set(validation_subjects) != set(np.unique(source_subjects)):
        raise ValueError("Source split does not cover the source dataset exactly")

    source_windows = select_channels(source, args.configuration)
    target_windows = select_channels(target, args.configuration)
    source_labels = np.asarray(source["labels"], dtype=np.int8)
    target_labels = np.asarray(target["labels"], dtype=np.int8)
    source_available = np.ones(source_labels.size, dtype=bool)
    target_available = np.ones(target_labels.size, dtype=bool)
    if args.quality == "good":
        source_available &= ~np.asarray(source["quality_flags"], dtype=bool)
        target_available &= ~np.asarray(target["quality_flags"], dtype=bool)
    train_indices = np.flatnonzero(
        source_available & np.isin(source_subjects, training_subjects)
    )
    validation_indices = np.flatnonzero(
        source_available & np.isin(source_subjects, validation_subjects)
    )
    if np.unique(source_labels[train_indices]).size != 2:
        raise ValueError("Source training data must contain both classes")
    if np.unique(source_labels[validation_indices]).size != 2:
        raise ValueError("Source validation data must contain both classes")

    direction = f"{args.source_dataset}-to-{args.target_dataset}"
    run_dir = (
        args.output_root
        / direction
        / f"seed_{args.seed}"
        / args.configuration
    )
    metrics_path = run_dir / "target_subject_metrics.csv"
    audit_metrics_path = run_dir / "target_subject_metrics_all_subjects_audit.csv"
    summary_path = run_dir / "target_summary_ci.csv"
    predictions_dir = run_dir / "predictions"
    history_path = run_dir / "training_history.csv"
    checkpoint_path = run_dir / "eegnet_source_model.pt"
    target_ids = sorted(str(subject) for subject in np.unique(target_subjects))
    expected_eligible_subjects = read_evaluation_subjects(
        args.evaluation_cohort_file, args.target_dataset
    )
    expected_eligible = len(expected_eligible_subjects)
    if args.resume and metrics_path.is_file() and not audit_metrics_path.is_file():
        legacy_rows = read_csv(metrics_path)
        if len(legacy_rows) == len(target_ids) and {
            row["target_subject"] for row in legacy_rows
        } == set(target_ids):
            for row in legacy_rows:
                row["eligible_both_classes"] = int(metric_row_has_both_classes(row))
            eligible_legacy = [
                dict(row) for row in both_class_metric_rows(legacy_rows)
            ]
            if len(eligible_legacy) != expected_eligible:
                raise ValueError("Legacy target cohort does not match expected labels")
            if {
                str(row["target_subject"]) for row in eligible_legacy
            } != expected_eligible_subjects:
                raise ValueError("Legacy target subject IDs do not match fixed cohort")
            atomic_write_csv(audit_metrics_path, legacy_rows)
            atomic_write_csv(metrics_path, eligible_legacy)
            if not summary_path.is_file():
                raise FileNotFoundError(summary_path)
            legacy_summary = dict(read_csv(summary_path)[0])
            legacy_summary.update(
                {
                    "target_subjects": len(eligible_legacy),
                    "target_subjects_all_audit": len(legacy_rows),
                    "evaluation_subject_rule": "both-classes-only",
                    **summarize_metric_rows(
                        eligible_legacy,
                        bootstrap_resamples=args.bootstrap_resamples,
                        bootstrap_seed=args.seed,
                    ),
                }
            )
            atomic_write_csv(summary_path, [legacy_summary])
            legacy_baseline_path = run_dir / "majority_baseline_subject_metrics.csv"
            legacy_baseline_summary_path = run_dir / "majority_baseline_summary_ci.csv"
            if legacy_baseline_path.is_file() and legacy_baseline_summary_path.is_file():
                legacy_baseline = read_csv(legacy_baseline_path)
                for row in legacy_baseline:
                    row["eligible_both_classes"] = int(
                        metric_row_has_both_classes(row)
                    )
                eligible_legacy_baseline = [
                    dict(row) for row in both_class_metric_rows(legacy_baseline)
                ]
                atomic_write_csv(
                    run_dir
                    / "majority_baseline_subject_metrics_all_subjects_audit.csv",
                    legacy_baseline,
                )
                atomic_write_csv(
                    legacy_baseline_path, eligible_legacy_baseline
                )
                legacy_baseline_summary = dict(
                    read_csv(legacy_baseline_summary_path)[0]
                )
                legacy_baseline_summary.update(
                    {
                        "target_subjects": len(eligible_legacy_baseline),
                        "target_subjects_all_audit": len(legacy_baseline),
                        "evaluation_subject_rule": "both-classes-only",
                        **summarize_metric_rows(
                            eligible_legacy_baseline,
                            bootstrap_resamples=args.bootstrap_resamples,
                            bootstrap_seed=args.seed,
                        ),
                    }
                )
                atomic_write_csv(
                    legacy_baseline_summary_path, [legacy_baseline_summary]
                )
            print(
                f"Upgraded existing result to the common {expected_eligible}-subject "
                "two-class cohort without retraining.",
                flush=True,
            )
    if args.resume and audit_metrics_path.is_file():
        existing = read_csv(audit_metrics_path)
        if len(existing) == len(target_ids) and {
            row["target_subject"] for row in existing
        } == set(target_ids):
            print(f"Complete zero-shot run already exists: {audit_metrics_path}")
            return
    elif metrics_path.exists() or audit_metrics_path.exists():
        raise FileExistsError(f"Results exist; use --resume: {metrics_path}")

    device = resolve_device(args.device)
    print(
        f"Protocol={PROTOCOL_VERSION}; model=EEGNet; direction={direction}; "
        f"configuration={args.configuration}; seed={args.seed}; device={device}",
        flush=True,
    )
    print(
        f"Source: {len(training_subjects)} train subjects/{train_indices.size} windows + "
        f"{len(validation_subjects)} validation subjects/{validation_indices.size} windows",
        flush=True,
    )
    print(
        f"Target: {len(target_ids)} untouched subjects/{int(target_available.sum())} windows",
        flush=True,
    )

    channel_mean = source_windows[train_indices].mean(
        axis=(0, 2), dtype=np.float64
    ).astype(np.float32)
    channel_std = source_windows[train_indices].std(
        axis=(0, 2), dtype=np.float64
    ).astype(np.float32)
    channel_std = np.maximum(channel_std, np.finfo(np.float32).eps)
    train_dataset = EEGWindowDataset(
        source_windows, source_labels, train_indices, channel_mean, channel_std
    )
    validation_dataset = EEGWindowDataset(
        source_windows,
        source_labels,
        validation_indices,
        channel_mean,
        channel_std,
    )
    train_loader = make_loader(
        train_dataset, args.batch_size, True, args.num_workers, device.type == "cuda"
    )
    validation_loader = make_loader(
        validation_dataset,
        args.batch_size,
        False,
        args.num_workers,
        device.type == "cuda",
    )

    seed_everything(args.seed)
    model = EEGNet(
        channels=len(CHANNEL_CONFIGURATIONS[args.configuration]),
        samples=source_windows.shape[-1],
        dropout=args.dropout,
    ).to(device)
    positive = int(source_labels[train_indices].sum())
    negative = int(train_indices.size - positive)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(negative / positive, device=device)
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    best_score = -np.inf
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    history: list[dict[str, object]] = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        seen = 0
        for signals, labels in train_loader:
            signals = signals.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(signals)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * labels.size(0)
            seen += labels.size(0)
        validation_labels, validation_probabilities = predict(
            model, validation_loader, device
        )
        threshold, validation_score = select_validation_threshold(
            validation_labels, validation_probabilities
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": loss_sum / seen,
                "selected_threshold": threshold,
                "validation_balanced_accuracy": validation_score,
            }
        )
        atomic_write_csv(history_path, history)
        if validation_score > best_score + 1e-4:
            best_score = validation_score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        print(
            f"  epoch {epoch:02d}: loss={loss_sum / seen:.4f}, "
            f"source_val_BA={validation_score:.3f}, threshold={threshold:.4f}",
            flush=True,
        )
        if epochs_without_improvement >= args.patience:
            break
    if best_state is None:
        raise RuntimeError("Training did not produce a best model")
    model.load_state_dict(best_state)
    validation_labels, validation_probabilities = predict(
        model, validation_loader, device
    )
    selected_threshold, best_score = select_validation_threshold(
        validation_labels, validation_probabilities
    )
    save_checkpoint(
        {
            "model_state_dict": model.state_dict(),
            "protocol_version": PROTOCOL_VERSION,
            "source_dataset": args.source_dataset,
            "target_dataset": args.target_dataset,
            "configuration": args.configuration,
            "channels": CHANNEL_CONFIGURATIONS[args.configuration],
            "seed": args.seed,
            "training_subjects": training_subjects,
            "validation_subjects": validation_subjects,
            "channel_mean": channel_mean,
            "channel_std": channel_std,
            "best_epoch": best_epoch,
            "selected_threshold": selected_threshold,
        },
        checkpoint_path,
    )

    elapsed = time.perf_counter() - started
    metric_rows: list[dict[str, object]] = []
    for target_subject in target_ids:
        indices = np.flatnonzero(
            target_available & (target_subjects == target_subject)
        )
        target_subject_dataset = EEGWindowDataset(
            target_windows, target_labels, indices, channel_mean, channel_std
        )
        loader = make_loader(
            target_subject_dataset,
            args.batch_size * 2,
            False,
            args.num_workers,
            device.type == "cuda",
        )
        labels, probabilities = predict(model, loader, device)
        metrics = calculate_metrics(labels, probabilities, selected_threshold)
        metadata: dict[str, object] = {
            "protocol_version": PROTOCOL_VERSION,
            "model": "EEGNet-8,2",
            "direction": direction,
            "source_dataset": args.source_dataset,
            "target_dataset": args.target_dataset,
            "configuration": args.configuration,
            "channels": ";".join(CHANNEL_CONFIGURATIONS[args.configuration]),
            "seed": args.seed,
            "target_subject": target_subject,
            "validation_subjects": ";".join(validation_subjects),
            "selected_threshold": selected_threshold,
        }
        save_target_predictions(
            predictions_dir / f"target_subject_{target_subject}.csv",
            metadata,
            target,
            indices,
            probabilities,
            selected_threshold,
        )
        metric_rows.append(
            {
                **metadata,
                "training_subjects": ";".join(training_subjects),
                "n_training_subjects": len(training_subjects),
                "n_validation_subjects": len(validation_subjects),
                "train_windows": int(train_indices.size),
                "validation_windows": int(validation_indices.size),
                "target_windows": int(indices.size),
                "target_alert_windows": int(np.sum(labels == 0)),
                "target_fatigue_windows": int(np.sum(labels == 1)),
                "best_epoch": best_epoch,
                "validation_balanced_accuracy": best_score,
                "training_elapsed_seconds": elapsed,
                **metrics,
            }
        )
    for row in metric_rows:
        row["eligible_both_classes"] = int(metric_row_has_both_classes(row))
    eligible_metric_rows = [dict(row) for row in both_class_metric_rows(metric_rows)]
    if len(eligible_metric_rows) != expected_eligible:
        raise ValueError(
            f"Expected {expected_eligible} two-class target subjects for "
            f"{args.target_dataset}, found {len(eligible_metric_rows)}"
        )
    if {
        str(row["target_subject"]) for row in eligible_metric_rows
    } != expected_eligible_subjects:
        raise ValueError("Two-class target subject IDs do not match fixed cohort")
    atomic_write_csv(audit_metrics_path, metric_rows)
    atomic_write_csv(metrics_path, eligible_metric_rows)
    summary: dict[str, object] = {
        "protocol_version": PROTOCOL_VERSION,
        "model": "EEGNet-8,2",
        "direction": direction,
        "source_dataset": args.source_dataset,
        "target_dataset": args.target_dataset,
        "configuration": args.configuration,
        "channels": ";".join(CHANNEL_CONFIGURATIONS[args.configuration]),
        "seed": args.seed,
        "target_subjects": len(eligible_metric_rows),
        "target_subjects_all_audit": len(metric_rows),
        "evaluation_subject_rule": "both-classes-only",
        "bootstrap_resamples": args.bootstrap_resamples,
    }
    summary.update(
        summarize_metric_rows(
            eligible_metric_rows,
            bootstrap_resamples=args.bootstrap_resamples,
            bootstrap_seed=args.seed,
        )
    )
    atomic_write_csv(summary_path, [summary])

    majority_class = int(source_labels[train_indices].mean() >= 0.5)
    baseline_rows: list[dict[str, object]] = []
    for target_subject in target_ids:
        indices = np.flatnonzero(
            target_available & (target_subjects == target_subject)
        )
        labels = target_labels[indices]
        predictions = np.full(labels.size, majority_class, dtype=np.int8)
        baseline_rows.append(
            {
                "protocol_version": PROTOCOL_VERSION,
                "model": "source_training_majority_baseline",
                "direction": direction,
                "source_dataset": args.source_dataset,
                "target_dataset": args.target_dataset,
                "configuration": "label-only",
                "seed": args.seed,
                "target_subject": target_subject,
                "majority_class": majority_class,
                **calculate_metrics_from_predictions(
                    labels, predictions, predictions.astype(np.float64)
                ),
            }
        )
    for row in baseline_rows:
        row["eligible_both_classes"] = int(metric_row_has_both_classes(row))
    eligible_baseline_rows = [dict(row) for row in both_class_metric_rows(baseline_rows)]
    if len(eligible_baseline_rows) != expected_eligible:
        raise ValueError("Majority baseline eligible-subject cohort mismatch")
    atomic_write_csv(
        run_dir / "majority_baseline_subject_metrics_all_subjects_audit.csv",
        baseline_rows,
    )
    atomic_write_csv(
        run_dir / "majority_baseline_subject_metrics.csv", eligible_baseline_rows
    )
    baseline_summary: dict[str, object] = {
        "protocol_version": PROTOCOL_VERSION,
        "model": "source_training_majority_baseline",
        "direction": direction,
        "source_dataset": args.source_dataset,
        "target_dataset": args.target_dataset,
        "configuration": "label-only",
        "seed": args.seed,
        "target_subjects": len(eligible_baseline_rows),
        "target_subjects_all_audit": len(baseline_rows),
        "evaluation_subject_rule": "both-classes-only",
        "majority_class": majority_class,
    }
    baseline_summary.update(
        summarize_metric_rows(
            eligible_baseline_rows,
            bootstrap_resamples=args.bootstrap_resamples,
            bootstrap_seed=args.seed,
        )
    )
    atomic_write_csv(run_dir / "majority_baseline_summary_ci.csv", [baseline_summary])
    if args.discard_checkpoint and checkpoint_path.exists():
        checkpoint_path.unlink()
    print(
        f"Complete: target subject mean BA={summary['balanced_accuracy_mean']:.3f}; "
        f"F1={summary['f1_mean']:.3f}; AUC={summary['roc_auc_mean']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
