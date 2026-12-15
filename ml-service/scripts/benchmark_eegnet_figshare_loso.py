"""EEGNet LOSO benchmark for the Figshare sustained-attention driving data."""

from __future__ import annotations

import argparse
import copy
import os
import time
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import nn

from benchmark_eegnet_fair_loso import (
    CHANNEL_CONFIGURATIONS,
    atomic_torch_save,
    make_loader,
    parse_subject_list,
    predict,
    resolve_device,
    seed_everything,
)
from evaluation_protocol import (
    atomic_write_csv,
    calculate_metrics,
    calculate_metrics_from_predictions,
    read_csv,
    select_validation_threshold,
    summarize_metric_rows,
)
from train_eegnet import EEGNet, EEGWindowDataset


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_VERSION = "figshare-driving-loso-5validation-threshold-v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=(
            REPOSITORY_ROOT
            / "data"
            / "figshare_driving"
            / "eegnet_processed"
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
        "--output-root",
        type=Path,
        default=(
            REPOSITORY_ROOT / "results" / "figshare_eegnet_loso_27subjects"
        ),
    )
    parser.add_argument(
        "--configurations",
        nargs="+",
        choices=tuple(CHANNEL_CONFIGURATIONS),
        default=list(CHANNEL_CONFIGURATIONS),
    )
    parser.add_argument("--test-subjects", nargs="+")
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
    return parser.parse_args()


def load_windows(data_root: Path) -> dict[str, object]:
    paths = sorted(data_root.glob("subject_*/*.npz"))
    if len(paths) != 62:
        raise ValueError(f"Expected 62 session NPZ files, found {len(paths)}")
    blocks: dict[str, list[np.ndarray]] = {
        name: []
        for name in (
            "windows",
            "labels",
            "subjects",
            "sessions",
            "quality_flags",
            "start_seconds",
            "deviation_onsets",
            "local_rt",
            "global_rt",
            "alert_rt",
        )
    }
    expected_channels: list[str] | None = None
    expected_sampling_rate: float | None = None
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            channels = [str(channel) for channel in data["channels"]]
            sampling_rate = float(data["sampling_rate"])
            if expected_channels is None:
                expected_channels = channels
                expected_sampling_rate = sampling_rate
            elif channels != expected_channels or not np.isclose(
                sampling_rate, expected_sampling_rate
            ):
                raise ValueError(f"Inconsistent layout: {path}")
            if str(data["profile"]) != "eegnet" or str(data["unit"]) != "V":
                raise ValueError(f"Not an EEGNet preprocessing output: {path}")
            windows = data["X"].astype(np.float32, copy=False)
            labels = data["y"].astype(np.int8, copy=False)
            subject = str(data["subject_id"])
            session = str(data["session_id"])
            blocks["windows"].append(windows)
            blocks["labels"].append(labels)
            blocks["subjects"].append(
                np.full(labels.size, subject, dtype="U2")
            )
            blocks["sessions"].append(
                np.full(labels.size, session, dtype="U32")
            )
            blocks["quality_flags"].append(
                data["quality_flags"].astype(bool, copy=False)
            )
            for name in (
                "start_seconds",
                "deviation_onsets",
                "local_rt",
                "global_rt",
                "alert_rt",
            ):
                blocks[name].append(data[name].astype(np.float32, copy=False))
    dataset = {name: np.concatenate(values) for name, values in blocks.items()}
    dataset["channels"] = expected_channels or []
    dataset["sampling_rate"] = float(expected_sampling_rate or 0.0)
    if len(np.unique(dataset["subjects"])) != 27:
        raise ValueError("Expected windows from 27 unique subjects")
    return dataset


def save_predictions(
    path: Path,
    configuration: str,
    seed: int,
    test_subject: str,
    validation_subjects: Sequence[str],
    threshold: float,
    dataset: Mapping[str, np.ndarray],
    indices: np.ndarray,
    probabilities: np.ndarray,
) -> None:
    labels = dataset["labels"][indices]
    predictions = (probabilities >= threshold).astype(np.int8)
    rows: list[dict[str, object]] = []
    for position, probability, prediction in zip(
        indices, probabilities, predictions
    ):
        rows.append(
            {
                "protocol_version": PROTOCOL_VERSION,
                "model": "EEGNet-8,2",
                "configuration": configuration,
                "seed": seed,
                "test_subject": test_subject,
                "session_id": str(dataset["sessions"][position]),
                "validation_subjects": ";".join(validation_subjects),
                "selected_threshold": threshold,
                "start_seconds": float(dataset["start_seconds"][position]),
                "deviation_onset_seconds": float(
                    dataset["deviation_onsets"][position]
                ),
                "local_rt_seconds": float(dataset["local_rt"][position]),
                "global_rt_seconds": float(dataset["global_rt"][position]),
                "alert_rt_seconds": float(dataset["alert_rt"][position]),
                "quality_flag": int(dataset["quality_flags"][position]),
                "label": int(dataset["labels"][position]),
                "probability_fatigue": float(probability),
                "prediction": int(prediction),
            }
        )
    if len(rows) != labels.size:
        raise RuntimeError("Prediction row count mismatch")
    atomic_write_csv(path, rows)


def train_fold(
    windows: np.ndarray,
    dataset: Mapping[str, np.ndarray],
    available_mask: np.ndarray,
    split: Mapping[str, object],
    channels: Sequence[str],
    args: argparse.Namespace,
    configuration: str,
    device: torch.device,
    model_path: Path,
) -> tuple[dict[str, object], np.ndarray, np.ndarray]:
    labels = dataset["labels"]
    subjects = dataset["subjects"]
    test_subject = str(split["test_subject"])
    validation_subjects = parse_subject_list(split["validation_subjects"])
    training_subjects = parse_subject_list(split["training_subjects"])
    train_indices = np.flatnonzero(
        available_mask & np.isin(subjects, training_subjects)
    )
    validation_indices = np.flatnonzero(
        available_mask & np.isin(subjects, validation_subjects)
    )
    test_indices = np.flatnonzero(
        available_mask & (subjects == test_subject)
    )
    if np.unique(labels[train_indices]).size != 2:
        raise ValueError(f"Training fold for {test_subject} has one class")
    if np.unique(labels[validation_indices]).size != 2:
        raise ValueError(f"Validation fold for {test_subject} has one class")

    channel_mean = windows[train_indices].mean(
        axis=(0, 2), dtype=np.float64
    ).astype(np.float32)
    channel_std = windows[train_indices].std(
        axis=(0, 2), dtype=np.float64
    ).astype(np.float32)
    channel_std = np.maximum(channel_std, np.finfo(np.float32).eps)
    train_dataset = EEGWindowDataset(
        windows, labels, train_indices, channel_mean, channel_std
    )
    validation_dataset = EEGWindowDataset(
        windows, labels, validation_indices, channel_mean, channel_std
    )
    test_dataset = EEGWindowDataset(
        windows, labels, test_indices, channel_mean, channel_std
    )
    use_cuda = device.type == "cuda"
    train_loader = make_loader(
        train_dataset, args.batch_size, True, args.num_workers, use_cuda
    )
    validation_loader = make_loader(
        validation_dataset, args.batch_size, False, args.num_workers, use_cuda
    )
    test_loader = make_loader(
        test_dataset, args.batch_size, False, args.num_workers, use_cuda
    )

    seed_everything(args.seed)
    model = EEGNet(
        channels=len(channels), samples=windows.shape[-1], dropout=args.dropout
    ).to(device)
    positive_count = int(labels[train_indices].sum())
    negative_count = int(train_indices.size - positive_count)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(negative_count / positive_count, device=device)
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    best_score = -np.inf
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for signals, batch_labels in train_loader:
            signals = signals.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(signals)
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(batch_labels)
            seen += len(batch_labels)
        validation_labels, validation_probabilities = predict(
            model, validation_loader, device
        )
        threshold, validation_score = select_validation_threshold(
            validation_labels, validation_probabilities
        )
        print(
            f"  epoch {epoch:02d}: loss={running_loss / seen:.4f}, "
            f"val_BA={validation_score:.3f}, threshold={threshold:.4f}",
            flush=True,
        )
        if validation_score > best_score + 1e-4:
            best_score = validation_score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                break
    if best_state is None:
        raise RuntimeError("Training did not produce a model state")
    model.load_state_dict(best_state)
    validation_labels, validation_probabilities = predict(
        model, validation_loader, device
    )
    best_threshold, best_score = select_validation_threshold(
        validation_labels, validation_probabilities
    )
    test_labels, test_probabilities = predict(model, test_loader, device)
    metrics = calculate_metrics(test_labels, test_probabilities, best_threshold)
    atomic_torch_save(
        {
            "model_state_dict": model.state_dict(),
            "protocol_version": PROTOCOL_VERSION,
            "configuration": configuration,
            "channels": list(channels),
            "samples": windows.shape[-1],
            "channel_mean": channel_mean,
            "channel_std": channel_std,
            "test_subject": test_subject,
            "validation_subjects": validation_subjects,
            "training_subjects": training_subjects,
            "selected_threshold": best_threshold,
            "best_epoch": best_epoch,
            "seed": args.seed,
            "quality": args.quality,
        },
        model_path,
    )
    row: dict[str, object] = {
        "protocol_version": PROTOCOL_VERSION,
        "model": "EEGNet-8,2",
        "configuration": configuration,
        "channels": ";".join(channels),
        "quality": args.quality,
        "seed": args.seed,
        "test_subject": test_subject,
        "validation_subjects": ";".join(validation_subjects),
        "training_subjects": ";".join(training_subjects),
        "n_training_subjects": len(training_subjects),
        "n_validation_subjects": len(validation_subjects),
        "train_windows": int(train_indices.size),
        "validation_windows": int(validation_indices.size),
        "test_windows": int(test_indices.size),
        "test_alert_windows": int(np.sum(test_labels == 0)),
        "test_fatigue_windows": int(np.sum(test_labels == 1)),
        "best_epoch": best_epoch,
        "epochs_run": epoch,
        "selected_threshold": best_threshold,
        "validation_balanced_accuracy": best_score,
        "elapsed_seconds": time.perf_counter() - started,
        **metrics,
    }
    return row, test_indices, test_probabilities


def write_majority_baseline(
    dataset: Mapping[str, np.ndarray],
    available_mask: np.ndarray,
    splits: Sequence[Mapping[str, object]],
    seed_root: Path,
    args: argparse.Namespace,
) -> None:
    labels = dataset["labels"]
    subjects = dataset["subjects"]
    rows: list[dict[str, object]] = []
    for split in splits:
        test_subject = str(split["test_subject"])
        training_subjects = parse_subject_list(split["training_subjects"])
        train_mask = available_mask & np.isin(subjects, training_subjects)
        test_mask = available_mask & (subjects == test_subject)
        majority_class = int(labels[train_mask].mean() >= 0.5)
        test_labels = labels[test_mask]
        predictions = np.full(test_labels.size, majority_class, dtype=np.int8)
        metrics = calculate_metrics_from_predictions(
            test_labels, predictions, predictions.astype(np.float64)
        )
        rows.append(
            {
                "protocol_version": PROTOCOL_VERSION,
                "model": "training_majority_baseline",
                "configuration": "label-only",
                "quality": args.quality,
                "seed": args.seed,
                "test_subject": test_subject,
                "validation_subjects": split["validation_subjects"],
                "training_subjects": split["training_subjects"],
                "majority_class": majority_class,
                **metrics,
            }
        )
    baseline_dir = seed_root / "majority_class_baseline"
    atomic_write_csv(baseline_dir / "loso_fold_metrics.csv", rows)
    summary: dict[str, object] = {
        "protocol_version": PROTOCOL_VERSION,
        "model": "training_majority_baseline",
        "configuration": "label-only",
        "quality": args.quality,
        "seed": args.seed,
        "folds": len(rows),
        "bootstrap_resamples": args.bootstrap_resamples,
    }
    summary.update(
        summarize_metric_rows(
            rows,
            bootstrap_resamples=args.bootstrap_resamples,
            bootstrap_seed=args.seed,
        )
    )
    atomic_write_csv(baseline_dir / "loso_summary_ci.csv", [summary])


def run_configuration(
    configuration: str,
    source_windows: np.ndarray,
    dataset: Mapping[str, np.ndarray],
    available_mask: np.ndarray,
    splits: Sequence[Mapping[str, object]],
    selected_splits: Sequence[Mapping[str, object]],
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    source_channels = list(dataset["channels"])
    selected_channels = CHANNEL_CONFIGURATIONS[configuration]
    indices = [source_channels.index(channel) for channel in selected_channels]
    windows = source_windows[:, indices, :]
    run_dir = args.output_root / f"seed_{args.seed}" / configuration
    folds_path = run_dir / "loso_fold_metrics.csv"
    prediction_dir = run_dir / "predictions"
    models_dir = run_dir / "models"
    if folds_path.exists() and not args.resume:
        raise FileExistsError(f"Results exist: {folds_path}; use --resume")
    rows: list[dict[str, object]] = (
        [dict(row) for row in read_csv(folds_path)] if folds_path.exists() else []
    )
    order = {str(split["test_subject"]): index for index, split in enumerate(splits)}
    print(
        f"Configuration={configuration}; seed={args.seed}; device={device}; "
        f"windows={int(available_mask.sum())}; folds={len(selected_splits)}",
        flush=True,
    )
    for position, split in enumerate(selected_splits, start=1):
        test_subject = str(split["test_subject"])
        prediction_path = prediction_dir / f"test_subject_{test_subject}.csv"
        model_path = models_dir / f"eegnet_test_subject_{test_subject}.pt"
        completed = next(
            (row for row in rows if str(row["test_subject"]) == test_subject), None
        )
        if (
            args.resume
            and completed is not None
            and prediction_path.is_file()
            and model_path.is_file()
        ):
            print(
                f"[{position}/{len(selected_splits)}] test={test_subject}: skip complete",
                flush=True,
            )
            continue
        rows = [row for row in rows if str(row["test_subject"]) != test_subject]
        print(
            f"[{position}/{len(selected_splits)}] test={test_subject}; "
            f"validation={split['validation_subjects']}",
            flush=True,
        )
        row, test_indices, probabilities = train_fold(
            windows,
            dataset,
            available_mask,
            split,
            selected_channels,
            args,
            configuration,
            device,
            model_path,
        )
        rows.append(row)
        rows.sort(key=lambda item: order[str(item["test_subject"])])
        atomic_write_csv(folds_path, rows)
        save_predictions(
            prediction_path,
            configuration,
            args.seed,
            test_subject,
            parse_subject_list(split["validation_subjects"]),
            float(row["selected_threshold"]),
            dataset,
            test_indices,
            probabilities,
        )
        print(
            f"  test_BA={float(row['balanced_accuracy']):.3f}; "
            f"F1={float(row['f1']):.3f}; AUC={float(row['roc_auc']):.3f}",
            flush=True,
        )
    if len(rows) == len(splits):
        summary: dict[str, object] = {
            "protocol_version": PROTOCOL_VERSION,
            "model": "EEGNet-8,2",
            "configuration": configuration,
            "channels": ";".join(selected_channels),
            "quality": args.quality,
            "seed": args.seed,
            "folds": len(rows),
            "windows": int(available_mask.sum()),
            "bootstrap_resamples": args.bootstrap_resamples,
        }
        summary.update(
            summarize_metric_rows(
                rows,
                bootstrap_resamples=args.bootstrap_resamples,
                bootstrap_seed=args.seed,
            )
        )
        atomic_write_csv(run_dir / "loso_summary_ci.csv", [summary])
    else:
        print("Partial fold run: summary deferred.", flush=True)


def main() -> None:
    args = parse_args()
    if min(args.epochs, args.patience, args.batch_size) < 1:
        raise ValueError("Epochs, patience, and batch size must be positive")
    if args.num_workers < 0 or args.bootstrap_resamples < 0:
        raise ValueError("Workers and bootstrap resamples cannot be negative")
    device = resolve_device(args.device)
    torch.set_num_threads(min(2, torch.get_num_threads()))
    splits = read_csv(args.split_file)
    if len(splits) != 27:
        raise ValueError(f"Expected 27 folds, found {len(splits)}")
    for split in splits:
        if split["protocol_version"] != PROTOCOL_VERSION:
            raise ValueError("Split protocol does not match the Figshare runner")
        if int(split["n_training_subjects"]) != 21:
            raise ValueError("Expected 21 training subjects")
        if int(split["n_validation_subjects"]) != 5:
            raise ValueError("Expected 5 validation subjects")

    dataset = load_windows(args.data_root)
    source_windows = np.asarray(dataset["windows"])
    available_mask = np.ones(len(dataset["labels"]), dtype=bool)
    if args.quality == "good":
        available_mask &= ~np.asarray(dataset["quality_flags"])
    all_subjects = [str(split["test_subject"]) for split in splits]
    selected_subjects = args.test_subjects or all_subjects
    unknown = sorted(set(selected_subjects) - set(all_subjects))
    if unknown:
        raise ValueError(f"Unknown test subjects: {unknown}")
    selected_splits = [
        split for split in splits if str(split["test_subject"]) in selected_subjects
    ]

    for configuration in args.configurations:
        run_configuration(
            configuration,
            source_windows,
            dataset,
            available_mask,
            splits,
            selected_splits,
            args,
            device,
        )
    if len(selected_splits) == len(splits):
        seed_root = args.output_root / f"seed_{args.seed}"
        write_majority_baseline(dataset, available_mask, splits, seed_root, args)
        summaries: list[dict[str, str]] = []
        for path in sorted(seed_root.glob("*/loso_summary_ci.csv")):
            summaries.extend(read_csv(path))
        atomic_write_csv(seed_root / "loso_summary_all_configurations.csv", summaries)
        print(f"Seed {args.seed} complete: {seed_root}", flush=True)


if __name__ == "__main__":
    main()
