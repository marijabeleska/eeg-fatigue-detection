"""EEGNet outer-LOSO benchmark with five validation subjects per fold."""

from __future__ import annotations

import argparse
import copy
import os
import random
import time
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from evaluation_protocol import (
    atomic_write_csv,
    calculate_metrics,
    calculate_metrics_from_predictions,
    read_csv,
    select_validation_threshold,
    summarize_metric_rows,
)
from mpd_montages import (
    COMMON_CHANNEL_CONFIGURATIONS,
    MPD_CHANNEL_CONFIGURATIONS,
)
from train_eegnet import EEGNet, EEGWindowDataset


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_VERSION = "mpd-df-loso-5validation-threshold-v2"
# Backwards-compatible export used by the Figshare and cross-dataset runners.
# Those datasets share only the original 1/2/4-channel configurations.
CHANNEL_CONFIGURATIONS = COMMON_CHANNEL_CONFIGURATIONS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=REPOSITORY_ROOT / "data" / "processed",
    )
    parser.add_argument(
        "--split-file",
        type=Path,
        default=REPOSITORY_ROOT
        / "results"
        / "fair_loso_5val_50subjects"
        / "loso_splits.csv",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "eegnet_loso_5val_50subjects",
    )
    parser.add_argument(
        "--configuration",
        choices=tuple(MPD_CHANNEL_CONFIGURATIONS),
        required=True,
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


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def parse_subject_list(value: object) -> list[str]:
    return [item for item in str(value).split(";") if item]


def load_windows(
    data_root: Path,
    subject_ids: Sequence[str],
    filename: str = "eeg_windows_4ch_5s.npz",
) -> dict[str, object]:
    window_blocks: list[np.ndarray] = []
    label_blocks: list[np.ndarray] = []
    raw_label_blocks: list[np.ndarray] = []
    subject_blocks: list[np.ndarray] = []
    quality_blocks: list[np.ndarray] = []
    start_blocks: list[np.ndarray] = []
    expected_channels: list[str] | None = None
    expected_sampling_rate: float | None = None
    for subject in subject_ids:
        path = data_root / f"participant_{subject}" / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        with np.load(path, allow_pickle=False) as data:
            channels = [str(channel) for channel in data["channels"]]
            sampling_rate = float(data["sampling_rate"])
            if expected_channels is None:
                expected_channels = channels
                expected_sampling_rate = sampling_rate
            elif channels != expected_channels or sampling_rate != expected_sampling_rate:
                raise ValueError(f"Inconsistent EEG layout for participant {subject}")
            windows = data["X"].astype(np.float32, copy=False)
            window_blocks.append(windows)
            label_blocks.append(data["y"].astype(np.int8, copy=False))
            raw_label_blocks.append(data["raw_labels"].astype(np.int8, copy=False))
            quality_blocks.append(data["quality_flags"].astype(bool, copy=False))
            start_blocks.append(data["start_seconds"].astype(np.float32, copy=False))
            subject_blocks.append(np.full(windows.shape[0], subject, dtype="U2"))
    return {
        "windows": np.concatenate(window_blocks),
        "labels": np.concatenate(label_blocks),
        "raw_labels": np.concatenate(raw_label_blocks),
        "subjects": np.concatenate(subject_blocks),
        "quality_flags": np.concatenate(quality_blocks),
        "start_seconds": np.concatenate(start_blocks),
        "channels": expected_channels or [],
        "sampling_rate": float(expected_sampling_rate or 0.0),
    }


def make_loader(
    dataset: EEGWindowDataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    use_cuda: bool,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=use_cuda,
        persistent_workers=num_workers > 0,
    )


def predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probabilities: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    with torch.no_grad():
        for signals, batch_labels in loader:
            logits = model(signals.to(device, non_blocking=True))
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
            labels.append(batch_labels.numpy())
    return np.concatenate(labels).astype(np.int8), np.concatenate(probabilities)


def atomic_torch_save(value: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    torch.save(value, temporary)
    os.replace(temporary, path)


def save_predictions(
    path: Path,
    configuration: str,
    seed: int,
    test_subject: str,
    validation_subjects: Sequence[str],
    threshold: float,
    starts: np.ndarray,
    quality_flags: np.ndarray,
    labels: np.ndarray,
    raw_labels: np.ndarray,
    probabilities: np.ndarray,
) -> None:
    predictions = (probabilities >= threshold).astype(np.int8)
    rows = [
        {
            "protocol_version": PROTOCOL_VERSION,
            "model": "EEGNet-8,2",
            "configuration": configuration,
            "seed": seed,
            "test_subject": test_subject,
            "validation_subjects": ";".join(validation_subjects),
            "selected_threshold": threshold,
            "start_seconds": float(start),
            "quality_flag": int(quality_flag),
            "label": int(label),
            "raw_label": int(raw_label),
            "probability_fatigue": float(probability),
            "prediction": int(prediction),
        }
        for start, quality_flag, label, raw_label, probability, prediction in zip(
            starts,
            quality_flags,
            labels,
            raw_labels,
            probabilities,
            predictions,
        )
    ]
    atomic_write_csv(path, rows)


def train_fold(
    windows: np.ndarray,
    labels: np.ndarray,
    subjects: np.ndarray,
    available_mask: np.ndarray,
    split: Mapping[str, object],
    channels: Sequence[str],
    args: argparse.Namespace,
    device: torch.device,
    model_path: Path,
) -> tuple[dict[str, object], np.ndarray, np.ndarray]:
    test_subject = str(split["test_subject"])
    validation_subjects = parse_subject_list(split["validation_subjects"])
    training_subjects = parse_subject_list(split["training_subjects"])
    train_mask = available_mask & np.isin(subjects, training_subjects)
    validation_mask = available_mask & np.isin(subjects, validation_subjects)
    test_mask = available_mask & (subjects == test_subject)
    train_indices = np.flatnonzero(train_mask)
    validation_indices = np.flatnonzero(validation_mask)
    test_indices = np.flatnonzero(test_mask)
    if np.unique(labels[train_indices]).size != 2:
        raise ValueError(f"Training fold for {test_subject} has one class")
    if np.unique(labels[validation_indices]).size != 2:
        raise ValueError(f"Validation group for {test_subject} has one class")

    channel_mean = windows[train_indices].mean(axis=(0, 2), dtype=np.float64).astype(np.float32)
    channel_std = windows[train_indices].std(axis=(0, 2), dtype=np.float64).astype(np.float32)
    channel_std = np.maximum(channel_std, np.finfo(np.float32).eps)
    train_dataset = EEGWindowDataset(windows, labels, train_indices, channel_mean, channel_std)
    validation_dataset = EEGWindowDataset(
        windows, labels, validation_indices, channel_mean, channel_std
    )
    test_dataset = EEGWindowDataset(windows, labels, test_indices, channel_mean, channel_std)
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
        channels=len(channels),
        samples=windows.shape[-1],
        dropout=args.dropout,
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
    best_threshold = 0.5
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
            f"validation balanced accuracy={validation_score:.3f}, "
            f"threshold={threshold:.4f}",
            flush=True,
        )
        if validation_score > best_score + 1e-4:
            best_score = validation_score
            best_epoch = epoch
            best_threshold = threshold
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                break
    if best_state is None:
        raise RuntimeError("Training did not produce a model state")
    model.load_state_dict(best_state)
    validation_labels, validation_probabilities = predict(model, validation_loader, device)
    best_threshold, best_score = select_validation_threshold(
        validation_labels, validation_probabilities
    )
    test_labels, test_probabilities = predict(model, test_loader, device)
    metrics = calculate_metrics(test_labels, test_probabilities, best_threshold)
    atomic_torch_save(
        {
            "model_state_dict": model.state_dict(),
            "protocol_version": PROTOCOL_VERSION,
            "configuration": args.configuration,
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
        "configuration": args.configuration,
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
        "best_epoch": best_epoch,
        "epochs_run": epoch,
        "selected_threshold": best_threshold,
        "validation_balanced_accuracy": best_score,
        "elapsed_seconds": time.perf_counter() - started,
        **metrics,
    }
    return row, test_indices, test_probabilities


def run_majority_baseline(
    labels: np.ndarray,
    subjects: np.ndarray,
    available_mask: np.ndarray,
    splits: Sequence[Mapping[str, object]],
    output_root: Path,
    quality: str,
    bootstrap_resamples: int,
) -> None:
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
                "quality": quality,
                "test_subject": test_subject,
                "validation_subjects": str(split["validation_subjects"]),
                "training_subjects": str(split["training_subjects"]),
                "majority_class": majority_class,
                **metrics,
            }
        )
    baseline_dir = output_root / "majority_class_baseline"
    atomic_write_csv(baseline_dir / "loso_fold_metrics.csv", rows)
    summary: dict[str, object] = {
        "protocol_version": PROTOCOL_VERSION,
        "model": "training_majority_baseline",
        "configuration": "label-only",
        "quality": quality,
        "folds": len(rows),
        "bootstrap_resamples": bootstrap_resamples,
    }
    summary.update(
        summarize_metric_rows(rows, bootstrap_resamples=bootstrap_resamples)
    )
    atomic_write_csv(baseline_dir / "loso_summary_ci.csv", [summary])


def update_combined_summary(output_root: Path) -> None:
    summaries: list[dict[str, str]] = []
    for path in sorted(output_root.glob("seed_*/*/loso_summary_ci.csv")):
        summaries.extend(read_csv(path))
    if summaries:
        atomic_write_csv(output_root / "loso_summary_all_runs.csv", summaries)


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 1:
        raise ValueError("Epochs, patience, and batch size must be positive")
    if args.num_workers < 0:
        raise ValueError("--num-workers cannot be negative")
    device = resolve_device(args.device)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    splits = read_csv(args.split_file)
    if not splits:
        raise ValueError(f"Empty split file: {args.split_file}")
    for split in splits:
        if str(split["protocol_version"]) != PROTOCOL_VERSION:
            raise ValueError("Split protocol version does not match EEGNet runner")
        if int(split["n_training_subjects"]) != 44:
            raise ValueError("Expected 44 training subjects in every fold")
        if int(split["n_validation_subjects"]) != 5:
            raise ValueError("Expected 5 validation subjects in every fold")
    all_subjects = sorted(str(split["test_subject"]) for split in splits)
    source_filename = (
        "eeg_windows_16ch_5s.npz"
        if args.configuration == "MPD-16CH"
        else "eeg_windows_4ch_5s.npz"
    )
    dataset = load_windows(args.data_root, all_subjects, source_filename)
    source_windows = np.asarray(dataset["windows"])
    labels = np.asarray(dataset["labels"])
    raw_labels = np.asarray(dataset["raw_labels"])
    subjects = np.asarray(dataset["subjects"])
    quality_flags = np.asarray(dataset["quality_flags"])
    starts = np.asarray(dataset["start_seconds"])
    source_channels = list(dataset["channels"])
    available_mask = np.ones(labels.size, dtype=bool)
    if args.quality == "good":
        available_mask &= ~quality_flags
    selected_channels = MPD_CHANNEL_CONFIGURATIONS[args.configuration]
    missing = [channel for channel in selected_channels if channel not in source_channels]
    if missing:
        raise ValueError(f"Channels missing from processed data: {missing}")
    channel_indices = [source_channels.index(channel) for channel in selected_channels]
    windows = source_windows[:, channel_indices, :]
    selected_test_subjects = args.test_subjects or all_subjects
    unknown = sorted(set(selected_test_subjects) - set(all_subjects))
    if unknown:
        raise ValueError(f"Unknown test subjects: {unknown}")
    selected_splits = [
        split for split in splits if str(split["test_subject"]) in selected_test_subjects
    ]
    run_dir = args.output_root / f"seed_{args.seed}" / args.configuration
    folds_path = run_dir / "loso_fold_metrics.csv"
    prediction_dir = run_dir / "predictions"
    models_dir = run_dir / "models"
    if folds_path.exists() and not args.resume:
        raise FileExistsError(
            f"Fold results already exist: {folds_path}. Use --resume."
        )
    rows: list[dict[str, object]] = (
        [dict(row) for row in read_csv(folds_path)] if folds_path.exists() else []
    )
    order = {str(split["test_subject"]): index for index, split in enumerate(splits)}
    print(
        f"Device={device}; configuration={args.configuration}; seed={args.seed}; "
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
                f"[{position}/{len(selected_splits)}] subject {test_subject}: complete; skipping",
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
            labels,
            subjects,
            available_mask,
            split,
            selected_channels,
            args,
            device,
            model_path,
        )
        rows.append(row)
        rows.sort(key=lambda item: order[str(item["test_subject"])])
        atomic_write_csv(folds_path, rows)
        save_predictions(
            prediction_path,
            args.configuration,
            args.seed,
            test_subject,
            parse_subject_list(split["validation_subjects"]),
            float(row["selected_threshold"]),
            starts[test_indices],
            quality_flags[test_indices],
            labels[test_indices],
            raw_labels[test_indices],
            probabilities,
        )
        print(
            f"  test balanced accuracy={float(row['balanced_accuracy']):.3f}, "
            f"F1={float(row['f1']):.3f}, ROC AUC={float(row['roc_auc']):.3f}",
            flush=True,
        )
    # A complete summary can be generated after the final partial batch too:
    # rows may now contain folds restored from previous Kaggle versions.
    if len(rows) == len(splits):
        summary: dict[str, object] = {
            "protocol_version": PROTOCOL_VERSION,
            "model": "EEGNet-8,2",
            "configuration": args.configuration,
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
        run_majority_baseline(
            labels,
            subjects,
            available_mask,
            splits,
            args.output_root,
            args.quality,
            args.bootstrap_resamples,
        )
        update_combined_summary(args.output_root)
        print(
            f"Summary balanced accuracy={float(summary['balanced_accuracy_mean']):.3f} "
            f"[95% CI {float(summary['balanced_accuracy_ci95_low']):.3f}, "
            f"{float(summary['balanced_accuracy_ci95_high']):.3f}]",
            flush=True,
        )
    else:
        print(
            "Partial test-subject run complete; summary will be generated after all 50 folds.",
            flush=True,
        )


if __name__ == "__main__":
    main()
