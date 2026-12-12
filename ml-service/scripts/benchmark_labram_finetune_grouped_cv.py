"""Fine-tune pretrained LaBraM with subject-grouped five-fold evaluation."""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from evaluation_protocol import (
    METRIC_NAMES,
    atomic_write_csv,
    calculate_metrics,
    read_csv,
    select_validation_threshold,
    summarize_metric_rows,
)


GROUPED_CV_PROTOCOL = "mpd-df-5fold-5validation-threshold-v1"
LOSO_PROTOCOL = "mpd-df-loso-5validation-threshold-v2"
SUPPORTED_PROTOCOLS = {GROUPED_CV_PROTOCOL, LOSO_PROTOCOL}
CHANNEL_CONFIGURATIONS: dict[str, tuple[str, ...]] = {
    "O1-O2": ("O1", "O2"),
    "C3-C4-O1-O2": ("C3", "C4", "O1", "O2"),
}
LABRAM_POSITION_INDEX = {"C3": 40, "C4": 44, "O1": 81, "O2": 83}


class WindowDataset(Dataset):
    def __init__(
        self, windows: np.ndarray, labels: np.ndarray, indices: np.ndarray
    ) -> None:
        self.windows = windows
        self.labels = labels
        self.indices = indices

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        source_index = int(self.indices[index])
        return (
            torch.from_numpy(self.windows[source_index]),
            torch.tensor(self.labels[source_index], dtype=torch.float32),
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--labram-repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--configuration",
        choices=tuple(CHANNEL_CONFIGURATIONS),
        default="O1-O2",
    )
    parser.add_argument("--folds", nargs="+", type=int)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--accumulation-steps", type=int, default=2)
    parser.add_argument("--encoder-learning-rate", type=float, default=1e-5)
    parser.add_argument("--head-learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--keep-last-checkpoint", action="store_true")
    return parser.parse_args()


def parse_subjects(value: object) -> list[str]:
    return [item for item in str(value).split(";") if item]


def test_subjects_for_split(split: Mapping[str, object]) -> list[str]:
    if "test_subjects" in split:
        return parse_subjects(split["test_subjects"])
    if "test_subject" in split:
        return [str(split["test_subject"])]
    raise KeyError("Split row has neither test_subject nor test_subjects")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device(requested)


def load_model(
    labram_repo: Path,
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[torch.nn.Module, int, int]:
    if not (labram_repo / "modeling_finetune.py").is_file():
        raise FileNotFoundError(f"Official LaBraM source not found: {labram_repo}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Pretrained checkpoint not found: {checkpoint_path}")
    sys.path.insert(0, str(labram_repo.resolve()))
    import modeling_finetune  # type: ignore[import-not-found]

    model = modeling_finetune.labram_base_patch200_200(
        pretrained=False,
        EEG_size=1000,
        num_classes=1,
        drop_rate=0.0,
        drop_path_rate=0.1,
        attn_drop_rate=0.0,
        use_mean_pooling=True,
        init_scale=0.001,
        use_rel_pos_bias=False,
        use_abs_pos_emb=True,
        init_values=0.1,
        qkv_bias=False,
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    checkpoint_model = checkpoint
    if isinstance(checkpoint, dict):
        for key in ("model", "module"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint_model = checkpoint[key]
                break
    if not isinstance(checkpoint_model, dict):
        raise ValueError("Unsupported LaBraM checkpoint structure")

    state = OrderedDict()
    has_student_prefix = any(
        str(key).startswith("student.") for key in checkpoint_model
    )
    for original_key, value in checkpoint_model.items():
        key = str(original_key)
        if has_student_prefix:
            if not key.startswith("student."):
                continue
            key = key[len("student.") :]
        if key.startswith("module."):
            key = key[len("module.") :]
        if key.startswith("head.") or "relative_position_index" in key:
            continue
        state[key] = value

    model_state = model.state_dict()
    compatible = OrderedDict(
        (key, value)
        for key, value in state.items()
        if key in model_state and tuple(value.shape) == tuple(model_state[key].shape)
    )
    encoder_keys = {key for key in model_state if not key.startswith("head.")}
    matched = encoder_keys.intersection(compatible)
    if len(matched) < int(0.9 * len(encoder_keys)):
        raise RuntimeError(
            f"Checkpoint compatibility failed: matched {len(matched)} of "
            f"{len(encoder_keys)} encoder tensors"
        )
    incompatible = model.load_state_dict(compatible, strict=False)
    bad_missing = [
        key
        for key in incompatible.missing_keys
        if not key.startswith(("head.", "fc_norm."))
    ]
    if bad_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Checkpoint mismatch; missing={bad_missing[:10]}, "
            f"unexpected={list(incompatible.unexpected_keys)[:10]}"
        )
    model.to(device)
    return model, len(matched), len(encoder_keys)


def load_dataset(
    data_root: Path,
    subjects: Sequence[str],
    configuration: str,
) -> dict[str, np.ndarray]:
    selected_channels = CHANNEL_CONFIGURATIONS[configuration]
    windows: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    raw_labels: list[np.ndarray] = []
    quality_flags: list[np.ndarray] = []
    starts: list[np.ndarray] = []
    subject_blocks: list[np.ndarray] = []
    for subject in subjects:
        path = (
            data_root
            / f"participant_{subject}"
            / "eeg_windows_4ch_5s_200hz_uv.npz"
        )
        if not path.is_file():
            raise FileNotFoundError(path)
        with np.load(path, allow_pickle=False) as data:
            available_channels = [str(value) for value in data["channels"]]
            indices = [available_channels.index(channel) for channel in selected_channels]
            x = data["X"][:, indices, :].astype(np.float32, copy=True)
            y = data["y"].astype(np.int8, copy=True)
            raw = data["raw_labels"].astype(np.int8, copy=True)
            quality = data["quality_flags"].astype(np.int8, copy=True)
            start = data["start_seconds"].astype(np.float64, copy=True)
            if float(data["sampling_rate"]) != 200.0 or str(data["unit"]) != "uV":
                raise ValueError(f"Unexpected sampling rate or unit: {path}")
            if x.shape[-1] != 1000:
                raise ValueError(f"Expected 1000 samples per window: {path}")
        x = (x / 100.0).reshape(x.shape[0], len(selected_channels), 5, 200)
        windows.append(x)
        labels.append(y)
        raw_labels.append(raw)
        quality_flags.append(quality)
        starts.append(start)
        subject_blocks.append(np.full(y.size, subject, dtype="U2"))
    return {
        "windows": np.concatenate(windows),
        "labels": np.concatenate(labels),
        "raw_labels": np.concatenate(raw_labels),
        "quality_flags": np.concatenate(quality_flags),
        "start_seconds": np.concatenate(starts),
        "subjects": np.concatenate(subject_blocks),
    }


def make_loader(
    windows: np.ndarray,
    labels: np.ndarray,
    indices: np.ndarray,
    batch_size: int,
    shuffle: bool,
    workers: int,
    cuda: bool,
) -> DataLoader:
    return DataLoader(
        WindowDataset(windows, labels, indices),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=cuda,
        persistent_workers=False,
    )


@torch.no_grad()
def predict(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    input_chans: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    labels: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            logits = model(x, input_chans=input_chans).squeeze(-1)
        labels.append(y.numpy())
        probabilities.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.concatenate(labels).astype(np.int8), np.concatenate(probabilities)


def optimizer_for(
    model: torch.nn.Module,
    encoder_learning_rate: float,
    head_learning_rate: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    head_parameters: list[torch.nn.Parameter] = []
    encoder_parameters: list[torch.nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if name.startswith(("head.", "fc_norm.")):
            head_parameters.append(parameter)
        else:
            encoder_parameters.append(parameter)
    return torch.optim.AdamW(
        [
            {"params": encoder_parameters, "lr": encoder_learning_rate},
            {"params": head_parameters, "lr": head_learning_rate},
        ],
        weight_decay=weight_decay,
    )


def atomic_torch_save(value: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    torch.save(value, temporary)
    os.replace(temporary, path)


def save_predictions(
    path: Path,
    metadata: Mapping[str, object],
    indices: np.ndarray,
    dataset: Mapping[str, np.ndarray],
    probabilities: np.ndarray,
    threshold: float,
) -> None:
    predictions = (probabilities >= threshold).astype(np.int8)
    rows = []
    for position, source_index in enumerate(indices):
        rows.append(
            {
                **metadata,
                "start_seconds": float(dataset["start_seconds"][source_index]),
                "quality_flag": int(dataset["quality_flags"][source_index]),
                "label": int(dataset["labels"][source_index]),
                "raw_label": int(dataset["raw_labels"][source_index]),
                "probability_fatigue": float(probabilities[position]),
                "prediction": int(predictions[position]),
            }
        )
    atomic_write_csv(path, rows)


def train_fold(
    split: Mapping[str, str],
    dataset: Mapping[str, np.ndarray],
    args: argparse.Namespace,
    device: torch.device,
) -> list[dict[str, object]]:
    fold = int(split["fold"])
    configuration = args.configuration
    channels = CHANNEL_CONFIGURATIONS[configuration]
    input_chans = [0, *[LABRAM_POSITION_INDEX[channel] for channel in channels]]
    training_subjects = parse_subjects(split["training_subjects"])
    validation_subjects = parse_subjects(split["validation_subjects"])
    test_subjects = test_subjects_for_split(split)
    window_subjects = dataset["subjects"]
    labels = dataset["labels"]
    windows = dataset["windows"]
    train_indices = np.flatnonzero(np.isin(window_subjects, training_subjects))
    validation_indices = np.flatnonzero(np.isin(window_subjects, validation_subjects))
    fold_dir = (
        args.output_root
        / f"seed_{args.seed}"
        / configuration
        / f"fold_{fold:02d}"
    )
    metrics_path = fold_dir / "test_subject_metrics.csv"
    predictions_dir = fold_dir / "predictions"
    if args.resume and metrics_path.is_file():
        existing = read_csv(metrics_path)
        if len(existing) == len(test_subjects) and {
            row["test_subject"] for row in existing
        } == set(test_subjects):
            print(f"Fold {fold}: complete; skipping", flush=True)
            return [dict(row) for row in existing]
    fold_dir.mkdir(parents=True, exist_ok=True)

    fold_seed = args.seed * 100 + fold
    seed_everything(fold_seed)
    model, matched, total = load_model(args.labram_repo, args.checkpoint, device)
    optimizer = optimizer_for(
        model,
        args.encoder_learning_rate,
        args.head_learning_rate,
        args.weight_decay,
    )
    positive = float(labels[train_indices].sum())
    negative = float(train_indices.size - positive)
    criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(negative / positive, device=device)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    train_loader = make_loader(
        windows,
        labels,
        train_indices,
        args.batch_size,
        True,
        args.num_workers,
        device.type == "cuda",
    )
    validation_loader = make_loader(
        windows,
        labels,
        validation_indices,
        args.batch_size * 2,
        False,
        args.num_workers,
        device.type == "cuda",
    )

    best_path = fold_dir / "labram_best.pt"
    last_path = fold_dir / "labram_last.pt"
    history_path = fold_dir / "training_history.csv"
    history: list[dict[str, object]] = []
    start_epoch = 1
    best_score = -np.inf
    epochs_without_improvement = 0
    best_threshold = 0.5
    if args.resume and last_path.is_file():
        saved = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        history = list(saved["history"])
        start_epoch = int(saved["epoch"]) + 1
        best_score = float(saved["best_score"])
        best_threshold = float(saved["best_threshold"])
        epochs_without_improvement = int(saved["epochs_without_improvement"])
        print(f"Fold {fold}: resuming at epoch {start_epoch}", flush=True)

    print(
        f"Fold {fold}: train={len(training_subjects)} subjects/{train_indices.size} windows; "
        f"validation={len(validation_subjects)} subjects/{validation_indices.size} windows; "
        f"test={len(test_subjects)} subjects; checkpoint={matched}/{total}",
        flush=True,
    )
    started = time.perf_counter()
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        seen = 0
        for step, (x, y) in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                logits = model(x, input_chans=input_chans).squeeze(-1)
                loss = criterion(logits, y)
                scaled_loss = loss / args.accumulation_steps
            scaler.scale(scaled_loss).backward()
            if step % args.accumulation_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            loss_sum += float(loss.item()) * y.size(0)
            seen += y.size(0)

        validation_labels, validation_probabilities = predict(
            model, validation_loader, device, input_chans
        )
        threshold, validation_score = select_validation_threshold(
            validation_labels, validation_probabilities
        )
        validation_metrics = calculate_metrics(
            validation_labels, validation_probabilities, threshold
        )
        row: dict[str, object] = {
            "epoch": epoch,
            "train_loss": loss_sum / seen,
            "selected_threshold": threshold,
            **{f"validation_{key}": value for key, value in validation_metrics.items()},
        }
        history.append(row)
        atomic_write_csv(history_path, history)
        improved = validation_score > best_score + 1e-6
        if improved:
            best_score = validation_score
            best_threshold = threshold
            epochs_without_improvement = 0
            atomic_torch_save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "selected_threshold": threshold,
                    "validation_metrics": validation_metrics,
                    "configuration": configuration,
                    "channels": channels,
                    "input_chans": input_chans,
                    "seed": args.seed,
                    "fold": fold,
                },
                best_path,
            )
        else:
            epochs_without_improvement += 1
        atomic_torch_save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch,
                "best_score": best_score,
                "best_threshold": best_threshold,
                "epochs_without_improvement": epochs_without_improvement,
                "history": history,
            },
            last_path,
        )
        print(
            f"  epoch {epoch:02d}: loss={loss_sum / seen:.4f}, "
            f"validation balanced accuracy={validation_score:.3f}, "
            f"threshold={threshold:.4f}, best={best_score:.3f}",
            flush=True,
        )
        if epochs_without_improvement >= args.patience:
            print(f"  early stopping after epoch {epoch}", flush=True)
            break

    best = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model"])
    selected_threshold = float(best["selected_threshold"])
    best_epoch = int(best["epoch"])
    elapsed_seconds = time.perf_counter() - started
    metric_rows: list[dict[str, object]] = []
    for test_subject in test_subjects:
        test_indices = np.flatnonzero(window_subjects == test_subject)
        test_loader = make_loader(
            windows,
            labels,
            test_indices,
            args.batch_size * 2,
            False,
            args.num_workers,
            device.type == "cuda",
        )
        test_labels, test_probabilities = predict(
            model, test_loader, device, input_chans
        )
        metrics = calculate_metrics(
            test_labels, test_probabilities, selected_threshold
        )
        metadata: dict[str, object] = {
            "protocol_version": args.protocol_version,
            "model": "LaBraM-base full fine-tuning",
            "configuration": configuration,
            "channels": ";".join(channels),
            "seed": args.seed,
            "fold": fold,
            "test_subject": test_subject,
            "validation_subjects": ";".join(validation_subjects),
            "selected_threshold": selected_threshold,
        }
        save_predictions(
            predictions_dir / f"test_subject_{test_subject}.csv",
            metadata,
            test_indices,
            dataset,
            test_probabilities,
            selected_threshold,
        )
        metric_rows.append(
            {
                **metadata,
                "training_subjects": ";".join(training_subjects),
                "n_training_subjects": len(training_subjects),
                "n_validation_subjects": len(validation_subjects),
                "n_test_subjects_in_fold": len(test_subjects),
                "train_windows": int(train_indices.size),
                "validation_windows": int(validation_indices.size),
                "test_windows": int(test_indices.size),
                "best_epoch": best_epoch,
                "validation_balanced_accuracy": best_score,
                "fold_elapsed_seconds": elapsed_seconds,
                **metrics,
            }
        )
    atomic_write_csv(metrics_path, metric_rows)
    if last_path.exists() and not args.keep_last_checkpoint:
        last_path.unlink()
    print(
        f"Fold {fold}: complete in {elapsed_seconds / 60:.1f} minutes; "
        f"saved {len(metric_rows)} subject results",
        flush=True,
    )
    return metric_rows


def update_summary(args: argparse.Namespace, expected_test_subjects: int) -> None:
    run_dir = args.output_root / f"seed_{args.seed}" / args.configuration
    rows: list[dict[str, str]] = []
    for path in sorted(run_dir.glob("fold_*/test_subject_metrics.csv")):
        rows.extend(read_csv(path))
    subjects = [row["test_subject"] for row in rows]
    if (
        len(rows) != expected_test_subjects
        or len(set(subjects)) != expected_test_subjects
    ):
        print(
            f"Partial run: {len(rows)}/{expected_test_subjects} "
            "test-subject results are available",
            flush=True,
        )
        return
    summary: dict[str, object] = {
        "protocol_version": args.protocol_version,
        "model": "LaBraM-base full fine-tuning",
        "configuration": args.configuration,
        "channels": ";".join(CHANNEL_CONFIGURATIONS[args.configuration]),
        "seed": args.seed,
        "folds": len(list(run_dir.glob("fold_*/test_subject_metrics.csv"))),
        "test_subjects": expected_test_subjects,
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
    atomic_write_csv(run_dir / "test_subject_metrics_all_folds.csv", rows)
    print(
        f"Complete summary: balanced accuracy={summary['balanced_accuracy_mean']:.3f} "
        f"[{summary['balanced_accuracy_ci95_low']:.3f}, "
        f"{summary['balanced_accuracy_ci95_high']:.3f}]",
        flush=True,
    )


def main() -> None:
    args = parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.accumulation_steps) < 1:
        raise ValueError("Epochs, patience, batch size, and accumulation must be positive")
    if args.num_workers < 0 or args.bootstrap_resamples < 0:
        raise ValueError("Workers and bootstrap resamples cannot be negative")
    splits = read_csv(args.split_file)
    for fold_index, split in enumerate(splits, start=1):
        split.setdefault("fold", str(fold_index))
    protocols = {split["protocol_version"] for split in splits}
    if len(protocols) != 1 or not protocols.issubset(SUPPORTED_PROTOCOLS):
        raise ValueError(f"Unsupported or mixed split protocols: {sorted(protocols)}")
    args.protocol_version = protocols.pop()
    if args.protocol_version == GROUPED_CV_PROTOCOL:
        expected_folds = 5
        expected_counts = (35, 5, 10)
    else:
        expected_folds = 50
        expected_counts = (44, 5, 1)
    if len(splits) != expected_folds:
        raise ValueError(
            f"Protocol {args.protocol_version} requires {expected_folds} folds"
        )
    for split in splits:
        observed_counts = (
            int(split["n_training_subjects"]),
            int(split["n_validation_subjects"]),
            len(test_subjects_for_split(split)),
        )
        if observed_counts != expected_counts:
            raise ValueError(
                f"Expected train/validation/test counts {expected_counts}, "
                f"found {observed_counts}"
            )
    selected_folds = set(args.folds or range(1, expected_folds + 1))
    if not selected_folds.issubset(set(range(1, expected_folds + 1))):
        raise ValueError(f"Fold numbers must be between 1 and {expected_folds}")
    all_subjects = sorted(
        {
            subject
            for split in splits
            for subject in (
                parse_subjects(split["training_subjects"])
                + parse_subjects(split["validation_subjects"])
                + test_subjects_for_split(split)
            )
        }
    )
    if len(all_subjects) != 50:
        raise ValueError(f"Expected 50 unique subjects, found {len(all_subjects)}")

    device = resolve_device(args.device)
    print(f"Device: {device}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print(
        f"Configuration={args.configuration}; seed={args.seed}; "
        f"folds={sorted(selected_folds)}",
        flush=True,
    )
    dataset = load_dataset(args.data_root, all_subjects, args.configuration)
    print(f"Loaded {dataset['labels'].size} windows", flush=True)
    for split in splits:
        if int(split["fold"]) not in selected_folds:
            continue
        train_fold(split, dataset, args, device)
    update_summary(args, len(all_subjects))


if __name__ == "__main__":
    main()
