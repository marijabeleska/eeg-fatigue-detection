"""Fine-tune LaBraM on one dataset and evaluate zero-shot on the other."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from benchmark_labram_finetune_grouped_cv import (
    CHANNEL_CONFIGURATIONS,
    LABRAM_POSITION_INDEX,
    atomic_torch_save,
    load_figshare_dataset,
    load_model,
    load_mpd_dataset,
    make_loader,
    optimizer_for,
    predict,
    resolve_device,
    save_predictions,
    seed_everything,
)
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
        default=REPOSITORY_ROOT / "data" / "labram_processed",
    )
    parser.add_argument(
        "--figshare-data-root",
        type=Path,
        default=REPOSITORY_ROOT / "data" / "figshare_driving" / "labram_processed",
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
    parser.add_argument("--labram-repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPOSITORY_ROOT / "results" / "cross_dataset_labram",
    )
    parser.add_argument(
        "--configuration",
        choices=tuple(CHANNEL_CONFIGURATIONS),
        default="C3-C4-O1-O2",
    )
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
    parser.add_argument("--discard-checkpoint", action="store_true")
    return parser.parse_args()


def parse_subjects(value: object) -> list[str]:
    return [subject for subject in str(value).split(";") if subject]


def subjects_for_dataset(name: str, data_root: Path) -> list[str]:
    prefix = "participant_" if name == "mpd-df" else "subject_"
    subjects = sorted(
        path.name.removeprefix(prefix)
        for path in data_root.glob(f"{prefix}*")
        if path.is_dir()
    )
    expected = 50 if name == "mpd-df" else 27
    if len(subjects) != expected:
        raise ValueError(f"Expected {expected} {name} subjects, found {len(subjects)}")
    return subjects


def load_dataset(name: str, data_root: Path, configuration: str) -> dict[str, np.ndarray]:
    subjects = subjects_for_dataset(name, data_root)
    if name == "mpd-df":
        return load_mpd_dataset(data_root, subjects, configuration)
    if name == "figshare-driving":
        return load_figshare_dataset(data_root, subjects, configuration)
    raise ValueError(f"Unsupported dataset: {name}")


def direction_split(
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
    if matches[0]["protocol_version"] != PROTOCOL_VERSION:
        raise ValueError("Cross-dataset protocol version mismatch")
    return matches[0]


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


def main() -> None:
    args = parse_args()
    if args.source_dataset == args.target_dataset:
        raise ValueError("Source and target datasets must be different")
    if min(args.epochs, args.patience, args.batch_size, args.accumulation_steps) < 1:
        raise ValueError("Training counts must be positive")
    if args.num_workers < 0 or args.bootstrap_resamples < 0:
        raise ValueError("Workers and bootstrap resamples cannot be negative")

    split = direction_split(
        args.split_file, args.source_dataset, args.target_dataset
    )
    training_subjects = parse_subjects(split["training_subjects"])
    validation_subjects = parse_subjects(split["validation_subjects"])
    source_root = (
        args.mpd_data_root
        if args.source_dataset == "mpd-df"
        else args.figshare_data_root
    )
    target_root = (
        args.mpd_data_root
        if args.target_dataset == "mpd-df"
        else args.figshare_data_root
    )
    source = load_dataset(args.source_dataset, source_root, args.configuration)
    target = load_dataset(args.target_dataset, target_root, args.configuration)
    source_subjects = source["subjects"]
    target_subjects = target["subjects"]
    if set(training_subjects) & set(validation_subjects):
        raise ValueError("Source training and validation subjects overlap")
    if set(training_subjects) | set(validation_subjects) != set(np.unique(source_subjects)):
        raise ValueError("Source split does not cover the source dataset exactly")
    train_indices = np.flatnonzero(np.isin(source_subjects, training_subjects))
    validation_indices = np.flatnonzero(
        np.isin(source_subjects, validation_subjects)
    )
    source_labels = source["labels"]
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
    best_path = run_dir / "labram_source_model.pt"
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
    run_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    channels = CHANNEL_CONFIGURATIONS[args.configuration]
    input_chans = [0, *[LABRAM_POSITION_INDEX[channel] for channel in channels]]
    print(
        f"Protocol={PROTOCOL_VERSION}; model=LaBraM; direction={direction}; "
        f"configuration={args.configuration}; seed={args.seed}; device={device}",
        flush=True,
    )
    print(
        f"Source: {len(training_subjects)} train subjects/{train_indices.size} windows + "
        f"{len(validation_subjects)} validation subjects/{validation_indices.size} windows",
        flush=True,
    )
    print(
        f"Target: {len(target_ids)} untouched subjects/{target['labels'].size} windows",
        flush=True,
    )

    seed_everything(args.seed)
    model, matched, total = load_model(args.labram_repo, args.checkpoint, device)
    optimizer = optimizer_for(
        model,
        args.encoder_learning_rate,
        args.head_learning_rate,
        args.weight_decay,
    )
    positive = float(source_labels[train_indices].sum())
    negative = float(train_indices.size - positive)
    criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(negative / positive, device=device)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    train_loader = make_loader(
        source["windows"],
        source_labels,
        train_indices,
        args.batch_size,
        True,
        args.num_workers,
        device.type == "cuda",
    )
    validation_loader = make_loader(
        source["windows"],
        source_labels,
        validation_indices,
        args.batch_size * 2,
        False,
        args.num_workers,
        device.type == "cuda",
    )

    best_score = -np.inf
    epochs_without_improvement = 0
    history: list[dict[str, object]] = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        seen = 0
        for step, (windows, labels) in enumerate(train_loader, start=1):
            windows = windows.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                logits = model(windows, input_chans=input_chans).squeeze(-1)
                loss = criterion(logits, labels)
                scaled_loss = loss / args.accumulation_steps
            scaler.scale(scaled_loss).backward()
            if step % args.accumulation_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            loss_sum += float(loss.item()) * labels.size(0)
            seen += labels.size(0)
        validation_labels, validation_probabilities = predict(
            model, validation_loader, device, input_chans
        )
        threshold, validation_score = select_validation_threshold(
            validation_labels, validation_probabilities
        )
        validation_metrics = calculate_metrics(
            validation_labels, validation_probabilities, threshold
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": loss_sum / seen,
                "selected_threshold": threshold,
                **{
                    f"validation_{name}": value
                    for name, value in validation_metrics.items()
                },
            }
        )
        atomic_write_csv(history_path, history)
        if validation_score > best_score + 1e-6:
            best_score = validation_score
            epochs_without_improvement = 0
            atomic_torch_save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "selected_threshold": threshold,
                    "validation_metrics": validation_metrics,
                    "protocol_version": PROTOCOL_VERSION,
                    "source_dataset": args.source_dataset,
                    "target_dataset": args.target_dataset,
                    "configuration": args.configuration,
                    "channels": channels,
                    "input_chans": input_chans,
                    "seed": args.seed,
                    "training_subjects": training_subjects,
                    "validation_subjects": validation_subjects,
                    "checkpoint_encoder_tensors_matched": matched,
                    "checkpoint_encoder_tensors_total": total,
                },
                best_path,
            )
        else:
            epochs_without_improvement += 1
        print(
            f"  epoch {epoch:02d}: loss={loss_sum / seen:.4f}, "
            f"source_val_BA={validation_score:.3f}, threshold={threshold:.4f}, "
            f"best={best_score:.3f}",
            flush=True,
        )
        if epochs_without_improvement >= args.patience:
            break

    best = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model"])
    selected_threshold = float(best["selected_threshold"])
    best_epoch = int(best["epoch"])
    elapsed = time.perf_counter() - started
    metric_rows: list[dict[str, object]] = []
    for target_subject in target_ids:
        indices = np.flatnonzero(target_subjects == target_subject)
        loader = make_loader(
            target["windows"],
            target["labels"],
            indices,
            args.batch_size * 2,
            False,
            args.num_workers,
            device.type == "cuda",
        )
        labels, probabilities = predict(model, loader, device, input_chans)
        metrics = calculate_metrics(labels, probabilities, selected_threshold)
        metadata: dict[str, object] = {
            "protocol_version": PROTOCOL_VERSION,
            "model": "LaBraM-base full fine-tuning",
            "direction": direction,
            "source_dataset": args.source_dataset,
            "target_dataset": args.target_dataset,
            "configuration": args.configuration,
            "channels": ";".join(channels),
            "seed": args.seed,
            "target_subject": target_subject,
            "validation_subjects": ";".join(validation_subjects),
            "selected_threshold": selected_threshold,
        }
        save_predictions(
            predictions_dir / f"target_subject_{target_subject}.csv",
            metadata,
            indices,
            target,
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
        "model": "LaBraM-base full fine-tuning",
        "direction": direction,
        "source_dataset": args.source_dataset,
        "target_dataset": args.target_dataset,
        "configuration": args.configuration,
        "channels": ";".join(channels),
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
        indices = np.flatnonzero(target_subjects == target_subject)
        labels = target["labels"][indices]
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
    if args.discard_checkpoint and best_path.exists():
        best_path.unlink()
    print(
        f"Complete: target subject mean BA={summary['balanced_accuracy_mean']:.3f}; "
        f"F1={summary['f1_mean']:.3f}; AUC={summary['roc_auc_mean']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
