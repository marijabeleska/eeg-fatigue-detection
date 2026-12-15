"""Generate the dual-GPU Kaggle notebook for the cross-dataset pilot."""

from __future__ import annotations

import json
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = (
    REPOSITORY_ROOT
    / "ml-service"
    / "notebooks"
    / "Cross_Dataset_Pilot_4Ch_Seed42_T4x2_Kaggle.ipynb"
)


def markdown(source: str) -> dict[str, object]:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(True)}


def code(source: str) -> dict[str, object]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(True),
    }


def main() -> None:
    cells = [
        markdown(
            """# Zero-shot cross-dataset pilot — EEGNet + LaBraM

Овој notebook е првата контролна проверка пред целосниот експеримент. Користи **4 канали (C3, C4, O1, O2)** и **seed 42** во двете насоки:

- MPD-DF → Figshare driving;
- Figshare driving → MPD-DF.

Прво двете насоки на EEGNet одат паралелно на двете T4 GPU, а потоа истото се повторува за LaBraM. Target dataset-от се користи само за крајно тестирање. Normalization, early stopping, изборот на епоха и threshold доаѓаат исклучиво од source training/validation data.

Пред старт:

1. избери **Accelerator → GPU T4 x2**;
2. постави **Internet → On** за official LaBraM code/checkpoint;
3. додај Kaggle Dataset со `cross_dataset_pilot_4ch_seed42_kaggle_bundle.tar`;
4. избери **Run All**.
"""
        ),
        code(
            """from pathlib import Path
import os
import shutil
import subprocess
import sys
import time
import zipfile

import pandas as pd

SEED = 42
CONFIGURATION = 'C3-C4-O1-O2'
DIRECTIONS = [
    ('mpd-df', 'figshare-driving', 0),
    ('figshare-driving', 'mpd-df', 1),
]
WORK_ROOT = Path('/kaggle/working/cross_dataset_project')
RESULTS_ROOT = Path('/kaggle/working/cross_dataset_pilot_results')
RESULTS_ARCHIVE = Path('/kaggle/working/cross_dataset_pilot_results.zip')
print('Pilot directions/GPU:', DIRECTIONS)
"""
        ),
        code(
            """import torch
import numpy as np
import sklearn

print('Python:', sys.version)
print('PyTorch:', torch.__version__)
print('NumPy:', np.__version__)
print('scikit-learn:', sklearn.__version__)
print('CUDA available:', torch.cuda.is_available())
print('GPU count:', torch.cuda.device_count())
for index in range(torch.cuda.device_count()):
    print(index, torch.cuda.get_device_name(index))
if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
    raise RuntimeError('Select Kaggle Accelerator = GPU T4 x2 before running.')
"""
        ),
        code(
            """INPUT_ROOT = Path('/kaggle/input')
bundle_name = 'cross_dataset_pilot_4ch_seed42_kaggle_bundle.tar'
bundle_candidates = sorted(INPUT_ROOT.rglob(bundle_name))
expanded_candidates = [
    metadata.parent
    for metadata in INPUT_ROOT.rglob('bundle_metadata.json')
    if (metadata.parent / 'ml-service' / 'scripts' / 'benchmark_eegnet_cross_dataset.py').is_file()
    and (metadata.parent / 'ml-service' / 'scripts' / 'benchmark_labram_cross_dataset.py').is_file()
]
if expanded_candidates:
    WORK_ROOT = expanded_candidates[0]
    print('Using Kaggle-expanded bundle:', WORK_ROOT)
elif bundle_candidates:
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    subprocess.run(['tar', '-xf', str(bundle_candidates[0]), '-C', str(WORK_ROOT)], check=True)
    print('Bundle extracted:', bundle_candidates[0])
else:
    visible = sorted(str(path.relative_to(INPUT_ROOT)) for path in INPUT_ROOT.rglob('*') if path.is_file())
    print('\\n'.join(visible[:100]) or '(no input files)')
    raise FileNotFoundError(f'{bundle_name} was not found in Kaggle inputs.')

RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
previous = sorted(INPUT_ROOT.rglob('cross_dataset_pilot_results*.zip'))
if previous:
    with zipfile.ZipFile(previous[-1]) as archive:
        archive.extractall(RESULTS_ROOT)
    print('Restored previous pilot output:', previous[-1])

SPLIT_FILE = WORK_ROOT / 'ml-service' / 'protocols' / 'cross_dataset_source_splits.csv'
COHORT_FILE = WORK_ROOT / 'ml-service' / 'protocols' / 'two_class_evaluation_subjects.csv'
EEGNET_RUNNER = WORK_ROOT / 'ml-service' / 'scripts' / 'benchmark_eegnet_cross_dataset.py'
LABRAM_RUNNER = WORK_ROOT / 'ml-service' / 'scripts' / 'benchmark_labram_cross_dataset.py'
assert SPLIT_FILE.is_file() and COHORT_FILE.is_file()
assert EEGNET_RUNNER.is_file() and LABRAM_RUNNER.is_file()
print('Located fixed split manifest and both runners.')
"""
        ),
        code(
            """splits = pd.read_csv(SPLIT_FILE)
display(splits)
assert len(splits) == 2
assert set(splits['direction']) == {
    'mpd-df-to-figshare-driving',
    'figshare-driving-to-mpd-df',
}
assert set(splits['protocol_version']) == {
    'mpd-figshare-zero-shot-source-5validation-v1'
}
counts = dict(zip(splits['source_dataset'], splits['n_training_subjects']))
assert counts == {'mpd-df': 45, 'figshare-driving': 22}
assert (splits['n_validation_subjects'] == 5).all()
cohorts = pd.read_csv(COHORT_FILE)
assert dict(zip(cohorts['dataset'], cohorts['n_eligible'])) == {
    'mpd-df': 47, 'figshare-driving': 19
}

assert len(list((WORK_ROOT / 'data' / 'processed').glob('participant_*/eeg_windows_4ch_5s.npz'))) == 50
assert len(list((WORK_ROOT / 'data' / 'labram_processed').glob('participant_*/eeg_windows_4ch_5s_200hz_uv.npz'))) == 50
assert len(list((WORK_ROOT / 'data' / 'figshare_driving' / 'eegnet_processed').glob('subject_*/*.npz'))) == 62
assert len(list((WORK_ROOT / 'data' / 'figshare_driving' / 'labram_processed').glob('subject_*/*.npz'))) == 62
print('Input audit passed: exact subject/session files and fixed source splits.')
"""
        ),
        markdown(
            """## Official LaBraM environment

Оваа cell го зема точно фиксираниот official LaBraM commit и неговиот pretrained checkpoint. EEGNet нема дополнителен download.
"""
        ),
        code("""%pip install -q timm==0.9.16 einops==0.8.1
"""),
        code(
            """LABRAM_COMMIT = 'c431221e6cfd23dbfa9950e0180682fb322b0548'
LABRAM_REPO = Path('/kaggle/working/LaBraM')
if not (LABRAM_REPO / '.git').is_dir():
    subprocess.run(
        ['git', 'clone', 'https://github.com/935963004/LaBraM.git', str(LABRAM_REPO)],
        check=True,
    )
subprocess.run(['git', '-C', str(LABRAM_REPO), 'checkout', LABRAM_COMMIT], check=True)
CHECKPOINT = LABRAM_REPO / 'checkpoints' / 'labram-base.pth'
assert CHECKPOINT.is_file() and CHECKPOINT.stat().st_size > 90_000_000
print('Official LaBraM commit:', LABRAM_COMMIT)
print('Checkpoint MB:', round(CHECKPOINT.stat().st_size / 1_000_000, 1))
"""
        ),
        code(
            """def snapshot_results():
    temporary = RESULTS_ARCHIVE.with_suffix('.zip.part')
    if temporary.exists():
        temporary.unlink()
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
        for path in sorted(RESULTS_ROOT.rglob('*')):
            if not path.is_file() or path.suffix in {'.pt', '.part'}:
                continue
            archive.write(path, path.relative_to(RESULTS_ROOT).as_posix())
    os.replace(temporary, RESULTS_ARCHIVE)
    print(f'Saved {RESULTS_ARCHIVE} ({RESULTS_ARCHIVE.stat().st_size / 1_000_000:.1f} MB)', flush=True)


def run_parallel_stage(stage_name, commands):
    processes = {}
    logs = {}
    print(f'=== Starting {stage_name} ===', flush=True)
    for source, target, gpu_index, command in commands:
        direction = f'{source}-to-{target}'
        log_path = Path(f'/kaggle/working/{stage_name}_{direction}.log')
        handle = log_path.open('a', encoding='utf-8', buffering=1)
        environment = os.environ.copy()
        environment['CUDA_VISIBLE_DEVICES'] = str(gpu_index)
        process = subprocess.Popen(
            command,
            stdout=handle,
            stderr=subprocess.STDOUT,
            env=environment,
            text=True,
        )
        processes[direction] = process
        logs[direction] = (log_path, handle)
        print(f'Started {stage_name} {direction} on physical GPU {gpu_index}; PID={process.pid}')
    try:
        while any(process.poll() is None for process in processes.values()):
            time.sleep(60)
            for direction, process in processes.items():
                log_path, _ = logs[direction]
                lines = log_path.read_text(encoding='utf-8', errors='replace').splitlines()
                last_line = lines[-1] if lines else '(waiting for first log line)'
                status = 'running' if process.poll() is None else f'exit={process.returncode}'
                print(f'[{stage_name} {direction}] {status}: {last_line}', flush=True)
    finally:
        for _, handle in logs.values():
            handle.close()
        snapshot_results()
    failed = {name: process.returncode for name, process in processes.items() if process.returncode != 0}
    if failed:
        for name in failed:
            log_path, _ = logs[name]
            print(f'--- Last 120 lines: {stage_name} {name} ---')
            print('\\n'.join(log_path.read_text(encoding='utf-8', errors='replace').splitlines()[-120:]))
        raise RuntimeError(f'{stage_name} failed: {failed}')
    print(f'=== {stage_name} completed ===', flush=True)
"""
        ),
        markdown(
            """## 1. EEGNet pilot

GPU 0 ја тренира насоката MPD-DF → Figshare, а GPU 1 истовремено ја тренира обратната насока. На крај се зачувуваат predictions и metrics по секој target subject.
"""
        ),
        code(
            """eegnet_commands = []
for source, target, gpu_index in DIRECTIONS:
    command = [
        sys.executable,
        str(EEGNET_RUNNER),
        '--source-dataset', source,
        '--target-dataset', target,
        '--mpd-data-root', str(WORK_ROOT / 'data' / 'processed'),
        '--figshare-data-root', str(WORK_ROOT / 'data' / 'figshare_driving' / 'eegnet_processed'),
        '--split-file', str(SPLIT_FILE),
        '--evaluation-cohort-file', str(COHORT_FILE),
        '--output-root', str(RESULTS_ROOT / 'eegnet'),
        '--configuration', CONFIGURATION,
        '--seed', str(SEED),
        '--epochs', '20',
        '--patience', '4',
        '--batch-size', '64',
        '--num-workers', '2',
        '--bootstrap-resamples', '10000',
        '--device', 'cuda',
        '--resume',
        '--discard-checkpoint',
    ]
    eegnet_commands.append((source, target, gpu_index, command))
run_parallel_stage('eegnet', eegnet_commands)
"""
        ),
        markdown(
            """## 2. LaBraM pilot

Истите fixed source splits, target subjects, четири канали и seed 42. Големите model checkpoints се бришат откако predictions и metrics се безбедно запишани.
"""
        ),
        code(
            """labram_commands = []
for source, target, gpu_index in DIRECTIONS:
    command = [
        sys.executable,
        str(LABRAM_RUNNER),
        '--source-dataset', source,
        '--target-dataset', target,
        '--mpd-data-root', str(WORK_ROOT / 'data' / 'labram_processed'),
        '--figshare-data-root', str(WORK_ROOT / 'data' / 'figshare_driving' / 'labram_processed'),
        '--split-file', str(SPLIT_FILE),
        '--evaluation-cohort-file', str(COHORT_FILE),
        '--labram-repo', str(LABRAM_REPO),
        '--checkpoint', str(CHECKPOINT),
        '--output-root', str(RESULTS_ROOT / 'labram'),
        '--configuration', CONFIGURATION,
        '--seed', str(SEED),
        '--epochs', '15',
        '--patience', '3',
        '--batch-size', '32',
        '--accumulation-steps', '2',
        '--num-workers', '2',
        '--bootstrap-resamples', '10000',
        '--device', 'cuda',
        '--resume',
        '--discard-checkpoint',
    ]
    labram_commands.append((source, target, gpu_index, command))
run_parallel_stage('labram', labram_commands)
"""
        ),
        code(
            """rows = []
for model_root, model_name in [('eegnet', 'EEGNet'), ('labram', 'LaBraM')]:
    for source, target, _ in DIRECTIONS:
        direction = f'{source}-to-{target}'
        path = (
            RESULTS_ROOT / model_root / direction / f'seed_{SEED}' /
            CONFIGURATION / 'target_summary_ci.csv'
        )
        frame = pd.read_csv(path)
        row = frame.iloc[0].to_dict()
        rows.append({
            'model': model_name,
            'direction': direction,
            'balanced_accuracy_mean': row['balanced_accuracy_mean'],
            'balanced_accuracy_ci95_low': row['balanced_accuracy_ci95_low'],
            'balanced_accuracy_ci95_high': row['balanced_accuracy_ci95_high'],
            'balanced_accuracy_n_valid': row['balanced_accuracy_n_valid'],
            'f1_mean': row['f1_mean'],
            'f1_n_valid': row['f1_n_valid'],
            'sensitivity_mean': row['sensitivity_recall_mean'],
            'sensitivity_n_valid': row['sensitivity_recall_n_valid'],
            'specificity_mean': row['specificity_mean'],
            'specificity_n_valid': row['specificity_n_valid'],
            'roc_auc_mean': row['roc_auc_mean'],
            'roc_auc_n_valid': row['roc_auc_n_valid'],
        })
summary = pd.DataFrame(rows)
display(summary)
assert len(summary) == 4
assert not list(RESULTS_ROOT.rglob('*.pt')), 'Pilot checkpoints should have been discarded.'
snapshot_results()
print('Pilot complete. Download:', RESULTS_ARCHIVE)
"""
        ),
        markdown(
            """## Како ќе одлучиме дали да продолжиме

Ќе ги провериме logs, source-validation threshold-ите, exact target subject counts и повторно ќе ги пресметаме metrics од prediction CSV фајловите. Ако audit-от е чист, истиот protocol ќе го прошириме на `1/2/4 канали × seeds 42/123/2026`.
"""
        ),
    ]
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Saved notebook: {OUTPUT}")


if __name__ == "__main__":
    main()
