"""Generate the resumable full cross-dataset Kaggle notebook."""

from __future__ import annotations

import json
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = (
    REPOSITORY_ROOT
    / "ml-service"
    / "notebooks"
    / "Cross_Dataset_Full_3Configs_3Seeds_T4x2_Kaggle.ipynb"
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
            """# Full zero-shot cross-dataset transfer — EEGNet + LaBraM

Ова е конечниот resumable notebook за:

- модели: **EEGNet** и **LaBraM**;
- насоки: **MPD-DF → Figshare** и **Figshare → MPD-DF**;
- канали: **O1**, **O1-O2**, **C3-C4-O1-O2**;
- seeds: **42, 123, 2026**.

Тоа се вкупно 36 source-training jobs. Секој завршен job се зачувува веднаш и никогаш не се повторува. Ако го додадеш `cross_dataset_pilot_results.zip`, четирите pilot jobs автоматски ќе се прескокнат. Ако сесијата се приближи до безбедносната граница од 9 часа, notebook-от престанува да започнува нови jobs, го зачувува ZIP и завршува нормално. Потоа истиот ZIP се додава како Kaggle input и notebook-от продолжува само со преостанатите jobs.

Пред старт избери **GPU T4 x2**, вклучи **Internet On**, и додај го dataset-от со `cross_dataset_pilot_4ch_seed42_kaggle_bundle.tar`.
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

SEEDS = [42, 123, 2026]
# Priority order: first complete the strongest/common 4-channel comparison.
CONFIGURATIONS = ['C3-C4-O1-O2', 'O1-O2', 'O1']
DIRECTIONS = [
    ('mpd-df', 'figshare-driving'),
    ('figshare-driving', 'mpd-df'),
]
MODELS = ['eegnet', 'labram']
SESSION_STARTED = time.monotonic()
SAFE_SESSION_SECONDS = 9 * 60 * 60

WORK_ROOT = Path('/kaggle/working/cross_dataset_project')
RESULTS_ROOT = Path('/kaggle/working/cross_dataset_full_results')
RESULTS_ARCHIVE = Path('/kaggle/working/cross_dataset_full_results.zip')
print('Planned jobs:', len(SEEDS) * len(CONFIGURATIONS) * len(DIRECTIONS) * len(MODELS))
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
pilot_archives = sorted(INPUT_ROOT.rglob('cross_dataset_pilot_results*.zip'))
full_archives = sorted(INPUT_ROOT.rglob('cross_dataset_full_results*.zip'))
for previous in [*pilot_archives, *full_archives]:
    with zipfile.ZipFile(previous) as archive:
        archive.extractall(RESULTS_ROOT)
    print('Restored completed results:', previous)

SPLIT_FILE = WORK_ROOT / 'ml-service' / 'protocols' / 'cross_dataset_source_splits.csv'
COHORT_FILE = WORK_ROOT / 'ml-service' / 'protocols' / 'two_class_evaluation_subjects.csv'
EEGNET_RUNNER = WORK_ROOT / 'ml-service' / 'scripts' / 'benchmark_eegnet_cross_dataset.py'
LABRAM_RUNNER = WORK_ROOT / 'ml-service' / 'scripts' / 'benchmark_labram_cross_dataset.py'
assert SPLIT_FILE.is_file() and COHORT_FILE.is_file()
assert EEGNET_RUNNER.is_file() and LABRAM_RUNNER.is_file()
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
print('Input audit passed: fixed source splits and exact data files.')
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
    print(f'Checkpoint ZIP updated: {RESULTS_ARCHIVE.stat().st_size / 1_000_000:.1f} MB', flush=True)


def direction_name(source, target):
    return f'{source}-to-{target}'


def summary_path(job):
    model, source, target, configuration, seed = job
    return (
        RESULTS_ROOT / model / direction_name(source, target) /
        f'seed_{seed}' / configuration / 'target_summary_ci.csv'
    )


def job_is_complete(job):
    path = summary_path(job)
    if not path.is_file():
        return False
    try:
        row = pd.read_csv(path).iloc[0]
    except Exception:
        return False
    target = job[2]
    expected = 19 if target == 'figshare-driving' else 47
    return (
        row.get('evaluation_subject_rule') == 'both-classes-only'
        and int(row.get('target_subjects', -1)) == expected
    )


def job_label(job):
    model, source, target, configuration, seed = job
    return f'{model}__{source}-to-{target}__{configuration}__seed-{seed}'


def command_for(job):
    model, source, target, configuration, seed = job
    common = [
        '--source-dataset', source,
        '--target-dataset', target,
        '--split-file', str(SPLIT_FILE),
        '--evaluation-cohort-file', str(COHORT_FILE),
        '--configuration', configuration,
        '--seed', str(seed),
        '--num-workers', '2',
        '--bootstrap-resamples', '10000',
        '--device', 'cuda',
        '--resume',
        '--discard-checkpoint',
    ]
    if model == 'eegnet':
        return [
            sys.executable, str(EEGNET_RUNNER),
            '--mpd-data-root', str(WORK_ROOT / 'data' / 'processed'),
            '--figshare-data-root', str(WORK_ROOT / 'data' / 'figshare_driving' / 'eegnet_processed'),
            '--output-root', str(RESULTS_ROOT / 'eegnet'),
            '--epochs', '20', '--patience', '4', '--batch-size', '64',
            *common,
        ]
    return [
        sys.executable, str(LABRAM_RUNNER),
        '--mpd-data-root', str(WORK_ROOT / 'data' / 'labram_processed'),
        '--figshare-data-root', str(WORK_ROOT / 'data' / 'figshare_driving' / 'labram_processed'),
        '--labram-repo', str(LABRAM_REPO),
        '--checkpoint', str(CHECKPOINT),
        '--output-root', str(RESULTS_ROOT / 'labram'),
        '--epochs', '15', '--patience', '3', '--batch-size', '32',
        '--accumulation-steps', '2',
        *common,
    ]


def run_resumable_queue(jobs):
    pending = [job for job in jobs if not job_is_complete(job)]
    already_complete = len(jobs) - len(pending)
    print(f'Already complete: {already_complete}/{len(jobs)}; pending: {len(pending)}')
    active = {}
    free_gpus = [0, 1]
    failures = []
    stopped_for_time = False
    while pending or active:
        while free_gpus and pending and not failures:
            elapsed = time.monotonic() - SESSION_STARTED
            if elapsed >= SAFE_SESSION_SECONDS:
                stopped_for_time = True
                break
            gpu = free_gpus.pop(0)
            job = pending.pop(0)
            label = job_label(job)
            log_path = Path('/kaggle/working') / f'{label}.log'
            handle = log_path.open('a', encoding='utf-8', buffering=1)
            environment = os.environ.copy()
            environment['CUDA_VISIBLE_DEVICES'] = str(gpu)
            process = subprocess.Popen(
                command_for(job), stdout=handle, stderr=subprocess.STDOUT,
                env=environment, text=True,
            )
            active[gpu] = (process, job, log_path, handle)
            print(f'Started GPU {gpu}: {label}; PID={process.pid}', flush=True)
        if not active:
            break
        time.sleep(30)
        for gpu, (process, job, log_path, handle) in list(active.items()):
            if process.poll() is None:
                lines = log_path.read_text(encoding='utf-8', errors='replace').splitlines()
                print(f'[GPU {gpu}] {job_label(job)}: {lines[-1] if lines else "starting"}', flush=True)
                continue
            handle.close()
            del active[gpu]
            free_gpus.append(gpu)
            free_gpus.sort()
            if process.returncode != 0:
                failures.append(job)
                lines = log_path.read_text(encoding='utf-8', errors='replace').splitlines()
                print('\\n'.join(lines[-120:]))
                print(f'FAILED: {job_label(job)}', flush=True)
            else:
                if not summary_path(job).is_file():
                    failures.append(job)
                    print(f'FAILED: missing summary for {job_label(job)}', flush=True)
                else:
                    print(f'Completed: {job_label(job)}', flush=True)
            snapshot_results()
        if failures:
            # Let an already-running job finish safely, but do not start more work.
            pending = []
        if stopped_for_time and not active:
            break
    if failures:
        raise RuntimeError('Failed jobs: ' + ', '.join(job_label(job) for job in failures))
    return stopped_for_time
"""
        ),
        markdown(
            """## Dynamic two-GPU queue

Завршените pilot/full jobs прво се откриваат и прескокнуваат. Редоследот е 4, па 2, па 1 канал; во секоја конфигурација се комплетираат трите seeds. Слободното GPU веднаш го зема следниот job, така што не чека побавната насока.
"""
        ),
        code(
            """jobs = []
for configuration in CONFIGURATIONS:
    for seed in SEEDS:
        for model in MODELS:
            for source, target in DIRECTIONS:
                jobs.append((model, source, target, configuration, seed))

stopped_for_time = run_resumable_queue(jobs)
snapshot_results()
print('Stopped safely for session limit:', stopped_for_time)
"""
        ),
        code(
            """rows = []
for job in jobs:
    path = summary_path(job)
    if not path.is_file():
        continue
    model, source, target, configuration, seed = job
    row = pd.read_csv(path).iloc[0]
    rows.append({
        'model': model,
        'direction': direction_name(source, target),
        'configuration': configuration,
        'seed': seed,
        'balanced_accuracy_mean': row['balanced_accuracy_mean'],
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
available = pd.DataFrame(rows)
display(available)
print(f'Completed jobs: {len(available)}/36')
assert not list(RESULTS_ROOT.rglob('*.pt')), 'Large checkpoints should have been discarded.'
snapshot_results()
if len(available) == 36:
    print('FULL TRAINING COMPLETE. Download:', RESULTS_ARCHIVE)
else:
    print('Partial but safely saved. Download the ZIP, add it as a Kaggle input, and rerun this same notebook.')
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
