"""Generate the dual-GPU Kaggle notebook for Figshare EEGNet LOSO."""

from __future__ import annotations

import json
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = (
    REPOSITORY_ROOT
    / "ml-service"
    / "notebooks"
    / "Figshare_EEGNet_27Subjects_2Seeds_T4x2_Kaggle.ipynb"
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
            """# EEGNet — Figshare driving 27-subject LOSO, 2 seeds on T4×2

Овој notebook ги тренира конфигурациите **O1**, **O1-O2** и **C3-C4-O1-O2** со seeds **42** и **123**. GPU 0 го извршува seed 42, а GPU 1 seed 123. Секој од 27 LOSO folds користи 21 training subjects, 5 validation subjects и 1 unseen test subject. Normalization, early stopping и threshold selection користат само training/validation data.

Пред старт избери **Settings → Accelerator → GPU T4 x2** и додај private Kaggle Dataset што го содржи `figshare_eegnet_loso_2seeds_kaggle_bundle.tar`. Notebook-от е resumable: за продолжување додај го претходниот `figshare_eegnet_results.zip` како input.
"""
        ),
        code(
            """from pathlib import Path
import os
import shutil
import subprocess
import sys
import time

SEED_GPU = {42: 0, 123: 1}
CONFIGURATIONS = ['O1', 'O1-O2', 'C3-C4-O1-O2']
EPOCHS = 20
PATIENCE = 4
BATCH_SIZE = 64
NUM_WORKERS = 2
BOOTSTRAP_RESAMPLES = 10_000
AUTOSAVE_SECONDS = 10 * 60

WORK_ROOT = Path('/kaggle/working/figshare_eegnet_project')
RESULTS_ROOT = Path('/kaggle/working/figshare_eegnet_results')
RESULTS_ARCHIVE = Path('/kaggle/working/figshare_eegnet_results.zip')
print('Planned parallel workers:', SEED_GPU)
print('Configurations:', CONFIGURATIONS)
"""
        ),
        code(
            """import torch
import numpy as np
import pandas as pd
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
bundle_candidates = sorted(INPUT_ROOT.rglob('figshare_eegnet_loso_2seeds_kaggle_bundle.tar'))
expanded_candidates = [
    metadata.parent
    for metadata in INPUT_ROOT.rglob('bundle_metadata.json')
    if (metadata.parent / 'data' / 'figshare_driving' / 'eegnet_processed').is_dir()
    and (metadata.parent / 'ml-service' / 'scripts' / 'benchmark_eegnet_figshare_loso.py').is_file()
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
    raise FileNotFoundError('The Figshare EEGNet Kaggle bundle was not found.')

RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
previous_archives = sorted(INPUT_ROOT.rglob('figshare_eegnet_results*.zip'))
if previous_archives:
    shutil.unpack_archive(str(previous_archives[-1]), str(RESULTS_ROOT))
    print('Restored previous results:', previous_archives[-1])

DATA_ROOT = WORK_ROOT / 'data' / 'figshare_driving' / 'eegnet_processed'
SPLIT_FILE = WORK_ROOT / 'results' / 'figshare_driving_loso_5val_27subjects' / 'loso_splits.csv'
RUNNER = WORK_ROOT / 'ml-service' / 'scripts' / 'benchmark_eegnet_figshare_loso.py'
AGGREGATOR = WORK_ROOT / 'ml-service' / 'scripts' / 'aggregate_figshare_eegnet_seeds.py'
assert RUNNER.is_file() and AGGREGATOR.is_file() and SPLIT_FILE.is_file()
assert len(list(DATA_ROOT.glob('subject_*/*.npz'))) == 62
print('Verified 62 sessions, fixed split manifest, runner, and aggregator.')
"""
        ),
        code(
            """splits = pd.read_csv(SPLIT_FILE)
display(splits.head())
assert len(splits) == 27
assert splits['test_subject'].nunique() == 27
assert (splits['n_training_subjects'] == 21).all()
assert (splits['n_validation_subjects'] == 5).all()
assert (splits['protocol_version'] == 'figshare-driving-loso-5validation-threshold-v1').all()
assert (splits['validation_alert_windows'] >= 100).all()
assert (splits['validation_fatigue_windows'] >= 100).all()
print('Split validation passed: 21 train + 5 validation + 1 unseen test.')
"""
        ),
        markdown(
            """## Parallel training

Двата seed процеси работат паралелно, по еден на секое GPU. Последната линија од секој log се прикажува секоја минута. `figshare_eegnet_results.zip` се обновува на секои 10 минути и на крајот.
"""
        ),
        code(
            """def snapshot_results():
    temporary_base = Path('/kaggle/working/figshare_eegnet_results_snapshot')
    temporary_zip = Path(str(temporary_base) + '.zip')
    if temporary_zip.exists():
        temporary_zip.unlink()
    shutil.make_archive(str(temporary_base), 'zip', root_dir=RESULTS_ROOT)
    os.replace(temporary_zip, RESULTS_ARCHIVE)
    print(
        f'Autosave updated: {RESULTS_ARCHIVE} '
        f'({RESULTS_ARCHIVE.stat().st_size / 1_000_000:.1f} MB)',
        flush=True,
    )


processes = {}
logs = {}
for seed, gpu_index in SEED_GPU.items():
    log_path = Path(f'/kaggle/working/eegnet_seed_{seed}.log')
    log_handle = log_path.open('a', encoding='utf-8', buffering=1)
    command = [
        sys.executable,
        str(RUNNER),
        '--data-root', str(DATA_ROOT),
        '--split-file', str(SPLIT_FILE),
        '--output-root', str(RESULTS_ROOT),
        '--configurations', *CONFIGURATIONS,
        '--epochs', str(EPOCHS),
        '--patience', str(PATIENCE),
        '--batch-size', str(BATCH_SIZE),
        '--num-workers', str(NUM_WORKERS),
        '--bootstrap-resamples', str(BOOTSTRAP_RESAMPLES),
        '--seed', str(seed),
        '--quality', 'all',
        '--device', 'cuda',
        '--resume',
    ]
    environment = os.environ.copy()
    environment['CUDA_VISIBLE_DEVICES'] = str(gpu_index)
    process = subprocess.Popen(
        command,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        env=environment,
        text=True,
    )
    processes[seed] = process
    logs[seed] = (log_path, log_handle)
    print(f'Started seed {seed} on physical GPU {gpu_index}; PID={process.pid}')

last_snapshot = time.monotonic()
try:
    while any(process.poll() is None for process in processes.values()):
        time.sleep(60)
        for seed, process in processes.items():
            log_path, _ = logs[seed]
            lines = log_path.read_text(encoding='utf-8', errors='replace').splitlines()
            last_line = lines[-1] if lines else '(waiting for first log line)'
            status = 'running' if process.poll() is None else f'exit={process.returncode}'
            print(f'[seed {seed}] {status}: {last_line}', flush=True)
        if time.monotonic() - last_snapshot >= AUTOSAVE_SECONDS:
            snapshot_results()
            last_snapshot = time.monotonic()
finally:
    for _, handle in logs.values():
        handle.close()
    snapshot_results()

failed = {seed: process.returncode for seed, process in processes.items() if process.returncode != 0}
if failed:
    for seed in failed:
        log_path, _ = logs[seed]
        print(f'--- Last 100 lines for failed seed {seed} ---')
        print('\\n'.join(log_path.read_text(encoding='utf-8', errors='replace').splitlines()[-100:]))
    raise RuntimeError(f'One or more seed workers failed: {failed}')
print('Both seed workers completed successfully.')
"""
        ),
        code(
            """COMBINED_ROOT = RESULTS_ROOT / 'combined_2seeds'
subprocess.run(
    [
        sys.executable,
        str(AGGREGATOR),
        '--results-root', str(RESULTS_ROOT),
        '--output-dir', str(COMBINED_ROOT),
        '--seeds', '42', '123',
        '--bootstrap-resamples', str(BOOTSTRAP_RESAMPLES),
    ],
    check=True,
)
snapshot_results()

summary_path = COMBINED_ROOT / 'loso_summary_ci_2seeds.csv'
summary = pd.read_csv(summary_path)
columns = [
    'model', 'configuration', 'n_seeds', 'folds',
    'balanced_accuracy_mean', 'balanced_accuracy_ci95_low',
    'balanced_accuracy_ci95_high', 'f1_mean',
    'sensitivity_recall_mean', 'specificity_mean', 'roc_auc_mean',
]
display(summary[columns])
print('Final download:', RESULTS_ARCHIVE)
print('Archive MB:', round(RESULTS_ARCHIVE.stat().st_size / 1_000_000, 1))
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
