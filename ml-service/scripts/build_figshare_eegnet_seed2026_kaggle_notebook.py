"""Generate the Kaggle notebook for the third Figshare EEGNet seed."""

from __future__ import annotations

import json
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = (
    REPOSITORY_ROOT
    / "ml-service"
    / "notebooks"
    / "Figshare_EEGNet_27Subjects_Seed2026_Kaggle.ipynb"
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
            """# EEGNet — Figshare LOSO, third seed 2026

Овој notebook го довршува EEGNet benchmark-от со **seed 2026** за **O1**, **O1-O2** и **C3-C4-O1-O2**. Ги користи истите 27 LOSO folds: 21 training subjects, 5 validation subjects и 1 unseen test subject. Normalization користи само training data; early stopping и threshold selection користат само validation data.

Пред старт додај ги како Kaggle inputs:

1. dataset-от со `figshare_eegnet_loso_2seeds_kaggle_bundle.tar` што веќе го користеше;
2. output-от од претходниот notebook или dataset што го содржи `figshare_eegnet_results.zip` со seeds 42 и 123.

Избери **Accelerator → GPU**. Едно T4 GPU е доволно; T4×2 исто работи. На крај се создава `figshare_eegnet_results_3seeds.zip` со сите три seeds и финалните subject-level 95% CI.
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

SEED = 2026
CONFIGURATIONS = ['O1', 'O1-O2', 'C3-C4-O1-O2']
EPOCHS = 20
PATIENCE = 4
BATCH_SIZE = 64
NUM_WORKERS = 2
BOOTSTRAP_RESAMPLES = 10_000
AUTOSAVE_SECONDS = 10 * 60

WORK_ROOT = Path('/kaggle/working/figshare_eegnet_project')
RESULTS_ROOT = Path('/kaggle/working/figshare_eegnet_results')
RESULTS_ARCHIVE = Path('/kaggle/working/figshare_eegnet_results_3seeds.zip')

print('Seed:', SEED)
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
if not torch.cuda.is_available():
    raise RuntimeError('Select a Kaggle GPU accelerator before running.')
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
    raise FileNotFoundError(
        'Bundle not found. Add the same Figshare EEGNet Kaggle Dataset used previously.'
    )


def contains_first_two_seeds(path):
    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
        return (
            any('seed_42' in Path(name).parts for name in names)
            and any('seed_123' in Path(name).parts for name in names)
        )
    except zipfile.BadZipFile:
        return False


RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

# Kaggle can expose an uploaded ZIP either as the original archive or as an
# already-expanded directory tree. Accept both forms.
expanded_results = sorted(
    {
        seed_dir.parent
        for seed_dir in INPUT_ROOT.rglob('seed_42')
        if seed_dir.is_dir()
        and (seed_dir.parent / 'seed_123').is_dir()
        and (seed_dir / 'O1' / 'loso_fold_metrics.csv').is_file()
        and (seed_dir.parent / 'seed_123' / 'O1' / 'loso_fold_metrics.csv').is_file()
    },
    key=str,
)
previous_archives = sorted(
    path for path in INPUT_ROOT.rglob('*.zip') if contains_first_two_seeds(path)
)

if expanded_results:
    previous_results_root = expanded_results[-1]
    shutil.copytree(previous_results_root, RESULTS_ROOT, dirs_exist_ok=True)
    print('Restored expanded seeds 42 and 123 from:', previous_results_root)
elif previous_archives:
    previous_archive = previous_archives[-1]
    shutil.unpack_archive(str(previous_archive), str(RESULTS_ROOT))
    print('Restored seeds 42 and 123 from ZIP:', previous_archive)
else:
    visible = sorted(str(path.relative_to(INPUT_ROOT)) for path in INPUT_ROOT.rglob('*'))
    print('Visible result-related inputs:')
    print('\\n'.join(name for name in visible if 'seed' in name.lower())[:5000])
    raise FileNotFoundError(
        'Previous results with seed_42 and seed_123 were not found in ZIP or '
        'expanded form. Add the output of the first EEGNet notebook as input.'
    )

DATA_ROOT = WORK_ROOT / 'data' / 'figshare_driving' / 'eegnet_processed'
SPLIT_FILE = WORK_ROOT / 'results' / 'figshare_driving_loso_5val_27subjects' / 'loso_splits.csv'
RUNNER = WORK_ROOT / 'ml-service' / 'scripts' / 'benchmark_eegnet_figshare_loso.py'
AGGREGATOR = WORK_ROOT / 'ml-service' / 'scripts' / 'aggregate_figshare_eegnet_seeds.py'
assert RUNNER.is_file() and AGGREGATOR.is_file() and SPLIT_FILE.is_file()
assert len(list(DATA_ROOT.glob('subject_*/*.npz'))) == 62

for seed in (42, 123):
    for configuration in CONFIGURATIONS:
        metrics = RESULTS_ROOT / f'seed_{seed}' / configuration / 'loso_fold_metrics.csv'
        rows = pd.read_csv(metrics)
        assert len(rows) == 27 and rows['test_subject'].nunique() == 27
        assert set(rows['seed'].astype(int)) == {seed}
print('Verified complete previous results: 27 folds × 3 configurations × 2 seeds.')
"""
        ),
        code(
            """splits = pd.read_csv(SPLIT_FILE)
assert len(splits) == 27
assert splits['test_subject'].nunique() == 27
assert (splits['n_training_subjects'] == 21).all()
assert (splits['n_validation_subjects'] == 5).all()
assert (splits['protocol_version'] == 'figshare-driving-loso-5validation-threshold-v1').all()
print('Split validation passed: 21 train + 5 validation + 1 unseen test.')
display(splits.head())
"""
        ),
        markdown(
            """## Training seed 2026

Сите три channel-конфигурации се извршуваат последователно на GPU 0. Секој завршен fold веднаш ги зачувува metrics, predictions и model. ZIP архивата се обновува на секои 10 минути и notebook-от поддржува продолжување со `--resume`.
"""
        ),
        code(
            """def snapshot_results():
    temporary_base = Path('/kaggle/working/figshare_eegnet_results_3seeds_snapshot')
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


snapshot_results()
log_path = Path('/kaggle/working/eegnet_seed_2026.log')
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
    '--seed', str(SEED),
    '--quality', 'all',
    '--device', 'cuda',
    '--resume',
]
environment = os.environ.copy()
environment['CUDA_VISIBLE_DEVICES'] = '0'

with log_path.open('a', encoding='utf-8', buffering=1) as log_handle:
    process = subprocess.Popen(
        command,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        env=environment,
        text=True,
    )
    print(f'Started seed 2026 on GPU 0; PID={process.pid}')
    last_snapshot = time.monotonic()
    while process.poll() is None:
        time.sleep(60)
        lines = log_path.read_text(encoding='utf-8', errors='replace').splitlines()
        print('[seed 2026] running:', lines[-1] if lines else '(waiting)', flush=True)
        if time.monotonic() - last_snapshot >= AUTOSAVE_SECONDS:
            snapshot_results()
            last_snapshot = time.monotonic()

snapshot_results()
if process.returncode != 0:
    lines = log_path.read_text(encoding='utf-8', errors='replace').splitlines()
    print('\\n'.join(lines[-100:]))
    raise RuntimeError(f'Seed 2026 worker failed with exit code {process.returncode}')
print('Seed 2026 completed successfully.')
"""
        ),
        code(
            """for configuration in CONFIGURATIONS:
    metrics = RESULTS_ROOT / 'seed_2026' / configuration / 'loso_fold_metrics.csv'
    rows = pd.read_csv(metrics)
    assert len(rows) == 27 and rows['test_subject'].nunique() == 27
    assert set(rows['seed'].astype(int)) == {2026}

for configuration in CONFIGURATIONS:
    reference = pd.read_csv(
        RESULTS_ROOT / 'seed_42' / configuration / 'loso_fold_metrics.csv'
    ).sort_values('test_subject')
    for seed in (123, 2026):
        candidate = pd.read_csv(
            RESULTS_ROOT / f'seed_{seed}' / configuration / 'loso_fold_metrics.csv'
        ).sort_values('test_subject')
        assert reference['test_subject'].tolist() == candidate['test_subject'].tolist()
        assert reference['training_subjects'].tolist() == candidate['training_subjects'].tolist()
        assert reference['validation_subjects'].tolist() == candidate['validation_subjects'].tolist()
print('Verified seed 2026 and identical folds across all configurations and seeds.')
"""
        ),
        code(
            """COMBINED_ROOT = RESULTS_ROOT / 'combined_3seeds'
subprocess.run(
    [
        sys.executable,
        str(AGGREGATOR),
        '--results-root', str(RESULTS_ROOT),
        '--output-dir', str(COMBINED_ROOT),
        '--seeds', '42', '123', '2026',
        '--bootstrap-resamples', str(BOOTSTRAP_RESAMPLES),
    ],
    check=True,
)

# The already-uploaded bundle may contain the earlier aggregator whose output
# filename said "2seeds" even when three seeds were supplied. The contents are
# correct; normalize the filename here for clarity.
for old_path in COMBINED_ROOT.rglob('loso_summary_ci_2seeds.csv'):
    new_path = old_path.with_name('loso_summary_ci_3seeds.csv')
    old_path.replace(new_path)

summary_path = COMBINED_ROOT / 'loso_summary_ci_3seeds.csv'
summary = pd.read_csv(summary_path)
assert set(summary['n_seeds'].astype(int)) == {1, 3}
model_summary = summary[summary['model'] == 'EEGNet-8,2']
assert set(model_summary['seeds']) == {'42;123;2026'}
assert (model_summary['folds'] == 27).all()

snapshot_results()
columns = [
    'model', 'configuration', 'n_seeds', 'folds',
    'balanced_accuracy_mean', 'balanced_accuracy_ci95_low',
    'balanced_accuracy_ci95_high', 'f1_mean',
    'sensitivity_recall_mean', 'specificity_mean', 'roc_auc_mean',
]
display(summary[columns])
print('FINAL DOWNLOAD:', RESULTS_ARCHIVE)
print('Archive MB:', round(RESULTS_ARCHIVE.stat().st_size / 1_000_000, 1))
"""
        ),
        markdown(
            """## Готово

Од десната страна отвори **Output** и преземи `figshare_eegnet_results_3seeds.zip`. Архивата содржи 243 EEGNet folds: 27 subjects × 3 configurations × 3 seeds, per-window predictions, checkpoints и `combined_3seeds/loso_summary_ci_3seeds.csv`.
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
