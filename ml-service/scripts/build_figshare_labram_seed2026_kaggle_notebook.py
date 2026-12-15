"""Generate the dual-GPU Figshare LaBraM seed-2026 Kaggle notebook."""

from __future__ import annotations

import json
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = (
    REPOSITORY_ROOT
    / "ml-service"
    / "notebooks"
    / "Figshare_LaBraM_27Subjects_Seed2026_T4x2_Kaggle.ipynb"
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
            """# LaBraM — Figshare driving LOSO, third seed 2026 on T4×2

Овој notebook го довршува LaBraM benchmark-от со **seed 2026** за **O1**, **O1-O2** и **C3-C4-O1-O2**. За секоја конфигурација, GPU 0 ги обработува folds 1–14, а GPU 1 folds 15–27. Се користи истиот фиксен protocol: 21 training subjects, 5 validation subjects и 1 unseen test subject.

Notebook-от прво ги вчитува и проверува резултатите од seeds 42 и 123, потоа тренира само seed 2026 и на крај создава subject-level просек и 95% CI преку сите три seeds.

Пред старт додај:

1. истиот private Dataset со `figshare_labram_loso_2seeds_kaggle_bundle.tar`;
2. претходниот output/dataset со `figshare_labram_results_2seeds.zip`;
3. избери **GPU T4 x2** и постави **Internet → On**;
4. избери **Save Version → Save & Run All**.

Конечниот излез е `figshare_labram_results_3seeds.zip`. Големите fold checkpoints повторно се отстрануваат откако predictions и metrics се зачувани.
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
GPU_FOLDS = {
    0: list(range(1, 15)),
    1: list(range(15, 28)),
}
EPOCHS = 15
PATIENCE = 3
BATCH_SIZE = 32
ACCUMULATION_STEPS = 2
NUM_WORKERS = 1
BOOTSTRAP_RESAMPLES = 10_000
AUTOSAVE_SECONDS = 10 * 60

WORK_ROOT = Path('/kaggle/working/figshare_labram_project')
RESULTS_ROOT = Path('/kaggle/working/figshare_labram_results')
RESULTS_ARCHIVE = Path('/kaggle/working/figshare_labram_results_3seeds.zip')
WORKER_ROOTS = {
    gpu: Path(f'/kaggle/working/figshare_labram_seed2026_gpu{gpu}')
    for gpu in GPU_FOLDS
}
print('Seed:', SEED)
print('Configurations:', CONFIGURATIONS)
print('GPU fold queues:', GPU_FOLDS)
"""
        ),
        code(
            """INPUT_ROOT = Path('/kaggle/input')
bundle_candidates = sorted(INPUT_ROOT.rglob('figshare_labram_loso_2seeds_kaggle_bundle.tar'))
expanded_bundles = [
    metadata.parent
    for metadata in INPUT_ROOT.rglob('bundle_metadata.json')
    if (metadata.parent / 'data' / 'figshare_driving' / 'labram_processed').is_dir()
    and (metadata.parent / 'ml-service' / 'scripts' / 'benchmark_labram_figshare_loso.py').is_file()
    and (metadata.parent / 'results' / 'figshare_driving_loso_5val_27subjects' / 'loso_splits.csv').is_file()
]
if expanded_bundles:
    WORK_ROOT = expanded_bundles[0]
    print('Using Kaggle-expanded bundle:', WORK_ROOT)
elif bundle_candidates:
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    subprocess.run(['tar', '-xf', str(bundle_candidates[0]), '-C', str(WORK_ROOT)], check=True)
    print('Bundle extracted:', bundle_candidates[0])
else:
    raise FileNotFoundError('The Figshare LaBraM Kaggle bundle was not found.')


def archive_contains_previous_seeds(path):
    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
        return (
            any(
                name.endswith('seed_42/O1/test_subject_metrics_all_folds.csv')
                for name in names
            )
            and any(
                name.endswith('seed_123/O1/test_subject_metrics_all_folds.csv')
                for name in names
            )
        )
    except zipfile.BadZipFile:
        return False


RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
expanded_results = sorted(
    {
        seed_dir.parent
        for seed_dir in INPUT_ROOT.rglob('seed_42')
        if seed_dir.is_dir()
        and (seed_dir / 'O1' / 'test_subject_metrics_all_folds.csv').is_file()
        and (seed_dir.parent / 'seed_123' / 'O1' / 'test_subject_metrics_all_folds.csv').is_file()
    },
    key=str,
)
previous_archives = sorted(
    path for path in INPUT_ROOT.rglob('*.zip') if archive_contains_previous_seeds(path)
)
if expanded_results:
    shutil.copytree(expanded_results[-1], RESULTS_ROOT, dirs_exist_ok=True)
    print('Restored expanded seeds 42/123 from:', expanded_results[-1])
elif previous_archives:
    shutil.unpack_archive(str(previous_archives[-1]), str(RESULTS_ROOT))
    print('Restored seeds 42/123 from ZIP:', previous_archives[-1])
else:
    visible = sorted(str(path.relative_to(INPUT_ROOT)) for path in INPUT_ROOT.rglob('*'))
    print('Visible seed-related inputs:')
    print('\\n'.join(name for name in visible if 'seed' in name.lower())[:5000])
    raise FileNotFoundError(
        'Previous LaBraM results with seed_42 and seed_123 were not found.'
    )

DATA_ROOT = WORK_ROOT / 'data' / 'figshare_driving' / 'labram_processed'
SPLIT_FILE = WORK_ROOT / 'results' / 'figshare_driving_loso_5val_27subjects' / 'loso_splits.csv'
RUNNER = WORK_ROOT / 'ml-service' / 'scripts' / 'benchmark_labram_figshare_loso.py'
AGGREGATOR = WORK_ROOT / 'ml-service' / 'scripts' / 'aggregate_figshare_labram_seeds.py'
assert RUNNER.is_file() and AGGREGATOR.is_file() and SPLIT_FILE.is_file()
assert len(list(DATA_ROOT.glob('subject_*/*.npz'))) == 62
print('Verified bundle and restored previous results.')
"""
        ),
        code(
            """import torch
import pandas as pd

print('Python:', sys.version)
print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
print('GPU count:', torch.cuda.device_count())
for index in range(torch.cuda.device_count()):
    print(index, torch.cuda.get_device_name(index))
if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
    raise RuntimeError('Select Kaggle Accelerator = GPU T4 x2 before running.')

splits = pd.read_csv(SPLIT_FILE)
assert len(splits) == 27 and splits['test_subject'].nunique() == 27
assert (splits['n_training_subjects'] == 21).all()
assert (splits['n_validation_subjects'] == 5).all()
assert (splits['protocol_version'] == 'figshare-driving-loso-5validation-threshold-v1').all()

reference_signature = None
for seed in (42, 123):
    for configuration in CONFIGURATIONS:
        metrics_path = RESULTS_ROOT / f'seed_{seed}' / configuration / 'test_subject_metrics_all_folds.csv'
        metrics = pd.read_csv(metrics_path)
        assert len(metrics) == 27 and metrics['test_subject'].nunique() == 27
        assert set(metrics['seed'].astype(int)) == {seed}
        signature = metrics.sort_values('test_subject')[
            ['test_subject', 'training_subjects', 'validation_subjects']
        ].astype(str).to_records(index=False).tolist()
        if reference_signature is None:
            reference_signature = signature
        else:
            assert signature == reference_signature
print('Verified complete previous results: 27 folds × 3 configurations × 2 seeds.')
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
        markdown(
            """## Parallel seed-2026 training

За секоја channel-конфигурација, 27 folds се поделени меѓу двете GPU. Завршените folds се копираат во централниот results директориум секоја минута, а resumable ZIP се обновува на секои 10 минути.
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
    print(
        f'Autosave updated: {RESULTS_ARCHIVE} '
        f'({RESULTS_ARCHIVE.stat().st_size / 1_000_000:.1f} MB)',
        flush=True,
    )


def central_fold(configuration, fold):
    return RESULTS_ROOT / f'seed_{SEED}' / configuration / f'fold_{fold:02d}'


def worker_fold(gpu, configuration, fold):
    return WORKER_ROOTS[gpu] / f'seed_{SEED}' / configuration / f'fold_{fold:02d}'


def copy_completed_fold(source, destination):
    if not (source / 'test_subject_metrics.csv').is_file():
        return False
    for path in source.rglob('*'):
        if not path.is_file() or path.suffix in {'.pt', '.part'}:
            continue
        target = destination / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    return True


def restore_completed_to_workers(configuration):
    for gpu, folds in GPU_FOLDS.items():
        for fold in folds:
            source = central_fold(configuration, fold)
            destination = worker_fold(gpu, configuration, fold)
            if (source / 'test_subject_metrics.csv').is_file():
                shutil.copytree(source, destination, dirs_exist_ok=True)


def merge_completed_to_central(configuration):
    copied = 0
    for gpu, folds in GPU_FOLDS.items():
        for fold in folds:
            if copy_completed_fold(
                worker_fold(gpu, configuration, fold),
                central_fold(configuration, fold),
            ):
                copied += 1
    return copied


def command_for(gpu, configuration):
    return [
        sys.executable,
        str(RUNNER),
        '--data-root', str(DATA_ROOT),
        '--split-file', str(SPLIT_FILE),
        '--labram-repo', str(LABRAM_REPO),
        '--checkpoint', str(CHECKPOINT),
        '--output-root', str(WORKER_ROOTS[gpu]),
        '--configuration', configuration,
        '--folds', *[str(fold) for fold in GPU_FOLDS[gpu]],
        '--epochs', str(EPOCHS),
        '--patience', str(PATIENCE),
        '--batch-size', str(BATCH_SIZE),
        '--accumulation-steps', str(ACCUMULATION_STEPS),
        '--num-workers', str(NUM_WORKERS),
        '--bootstrap-resamples', str(BOOTSTRAP_RESAMPLES),
        '--seed', str(SEED),
        '--device', 'cuda',
        '--resume',
        '--discard-best-checkpoint',
    ]


def run_configuration(configuration):
    print(f'\\n===== Starting {configuration} =====', flush=True)
    restore_completed_to_workers(configuration)
    processes = {}
    logs = {}
    for gpu in GPU_FOLDS:
        log_path = Path(f'/kaggle/working/labram_seed2026_{configuration}_gpu{gpu}.log')
        log_handle = log_path.open('a', encoding='utf-8', buffering=1)
        environment = os.environ.copy()
        environment['CUDA_VISIBLE_DEVICES'] = str(gpu)
        process = subprocess.Popen(
            command_for(gpu, configuration),
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            env=environment,
            text=True,
        )
        processes[gpu] = process
        logs[gpu] = (log_path, log_handle)
        print(f'Started {configuration} on physical GPU {gpu}; PID={process.pid}')

    last_snapshot = time.monotonic()
    try:
        while any(process.poll() is None for process in processes.values()):
            time.sleep(60)
            completed = merge_completed_to_central(configuration)
            for gpu, process in processes.items():
                log_path, _ = logs[gpu]
                lines = log_path.read_text(encoding='utf-8', errors='replace').splitlines()
                status = 'running' if process.poll() is None else f'exit={process.returncode}'
                print(f'[{configuration} GPU {gpu}] {status}: {lines[-1] if lines else "(waiting)"}', flush=True)
            print(f'[{configuration}] centrally saved folds: {completed}/27', flush=True)
            if time.monotonic() - last_snapshot >= AUTOSAVE_SECONDS:
                snapshot_results()
                last_snapshot = time.monotonic()
    finally:
        for _, handle in logs.values():
            handle.close()

    merge_completed_to_central(configuration)
    failed = {gpu: process.returncode for gpu, process in processes.items() if process.returncode != 0}
    if failed:
        for gpu in failed:
            log_path, _ = logs[gpu]
            print(f'--- Last 100 lines for failed GPU {gpu} ---')
            print('\\n'.join(log_path.read_text(encoding='utf-8', errors='replace').splitlines()[-100:]))
        raise RuntimeError(f'{configuration} workers failed: {failed}')

    run_dir = RESULTS_ROOT / f'seed_{SEED}' / configuration
    completed = list(run_dir.glob('fold_*/test_subject_metrics.csv'))
    assert len(completed) == 27, f'{configuration}: expected 27 folds, found {len(completed)}'

    # Let the runner create the one-seed combined summary from the merged folds.
    summary_command = command_for(0, configuration)
    output_index = summary_command.index('--output-root') + 1
    folds_index = summary_command.index('--folds')
    epochs_index = summary_command.index('--epochs')
    summary_command[output_index] = str(RESULTS_ROOT)
    summary_command = summary_command[:folds_index] + ['--folds', '1'] + summary_command[epochs_index:]
    environment = os.environ.copy()
    environment['CUDA_VISIBLE_DEVICES'] = '0'
    subprocess.run(summary_command, check=True, env=environment)
    assert (run_dir / 'test_subject_metrics_all_folds.csv').is_file()
    snapshot_results()
    print(f'Completed {configuration}.', flush=True)


snapshot_results()
started = time.monotonic()
for configuration in CONFIGURATIONS:
    run_configuration(configuration)
print('Seed 2026 runtime minutes:', round((time.monotonic() - started) / 60, 1))
"""
        ),
        code(
            """for configuration in CONFIGURATIONS:
    metrics_path = RESULTS_ROOT / 'seed_2026' / configuration / 'test_subject_metrics_all_folds.csv'
    metrics = pd.read_csv(metrics_path)
    assert len(metrics) == 27 and metrics['test_subject'].nunique() == 27
    assert set(metrics['seed'].astype(int)) == {2026}
    assert len(list((RESULTS_ROOT / 'seed_2026' / configuration).glob('fold_*/predictions/test_subject_*.csv'))) == 27
    assert not list((RESULTS_ROOT / 'seed_2026' / configuration).rglob('*.pt'))
    signature = metrics.sort_values('test_subject')[
        ['test_subject', 'training_subjects', 'validation_subjects']
    ].astype(str).to_records(index=False).tolist()
    assert signature == reference_signature
print('Verified seed 2026: 81 folds and identical splits.')

COMBINED_ROOT = RESULTS_ROOT / 'combined_3seeds'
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

summary_path = COMBINED_ROOT / 'loso_summary_ci_3seeds.csv'
summary = pd.read_csv(summary_path)
assert len(summary) == 3 and set(summary['n_seeds'].astype(int)) == {3}
assert (summary['folds'] == 27).all() and (summary['windows'] == 8582).all()
snapshot_results()

display(summary[[
    'model', 'configuration', 'n_seeds', 'folds',
    'balanced_accuracy_mean', 'balanced_accuracy_ci95_low',
    'balanced_accuracy_ci95_high', 'f1_mean',
    'sensitivity_recall_mean', 'specificity_mean', 'roc_auc_mean',
]])
print('FINAL DOWNLOAD:', RESULTS_ARCHIVE)
print('Archive MB:', round(RESULTS_ARCHIVE.stat().st_size / 1_000_000, 1))
"""
        ),
        markdown(
            """## Готово

Од **Output** преземи `figshare_labram_results_3seeds.zip` и испрати ја за финален audit. Архивата содржи 243 LaBraM folds: 27 subjects × 3 configurations × 3 seeds, histories, metrics, predictions и `combined_3seeds/loso_summary_ci_3seeds.csv`.
"""
        ),
    ]
    notebook = {
        "cells": cells,
        "metadata": {
            "kaggle": {"accelerator": "gpu", "dataSources": []},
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
