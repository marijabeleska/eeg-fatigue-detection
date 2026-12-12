"""Generate the Kaggle notebook for parallel LaBraM LOSO fine-tuning."""

from __future__ import annotations

import json
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = (
    REPOSITORY_ROOT
    / "ml-service"
    / "notebooks"
    / "LaBraM_Finetune_4Ch_Seed2026_50Folds_Kaggle.ipynb"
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
            """# LaBraM 4-channel fine-tuning, seed 2026 — complete 50-fold LOSO on T4×2

Овој notebook го извршува **целиот 50-subject LOSO benchmark** со истиот protocol како EEGNet: во секој fold има 44 training subjects, 5 validation subjects и 1 unseen test subject. Threshold-от се избира само од validation data.

Пред старт: **Settings → Accelerator → GPU T4×2** и **Internet → On**. GPU 0 ги обработува folds 01–25, а GPU 1 folds 26–50 паралелно. Конфигурација: `C3-C4-O1-O2`, seed 2026, максимум 15 epochs и early stopping patience 3. По секој fold се создава посебен autosave ZIP, а на крајот еден заеднички ZIP.
"""
        ),
        code(
            """from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import shutil
import subprocess
import sys
import threading
import time

SEED = 2026
CONFIGURATION = 'C3-C4-O1-O2'
GPU_FOLD_QUEUES = {
    0: list(range(1, 26)),
    1: list(range(26, 51)),
}
FOLDS_TO_RUN = GPU_FOLD_QUEUES[0] + GPU_FOLD_QUEUES[1]
EPOCHS = 15
PATIENCE = 3
BATCH_SIZE = 32
ACCUMULATION_STEPS = 2
NUM_WORKERS = 1

print({
    'seed': SEED,
    'configuration': CONFIGURATION,
    'gpu_0_folds': GPU_FOLD_QUEUES[0],
    'gpu_1_folds': GPU_FOLD_QUEUES[1],
    'epochs': EPOCHS,
    'patience': PATIENCE,
    'batch_size': BATCH_SIZE,
})
"""
        ),
        code(
            """INPUT_ROOT = Path('/kaggle/input')
bundle_candidates = list(INPUT_ROOT.rglob('labram_finetune_loso_kaggle_bundle.tar'))
expanded_candidates = [
    metadata.parent
    for metadata in INPUT_ROOT.rglob('bundle_metadata.json')
    if (metadata.parent / 'data' / 'labram_processed').is_dir()
    and (metadata.parent / 'ml-service' / 'scripts' / 'benchmark_labram_finetune_loso.py').is_file()
    and (metadata.parent / 'results' / 'fair_loso_5val_50subjects' / 'loso_splits.csv').is_file()
]

EXTRACTED_WORK_ROOT = Path('/kaggle/working/labram_finetune_work')
if expanded_candidates:
    WORK_ROOT = expanded_candidates[0]
    print('Using Kaggle-expanded bundle:', WORK_ROOT)
elif bundle_candidates:
    BUNDLE = bundle_candidates[0]
    WORK_ROOT = EXTRACTED_WORK_ROOT
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    subprocess.run(['tar', '-xf', str(BUNDLE), '-C', str(WORK_ROOT)], check=True)
    print('Bundle extracted:', BUNDLE)
else:
    visible = sorted(str(path.relative_to(INPUT_ROOT)) for path in INPUT_ROOT.glob('*'))
    raise FileNotFoundError(
        'Neither the expanded LaBraM bundle nor '
        'labram_finetune_loso_kaggle_bundle.tar was found under /kaggle/input. '
        f'Visible inputs: {visible}'
    )

RESULTS_ROOT = Path('/kaggle/working/labram_finetune_results')
WORKER_ROOTS = {
    gpu_index: Path(f'/kaggle/working/labram_finetune_gpu{gpu_index}_results')
    for gpu_index in GPU_FOLD_QUEUES
}
DATA_ROOT = WORK_ROOT / 'data' / 'labram_processed'
SPLIT_FILE = WORK_ROOT / 'results' / 'fair_loso_5val_50subjects' / 'loso_splits.csv'
RUNNER = WORK_ROOT / 'ml-service' / 'scripts' / 'benchmark_labram_finetune_loso.py'

previous_archives = sorted(INPUT_ROOT.rglob('labram_finetune_results*.zip'))
if previous_archives and not RESULTS_ROOT.exists():
    for previous_archive in previous_archives:
        shutil.unpack_archive(str(previous_archive), '/kaggle/working')
        print('Restored previous results:', previous_archive)

assert RUNNER.is_file() and SPLIT_FILE.is_file()
assert len(list(DATA_ROOT.glob('participant_*'))) == 50
print('Verified 50 subjects, split manifest, and fine-tuning runner.')
"""
        ),
        code(
            """import torch

print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if not torch.cuda.is_available():
    raise RuntimeError('GPU is not enabled. Open Settings → Accelerator → GPU.')
print('GPU count:', torch.cuda.device_count())
for index in range(torch.cuda.device_count()):
    print(index, torch.cuda.get_device_name(index))
if torch.cuda.device_count() < 2:
    raise RuntimeError('This notebook requires Kaggle GPU T4 x2, but fewer than 2 GPUs are visible.')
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
            """print_lock = threading.Lock()
archive_lock = threading.Lock()
stop_event = threading.Event()


def log(message):
    with print_lock:
        print(message, flush=True)


def central_fold_dir(fold):
    return RESULTS_ROOT / f'seed_{SEED}' / CONFIGURATION / f'fold_{fold:02d}'


def worker_fold_dir(gpu_index, fold):
    return WORKER_ROOTS[gpu_index] / f'seed_{SEED}' / CONFIGURATION / f'fold_{fold:02d}'


def restore_completed_folds_to_workers():
    restored = 0
    for gpu_index, folds in GPU_FOLD_QUEUES.items():
        for fold in folds:
            source = central_fold_dir(fold)
            destination = worker_fold_dir(gpu_index, fold)
            if (source / 'test_subject_metrics.csv').is_file():
                shutil.copytree(source, destination, dirs_exist_ok=True)
                restored += 1
    if restored:
        print(f'Restored {restored} completed folds into the two GPU queues.')


def run_one_fold(gpu_index, fold):
    worker_root = WORKER_ROOTS[gpu_index]
    command = [
        sys.executable,
        str(RUNNER),
        '--data-root', str(DATA_ROOT),
        '--split-file', str(SPLIT_FILE),
        '--labram-repo', str(LABRAM_REPO),
        '--checkpoint', str(CHECKPOINT),
        '--output-root', str(worker_root),
        '--configuration', CONFIGURATION,
        '--folds', str(fold),
        '--epochs', str(EPOCHS),
        '--patience', str(PATIENCE),
        '--batch-size', str(BATCH_SIZE),
        '--accumulation-steps', str(ACCUMULATION_STEPS),
        '--num-workers', str(NUM_WORKERS),
        '--seed', str(SEED),
        '--device', 'cuda',
        '--resume',
    ]
    environment = os.environ.copy()
    environment['CUDA_VISIBLE_DEVICES'] = str(gpu_index)
    log(f'\\n===== GPU {gpu_index}: starting fold {fold:02d}/50 =====')
    log(f'[GPU {gpu_index} fold {fold:02d}] Running: ' + ' '.join(command))
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=environment,
    )
    assert process.stdout is not None
    for line in process.stdout:
        log(f'[GPU {gpu_index} fold {fold:02d}] {line.rstrip()}')
    return_code = process.wait()
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)

    completed_worker_fold = worker_fold_dir(gpu_index, fold)
    assert (completed_worker_fold / 'test_subject_metrics.csv').is_file()
    with archive_lock:
        completed_central_fold = central_fold_dir(fold)
        shutil.copytree(completed_worker_fold, completed_central_fold, dirs_exist_ok=True)
        autosave_base = Path('/kaggle/working') / (
            f'labram_finetune_results_seed{SEED}_{CONFIGURATION}_fold-{fold:02d}_AUTOSAVE'
        )
        autosave_path = Path(shutil.make_archive(
            str(autosave_base),
            'zip',
            root_dir=str(RESULTS_ROOT.parent),
            base_dir=str(completed_central_fold.relative_to(RESULTS_ROOT.parent)),
        ))
    log(
        f'[GPU {gpu_index} fold {fold:02d}] Autosave: {autosave_path} '
        f'({autosave_path.stat().st_size / 1_000_000:.1f} MB)'
    )


def run_gpu_queue(gpu_index, folds):
    completed_count = 0
    try:
        for fold in folds:
            if stop_event.is_set():
                log(f'GPU {gpu_index} queue stopped before fold {fold:02d} because the other queue failed.')
                break
            run_one_fold(gpu_index, fold)
            completed_count += 1
    except Exception:
        stop_event.set()
        raise
    return gpu_index, completed_count


RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
restore_completed_folds_to_workers()
started = time.time()
with ThreadPoolExecutor(max_workers=2) as executor:
    futures = [
        executor.submit(run_gpu_queue, gpu_index, folds)
        for gpu_index, folds in GPU_FOLD_QUEUES.items()
    ]
    for future in as_completed(futures):
        gpu_index, completed_count = future.result()
        log(f'GPU {gpu_index} queue complete: {completed_count} folds')
print('Notebook runtime minutes:', round((time.time() - started) / 60, 1))
"""
        ),
        code(
            """run_dir = RESULTS_ROOT / f'seed_{SEED}' / CONFIGURATION
completed_metric_files = sorted(run_dir.glob('fold_*/test_subject_metrics.csv'))
assert len(completed_metric_files) == 50, f'Expected 50 completed folds, found {len(completed_metric_files)}'

# Recompute the combined 50-subject summary once, without parallel write races.
summary_command = [
    sys.executable,
    str(RUNNER),
    '--data-root', str(DATA_ROOT),
    '--split-file', str(SPLIT_FILE),
    '--labram-repo', str(LABRAM_REPO),
    '--checkpoint', str(CHECKPOINT),
    '--output-root', str(RESULTS_ROOT),
    '--configuration', CONFIGURATION,
    '--folds', '1',
    '--epochs', str(EPOCHS),
    '--patience', str(PATIENCE),
    '--batch-size', str(BATCH_SIZE),
    '--accumulation-steps', str(ACCUMULATION_STEPS),
    '--num-workers', str(NUM_WORKERS),
    '--seed', str(SEED),
    '--device', 'cuda',
    '--resume',
]
summary_environment = os.environ.copy()
summary_environment['CUDA_VISIBLE_DEVICES'] = '0'
subprocess.run(summary_command, check=True, env=summary_environment)

for path in sorted(run_dir.rglob('*')):
    if path.is_file():
        print(path.relative_to(RESULTS_ROOT), round(path.stat().st_size / 1_000_000, 3), 'MB')

archive_base = Path('/kaggle/working') / (
    f'labram_finetune_results_seed{SEED}_{CONFIGURATION}_folds-01-50'
)
archive_path = Path(shutil.make_archive(str(archive_base), 'zip', '/kaggle/working', RESULTS_ROOT.name))
print('Download from Output:', archive_path)
print('Archive MB:', round(archive_path.stat().st_size / 1_000_000, 1))
"""
        ),
        markdown(
            """## По завршувањето

Преземи го заедничкиот `folds-01-50.zip` од `/kaggle/working` и испрати го за проверка. Тој содржи едно целосно LOSO тренирање на LaBraM за `C3-C4-O1-O2`, seed 2026. Autosave ZIP фајловите се резервни копии по fold и овозможуваат продолжување ако Kaggle ја прекине сесијата.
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
