"""Generate the dual-GPU Figshare LaBraM Kaggle notebook."""

from __future__ import annotations

import json
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = (
    REPOSITORY_ROOT
    / "ml-service"
    / "notebooks"
    / "Figshare_LaBraM_27Subjects_2Seeds_T4x2_Kaggle.ipynb"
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
            """# LaBraM — Figshare driving LOSO, seeds 42 and 123 on T4×2

Овој notebook паралелно го тренира **seed 42 на GPU 0** и **seed 123 на GPU 1**. Секој seed ги извршува конфигурациите **O1**, **O1-O2** и **C3-C4-O1-O2** врз истите 27 LOSO folds: 21 training subjects, 5 validation subjects и 1 unseen test subject.

Normalization/скалирањето е фиксното LaBraM µV/100 скалирање. Early stopping, изборот на epoch и threshold користат само validation data. Test subject се користи само еднаш, по завршен избор на модел и threshold.

Пред старт:

1. додај private Kaggle Dataset со `figshare_labram_loso_2seeds_kaggle_bundle.tar`;
2. избери **Settings → Accelerator → GPU T4 x2**;
3. постави **Internet → On** за official LaBraM repository/checkpoint;
4. избери **Save Version → Save & Run All**.

Големите fold checkpoints се бришат откако predictions и metrics се безбедно зачувани. Тие не се потребни за статистиката и би зафатиле многу простор. Notebook-от создава resumable ZIP без `.pt` фајлови на секои 10 минути.
"""
        ),
        code(
            """from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os
import shutil
import subprocess
import sys
import time
import zipfile

SEED_GPU = {42: 0, 123: 1}
CONFIGURATIONS = ['O1', 'O1-O2', 'C3-C4-O1-O2']
EPOCHS = 15
PATIENCE = 3
BATCH_SIZE = 32
ACCUMULATION_STEPS = 2
NUM_WORKERS = 1
BOOTSTRAP_RESAMPLES = 10_000
AUTOSAVE_SECONDS = 10 * 60

WORK_ROOT = Path('/kaggle/working/figshare_labram_project')
RESULTS_ROOT = Path('/kaggle/working/figshare_labram_results')
RESULTS_ARCHIVE = Path('/kaggle/working/figshare_labram_results_2seeds.zip')
print('GPU assignment:', SEED_GPU)
print('Configurations:', CONFIGURATIONS)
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
    visible = sorted(str(path.relative_to(INPUT_ROOT)) for path in INPUT_ROOT.rglob('*') if path.is_file())
    print('Visible inputs:', visible[:100])
    raise FileNotFoundError('The Figshare LaBraM Kaggle bundle was not found.')

RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

# Resume from either a previous ZIP output or a Kaggle-expanded result tree.
previous_archives = sorted(INPUT_ROOT.rglob('figshare_labram_results*.zip'))
if previous_archives:
    shutil.unpack_archive(str(previous_archives[-1]), str(RESULTS_ROOT))
    print('Restored previous ZIP:', previous_archives[-1])
else:
    expanded_results = sorted(
        {
            seed_dir.parent
            for seed_dir in INPUT_ROOT.rglob('seed_42')
            if seed_dir.is_dir()
            and (seed_dir / 'O1').is_dir()
            and (seed_dir.parent / 'seed_123').is_dir()
        },
        key=str,
    )
    if expanded_results:
        shutil.copytree(expanded_results[-1], RESULTS_ROOT, dirs_exist_ok=True)
        print('Restored expanded previous results:', expanded_results[-1])

DATA_ROOT = WORK_ROOT / 'data' / 'figshare_driving' / 'labram_processed'
SPLIT_FILE = WORK_ROOT / 'results' / 'figshare_driving_loso_5val_27subjects' / 'loso_splits.csv'
RUNNER = WORK_ROOT / 'ml-service' / 'scripts' / 'benchmark_labram_figshare_loso.py'
AGGREGATOR = WORK_ROOT / 'ml-service' / 'scripts' / 'aggregate_figshare_labram_seeds.py'
assert RUNNER.is_file() and AGGREGATOR.is_file() and SPLIT_FILE.is_file()
assert len(list(DATA_ROOT.glob('subject_*/*.npz'))) == 62
assert len(list(DATA_ROOT.glob('subject_*'))) == 27
print('Verified 62 sessions, 27 subjects, fixed split manifest, runner, and aggregator.')
"""
        ),
        code(
            """import torch
import numpy as np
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
assert (splits['validation_alert_windows'] >= 100).all()
assert (splits['validation_fatigue_windows'] >= 100).all()
print('Split validation passed: 21 train + 5 validation + 1 unseen test.')
display(splits.head())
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
            """## Parallel fine-tuning

Двата seed процеси работат паралелно, по еден на секое GPU. Во рамките на еден seed, трите channel-конфигурации одат последователно. Последната log линија се прикажува секоја минута, а резултатите се зачувуваат на секои 10 минути.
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


def command_for(seed, configuration):
    return [
        sys.executable,
        str(RUNNER),
        '--data-root', str(DATA_ROOT),
        '--split-file', str(SPLIT_FILE),
        '--labram-repo', str(LABRAM_REPO),
        '--checkpoint', str(CHECKPOINT),
        '--output-root', str(RESULTS_ROOT),
        '--configuration', configuration,
        '--epochs', str(EPOCHS),
        '--patience', str(PATIENCE),
        '--batch-size', str(BATCH_SIZE),
        '--accumulation-steps', str(ACCUMULATION_STEPS),
        '--num-workers', str(NUM_WORKERS),
        '--bootstrap-resamples', str(BOOTSTRAP_RESAMPLES),
        '--seed', str(seed),
        '--device', 'cuda',
        '--resume',
        '--discard-best-checkpoint',
    ]


log_paths = {seed: Path(f'/kaggle/working/labram_seed_{seed}.log') for seed in SEED_GPU}


def run_seed(seed, physical_gpu):
    environment = os.environ.copy()
    environment['CUDA_VISIBLE_DEVICES'] = str(physical_gpu)
    for configuration in CONFIGURATIONS:
        command = command_for(seed, configuration)
        with log_paths[seed].open('a', encoding='utf-8', buffering=1) as log_handle:
            print(f'Starting seed {seed}, {configuration}, physical GPU {physical_gpu}', flush=True)
            process = subprocess.run(
                command,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                env=environment,
                text=True,
            )
        if process.returncode != 0:
            lines = log_paths[seed].read_text(encoding='utf-8', errors='replace').splitlines()
            raise RuntimeError(
                f'Seed {seed}, {configuration} failed. Last log lines:\\n' +
                '\\n'.join(lines[-100:])
            )
    return seed


snapshot_results()
started = time.monotonic()
with ThreadPoolExecutor(max_workers=2) as executor:
    futures = {
        seed: executor.submit(run_seed, seed, gpu)
        for seed, gpu in SEED_GPU.items()
    }
    last_snapshot = time.monotonic()
    while not all(future.done() for future in futures.values()):
        time.sleep(60)
        for seed, future in futures.items():
            lines = log_paths[seed].read_text(encoding='utf-8', errors='replace').splitlines() if log_paths[seed].exists() else []
            status = 'complete' if future.done() else 'running'
            print(f'[seed {seed}] {status}: {lines[-1] if lines else "(waiting)"}', flush=True)
        if time.monotonic() - last_snapshot >= AUTOSAVE_SECONDS:
            snapshot_results()
            last_snapshot = time.monotonic()
    for future in futures.values():
        future.result()

snapshot_results()
print('Both seeds completed. Runtime minutes:', round((time.monotonic() - started) / 60, 1))
"""
        ),
        code(
            """reference_splits = None
for seed in SEED_GPU:
    for configuration in CONFIGURATIONS:
        run_dir = RESULTS_ROOT / f'seed_{seed}' / configuration
        metrics_path = run_dir / 'test_subject_metrics_all_folds.csv'
        metrics = pd.read_csv(metrics_path)
        assert len(metrics) == 27 and metrics['test_subject'].nunique() == 27
        assert set(metrics['seed'].astype(int)) == {seed}
        assert set(metrics['configuration']) == {configuration}
        assert len(list(run_dir.glob('fold_*/predictions/test_subject_*.csv'))) == 27
        assert not list(run_dir.rglob('*.pt')), 'Large checkpoints should have been discarded'
        split_signature = metrics.sort_values('test_subject')[
            ['test_subject', 'training_subjects', 'validation_subjects']
        ].astype(str).to_records(index=False).tolist()
        if reference_splits is None:
            reference_splits = split_signature
        else:
            assert split_signature == reference_splits
print('Verified 162 folds and identical split manifest across seeds/configurations.')

COMBINED_ROOT = RESULTS_ROOT / 'combined_2seeds'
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

summary_path = COMBINED_ROOT / 'loso_summary_ci_2seeds.csv'
summary = pd.read_csv(summary_path)
assert len(summary) == 3 and set(summary['n_seeds'].astype(int)) == {2}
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
            """## По завршувањето

Од **Output** преземи `figshare_labram_results_2seeds.zip` и испрати ја архивата за audit. Таа содржи 162 folds: 27 subjects × 3 channel-конфигурации × 2 seeds, per-fold histories/metrics, per-window predictions и правилно seed-averaged `combined_2seeds` резиме.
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
