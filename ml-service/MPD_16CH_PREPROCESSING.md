# MPD-DF 16-channel preprocessing on another laptop

This pipeline creates a prespecified expanded montage for EEGNet and LaBraM
without changing the existing 1/2/4-channel files or the LOSO split manifest.

## Fixed channel rule

Configuration ID: `MPD-16CH`.

```text
Fp1, Fp2, F7, F3, Fz, F4, F8, T7,
C3, C4, T8, P3, Pz, P4, O1, O2
```

The selection is fixed before model training. It is symmetric, covers frontal,
temporal, central, parietal and occipital regions, and contains the original
`C3/C4/O1/O2` montage. It must not be changed after seeing test results.

## 1. Repository and Python environment

```powershell
git clone https://github.com/marijabeleska/eeg-fatigue-detection.git
cd eeg-fatigue-detection
py -m venv ml-service\.venv
ml-service\.venv\Scripts\python.exe -m pip install -r ml-service\requirements.txt
```

If the repository already exists, use `git pull` after the new scripts have
been committed and pushed from the first laptop.

## 2. Required raw-data layout

Do not commit the dataset. Extract or copy it locally under:

```text
data/raw/participant_01/MPDDF_raw_01_EEG.edf
data/raw/participant_01/MPDDF_raw_01_Annotation.txt
...
data/raw/participant_50/MPDDF_raw_50_EEG.edf
data/raw/participant_50/MPDDF_raw_50_Annotation.txt
```

The preprocessing command first checks all 50 EDF headers, their channel order,
500 Hz sampling rate and annotation files. It stops before processing if any
file or channel is missing.

## 3. Run preprocessing

From the repository root:

```powershell
ml-service\.venv\Scripts\python.exe ml-service\scripts\preprocess_mpd_16ch.py
```

The command is resumable: valid completed subjects are skipped. It creates:

```text
data/processed/participant_XX/eeg_windows_16ch_5s.npz
data/labram_processed/participant_XX/eeg_windows_16ch_5s_200hz_uv.npz
```

EEGNet uses 5 s, 128 Hz and 0.5–40 Hz in volts. LaBraM uses 5 s, 200 Hz,
0.1–75 Hz plus a 50 Hz notch in microvolts. Labels, raw severity labels and
window start times must match exactly between the two representations.

To preprocess only one representation:

```powershell
ml-service\.venv\Scripts\python.exe ml-service\scripts\preprocess_mpd_16ch.py --models eegnet
ml-service\.venv\Scripts\python.exe ml-service\scripts\preprocess_mpd_16ch.py --models labram
```

Use `--overwrite` only when intentionally regenerating valid existing outputs.

## 4. Verify before GPU training

```powershell
ml-service\.venv\Scripts\python.exe ml-service\scripts\verify_mpd_16ch_preprocessing.py
```

The final line must begin with `VERIFIED:` and report 50 subjects and 16
channels. Do not start GPU training if verification fails.

## 5. Build separate Kaggle bundles

The bundles are deliberately separate to avoid duplicating both signal
representations in one very large archive:

```powershell
ml-service\.venv\Scripts\python.exe ml-service\scripts\build_mpd_16ch_kaggle_bundle.py --model eegnet
ml-service\.venv\Scripts\python.exe ml-service\scripts\build_mpd_16ch_kaggle_bundle.py --model labram
```

They are written under `artifacts/kaggle/`, which is ignored by Git. Do not
commit raw EEG, processed NPZ files, TAR bundles, checkpoints or results.

## 6. Optional local smoke run after verification

Do not start all seeds immediately. A single EEGNet test fold can confirm the
GPU environment and runner without changing the protocol:

```powershell
ml-service\.venv\Scripts\python.exe ml-service\scripts\benchmark_eegnet_fair_loso.py `
  --configuration MPD-16CH `
  --test-subjects 01 `
  --seed 42 `
  --device cuda `
  --resume
```

For LaBraM, the first fold should also be used to measure memory and runtime.
Start conservatively with batch 4 and gradient accumulation 16:

```powershell
ml-service\.venv\Scripts\python.exe ml-service\scripts\benchmark_labram_finetune_loso.py `
  --data-root data\labram_processed `
  --split-file results\fair_loso_5val_50subjects\loso_splits.csv `
  --labram-repo PATH_TO_OFFICIAL_LABRAM `
  --checkpoint PATH_TO_LABRAM_BASE_CHECKPOINT `
  --output-root results\labram_mpd_16ch `
  --configuration MPD-16CH `
  --folds 1 `
  --batch-size 4 `
  --accumulation-steps 16 `
  --seed 42 `
  --device cuda `
  --resume `
  --discard-best-checkpoint
```

This is a real first fold and can later be resumed; it is not a throwaway run.
Do not launch the remaining LaBraM folds until its elapsed time and peak GPU
memory have been reviewed.

## Protocol that must remain unchanged

- `mpd-df-loso-5validation-threshold-v2`;
- 44 training subjects, 5 validation subjects, 1 unseen test subject;
- same split manifest for all configurations and seeds;
- training-only normalization;
- validation-only early stopping, epoch choice and threshold selection;
- seeds `42`, `123`, `2026` for a final deep-model result;
- report all metrics on the same fixed both-class test-subject cohort.

The 16-channel experiment is an expanded-montage computational upper bound,
not a full 32-channel result.
