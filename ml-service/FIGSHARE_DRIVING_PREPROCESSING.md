# Figshare sustained-attention driving preprocessing

This workflow processes Figshare DOI `10.6084/m9.figshare.6427334.v5`.
It is not SEED-VIG, and SEED-VIG is not used anywhere in this workflow.

## Cohort and storage

- 27 subjects and 62 recording sessions.
- Every session from one subject must remain in the same train, validation, or
  test partition.
- The original `6427334.zip` is read directly. One `.set` session is extracted
  under the repository's ignored `tmp/` directory, processed, and deleted before the next
  session. The complete archive is never unpacked.

## Trial and label definition

A valid trial is a strict event sequence:

1. `251` or `252`: lane-deviation onset;
2. `253`: steering-response onset;
3. `254` or `255`: response offset.

Local reaction time (LRT) is response onset minus deviation onset. For every
session independently:

- alert RT (ART) is the fifth percentile of all valid LRTs;
- global RT (GRT) is the mean LRT of preceding trials whose deviation onsets
  occurred within the previous 90 seconds;
- at least two preceding trials are required for GRT;
- alert: `LRT < 1.5 * ART` and `GRT < 1.5 * ART`;
- fatigue: `LRT > 2.5 * ART` and `GRT > 2.5 * ART`;
- all other trials are excluded from the binary benchmark.

Formally, for trial `i` in recording session `s`:

```text
LRT_i   = response_onset_i - deviation_onset_i
ART_s   = percentile_5({LRT_k : k is a valid trial in session s})
GRT_i   = mean({LRT_j : 0 < deviation_onset_i - deviation_onset_j <= 90 s})

y_i = 0 (alert)   if LRT_i < 1.5*ART_s and GRT_i < 1.5*ART_s
y_i = 1 (fatigue) if LRT_i > 2.5*ART_s and GRT_i > 2.5*ART_s
y_i = excluded    otherwise
```

`ART_s` is session-relative: it is recomputed separately for every recording
session, including when one subject has multiple sessions. It is not a fixed
reaction-time threshold shared by subjects and is not pooled across a subject's
sessions. The intermediate region, and trials whose local/global criteria
disagree, are transition states and are excluded.

The thresholds follow the established reaction-time labeling procedure used in
prior classification research on this dataset. Every LRT, GRT, ART, exclusion
reason, and final label is retained in the per-session metadata CSV.

Each model input is the five seconds immediately preceding deviation onset.
Windows that overlap the previous trial's response are excluded. This matches
the five-second MPD-DF model input while avoiding post-deviation steering EEG.

## Signal profiles

Both profiles initially retain only the four channels shared with MPD-DF:
`C3`, `C4`, `O1`, `O2`. One four-channel copy is saved; the O1 and O1-O2
configurations are selected during training.

### EEGNet

- 0.5-40 Hz band-pass;
- 128 Hz;
- five-second windows;
- values stored in volts.

### LaBraM

- 0.1-75 Hz band-pass;
- 60 Hz notch because the recordings were acquired in Taiwan;
- 200 Hz;
- five-second / 1000-sample windows;
- values stored in microvolts.

MNE already converts EEGLAB microvolt values to volts when reading these `.set`
files. No additional input `1e-6` scaling is applied. `vehicle position` is not
an EEG input. A peak-to-peak amplitude above 200 microvolts is recorded as a
quality flag but is not automatically removed from the primary dataset.

## Commands

Run one-session pilots first:

```powershell
ml-service\.venv\Scripts\python.exe ml-service\scripts\preprocess_figshare_driving.py `
  --profile eegnet --limit 1

ml-service\.venv\Scripts\python.exe ml-service\scripts\preprocess_figshare_driving.py `
  --profile labram --limit 1
```

Then process all sessions with resumable outputs:

```powershell
ml-service\.venv\Scripts\python.exe ml-service\scripts\preprocess_figshare_driving.py `
  --profile eegnet --resume

ml-service\.venv\Scripts\python.exe ml-service\scripts\preprocess_figshare_driving.py `
  --profile labram --resume
```

Outputs are local and ignored by Git under:

```text
data/figshare_driving/eegnet_processed/
data/figshare_driving/labram_processed/
```

Normalization is not performed during preprocessing. Fold-specific model code
must fit normalization on training subjects only, then apply it unchanged to
validation and unseen test subjects.

## Common evaluation cohort

Primary BA, ROC AUC, fatigue-class F1, sensitivity, and specificity are all
reported on the identical fixed set of test subjects that contain at least one
alert and at least one fatigue window after final preprocessing. This gives 19
of 27 Figshare subjects. Metrics for all 27 subjects may be retained only in
separately named audit files; they are not used in primary means, confidence
intervals, or paired tests.
