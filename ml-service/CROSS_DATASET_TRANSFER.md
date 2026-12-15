# Zero-shot cross-dataset transfer

Protocol ID: `mpd-figshare-zero-shot-source-5validation-v1`.

## Scientific question

The experiment measures whether a model trained on one driving-fatigue EEG
dataset can classify completely unseen subjects from the other dataset without
target fine-tuning. Both directions are evaluated:

- MPD-DF → Figshare driving;
- Figshare driving → MPD-DF.

Target data are used only once, for final inference. They are never used for
normalization, class weighting, early stopping, model or epoch selection, or
threshold selection.

## Fixed source splits

The source partitions are stored in
`ml-service/protocols/cross_dataset_source_splits.csv` and are shared by every
model, channel configuration, and seed.

- MPD-DF source: 45 training subjects + 5 validation subjects;
- Figshare source: 22 training subjects + 5 validation subjects.

The five validation subjects come from the first already-audited LOSO fold for
that dataset. Its former LOSO test subject is returned to source training. This
does not create target leakage because the entire other dataset remains the
external target.

## Harmonized inputs and labels

Both models use the same common channel configurations: `O1`, `O1-O2`, and
`C3-C4-O1-O2`.

- EEGNet: 5-second windows, 128 Hz, 0.5–40 Hz, volts. Channel mean and standard
  deviation are calculated only from source training windows and then applied
  unchanged to source validation and external target windows.
- LaBraM: 5-second windows, 200 Hz, microvolts divided by the same fixed 100 µV
  scale, with the model's official channel-position indices.

The binary meaning is harmonized as `0=alert` and `1=fatigue`, but the label
provenance is not identical:

- MPD-DF uses its physician/severity-derived binary target;
- Figshare uses strict reaction-time labels: both local and 90-second global
  reaction time must satisfy the alert or fatigue rule. Alert RT is the fifth
  percentile of local RT and is recomputed independently for each recording
  session. Trials between the 1.5× alert and 2.5× fatigue boundaries, or with
  disagreeing local/global criteria, are excluded as transition states.

Consequently, a cross-dataset result measures transfer across both acquisition
and label-definition shifts. This limitation must be stated in the paper.

## Pilot and full benchmark

The pilot uses four channels and seed 42 for EEGNet and LaBraM in both
directions. The Kaggle notebook is
`ml-service/notebooks/Cross_Dataset_Pilot_4Ch_Seed42_T4x2_Kaggle.ipynb`.

If the pilot audit passes, extend the identical protocol to:

- configurations: `O1`, `O1-O2`, `C3-C4-O1-O2`;
- seeds: 42, 123, 2026;
- models: EEGNet and LaBraM.

Metrics and predictions are saved per target subject. For final multi-seed
statistics, average seeds within each target subject first, then compute the
subject-level mean, 95% confidence interval, and paired tests.

The primary evaluation cohort is fixed before model comparison and contains
only target subjects with both alert and fatigue windows. Every primary metric
uses exactly this same cohort:

- Figshare target: 19 of 27 subjects;
- MPD-DF target: 47 of 50 subjects.

The exact IDs are frozen in
`ml-service/protocols/two_class_evaluation_subjects.csv` and must not vary by
model, configuration, seed, or transfer direction.

The reported per-subject metrics are balanced accuracy, ROC AUC, fatigue-class
F1, fatigue sensitivity/recall, and alert specificity. The remaining
single-class subjects are retained in separately named audit CSV files but are
excluded from all primary means, confidence intervals, and paired tests. Thus
no metric is allowed to silently use a larger subject set than another metric.
