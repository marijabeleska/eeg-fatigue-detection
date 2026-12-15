# Figshare EEGNet LOSO on Kaggle T4 x2

## Benchmark

- Dataset: Figshare sustained-attention driving data, not SEED-VIG.
- 27 outer LOSO folds: 21 training subjects, 5 validation subjects, and 1
  unseen test subject.
- Fixed manifest shared by every channel configuration and seed.
- Configurations: O1, O1-O2, and C3-C4-O1-O2.
- This notebook runs seeds 42 and 123 in parallel. Seed 2026 remains necessary
  later for the final three-seed analysis.
- Training-only normalization; validation-only early stopping and threshold
  selection; no test leakage.

## Files to upload

Create a private Kaggle Dataset and upload:

```text
artifacts/kaggle/figshare_eegnet_loso_2seeds_kaggle_bundle.tar
```

Import this notebook:

```text
ml-service/notebooks/Figshare_EEGNet_27Subjects_2Seeds_T4x2_Kaggle.ipynb
```

In Kaggle select **Settings -> Accelerator -> GPU T4 x2**, add the private
bundle Dataset as input, and choose **Save Version -> Save & Run All**.

GPU 0 runs seed 42 and GPU 1 runs seed 123. Each worker sequentially completes
all 27 folds for O1, O1-O2, and C3-C4-O1-O2. Every fold immediately saves its
metrics, predictions, and model. The notebook refreshes
`figshare_eegnet_results.zip` every ten minutes.

## Resume

If Kaggle stops before completion, add the previous notebook output (or upload
`figshare_eegnet_results.zip` as a private Dataset) to the next notebook
version. Run the notebook unchanged. `--resume` verifies and skips completed
folds.

## Expected final outputs

- 162 completed model folds: 27 subjects x 3 configurations x 2 seeds;
- per-fold metrics and per-window predictions;
- validation-selected threshold and best epoch per fold;
- one checkpoint per fold;
- per-seed subject-bootstrap summaries;
- seed-averaged subject metrics and 95% CIs under `combined_2seeds/`;
- majority-class baseline.

## Third seed (2026)

After the two-seed job is complete, import:

```text
ml-service/notebooks/Figshare_EEGNet_27Subjects_Seed2026_Kaggle.ipynb
```

Add both the existing bundle Dataset and the previous notebook output containing
`figshare_eegnet_results.zip` as inputs. A single Kaggle GPU is enough. The
notebook verifies the previous 162 folds, trains only the 81 folds for seed
2026, confirms that all splits are identical, and creates
`figshare_eegnet_results_3seeds.zip` with the final subject-level three-seed
summary and 95% confidence intervals.
