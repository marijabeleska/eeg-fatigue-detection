# Figshare LaBraM LOSO on Kaggle T4 x2

## Protocol

- Dataset: Figshare sustained-attention driving EEG, not SEED-VIG.
- 27 LOSO folds: 21 training subjects, 5 validation subjects, 1 unseen test
  subject.
- Fixed manifest shared with EEGNet and every channel configuration/seed.
- Configurations: O1, O1-O2, C3-C4-O1-O2.
- Seeds 42 and 123 run in parallel, one per physical GPU.
- Validation-only early stopping, epoch selection, and threshold selection.
- Test subjects are never used for model selection.

## Kaggle inputs

Upload this file as a private Kaggle Dataset:

```text
artifacts/kaggle/figshare_labram_loso_2seeds_kaggle_bundle.tar
```

Import this notebook:

```text
ml-service/notebooks/Figshare_LaBraM_27Subjects_2Seeds_T4x2_Kaggle.ipynb
```

Select **GPU T4 x2**, turn **Internet On**, then choose **Save Version -> Save
& Run All**. Internet is used only to clone the pinned official LaBraM commit
and obtain its pretrained checkpoint.

The notebook deletes large per-fold model checkpoints after saving metrics and
predictions. This is intentional: fold checkpoints are not needed for the
subject-level statistical analysis, while retaining 162 LaBraM checkpoints
would consume excessive Kaggle storage. Cross-dataset transfer will use a
separate source model trained on the complete source training cohort.

## Output and resume

Download `figshare_labram_results_2seeds.zip`. The archive is refreshed every
ten minutes and excludes temporary/checkpoint files. If Kaggle stops, add the
previous ZIP as an input to a new run; `--resume` skips completed folds.

## Third seed (2026)

After the first two seeds are complete, import:

```text
ml-service/notebooks/Figshare_LaBraM_27Subjects_Seed2026_T4x2_Kaggle.ipynb
```

Add both the existing LaBraM bundle and the previous
`figshare_labram_results_2seeds.zip` output as inputs. Select **GPU T4 x2** and
keep **Internet On**. For each configuration, GPU 0 runs folds 1-14 and GPU 1
runs folds 15-27. The final output is
`figshare_labram_results_3seeds.zip`, including the subject-averaged three-seed
summary and 95% confidence intervals.
