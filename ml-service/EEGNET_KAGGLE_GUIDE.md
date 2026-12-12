# EEGNet 50-subject Kaggle benchmark

## Protocol

Every outer LOSO fold uses:

- 44 complete subjects for training;
- 5 complete subjects for validation and threshold selection;
- 1 unseen subject for final testing.

The deterministic split manifest is shared by every channel configuration and
seed. Each subject appears exactly once as the outer test subject and exactly
five times across validation groups.

## Kaggle setup

1. Create a new **private Kaggle Dataset**.
2. Upload `eegnet_kaggle_bundle.tar` from `artifacts/kaggle/`.
3. Create a Kaggle Notebook and add the private dataset as input.
4. Import `EEGNet_50Subjects_Kaggle.ipynb`.
5. Select **Settings -> Accelerator -> GPU**.
6. Run all cells.

The notebook defaults to seed `42`, configuration `O1`, and a batch of ten
outer folds. Run `FOLD_BATCH_INDEX = 0, 1, 2, 3, 4` as five separate
**Save & Run All** versions. Each completed version persists a new
`eegnet_results.zip`, limiting possible lost work to at most ten folds.

After all five batches finish, repeat the same process for `O1-O2` and
`C3-C4-O1-O2`, then for seeds `123` and `2026`.

## Resume between Kaggle sessions

The notebook creates `/kaggle/working/eegnet_results.zip` after every batch of
ten folds. To resume in the next version, add the previous notebook version as
an input (or upload its ZIP as a private Kaggle Dataset). The notebook detects
and extracts it automatically, and `--resume` skips completed folds.

## Outputs

For every seed and channel configuration the notebook saves:

- one fold-metrics CSV with 50 subject rows;
- one window-level prediction CSV per test subject, including raw fatigue
  severity labels 0-4;
- one fold-specific `.pt` model per test subject;
- one subject-bootstrap 95% CI summary;
- the selected validation threshold and best epoch for every fold.

The root output also contains a training-majority baseline and a combined
summary of all completed seed/configuration runs.
