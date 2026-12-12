# LaBraM fine-tuning on Kaggle

The timing and memory pilot has passed. The current notebook runs the complete
fair LOSO benchmark in parallel on Kaggle T4 x2 with the same protocol as
EEGNet: 44 training, 5 validation, and 1 unseen test subject per fold.

## Upload once

Create a private Kaggle Dataset and upload:

```text
artifacts/kaggle/labram_finetune_loso_kaggle_bundle.tar
```

The archive contains the 50 processed MPD-DF subjects, the split manifest, and
the fine-tuning runner. The pinned official LaBraM repository and pretrained
checkpoint are cloned by the notebook, so Kaggle Internet must be enabled.

## Seed 42, O1-O2, all 50 folds

Import this notebook into Kaggle:

```text
ml-service/notebooks/LaBraM_Finetune_50Subjects_Kaggle.ipynb
```

Before running:

1. Add the private bundle Dataset as notebook input.
2. Set **Accelerator → GPU T4 x2**.
3. Set **Internet → On**.
4. Keep the benchmark defaults unchanged:

```python
SEED = 42
CONFIGURATION = 'O1-O2'
GPU_FOLD_QUEUES = {
    0: list(range(1, 26)),
    1: list(range(26, 51)),
}
EPOCHS = 15
PATIENCE = 3
BATCH_SIZE = 32
ACCUMULATION_STEPS = 2
```

Use **Save Version → Save & Run All (Commit)**. The notebook clones the pinned
LaBraM commit and verifies the pretrained checkpoint. GPU 0 evaluates test
subjects 01-25 while GPU 1 evaluates 26-50. It creates an autosave ZIP after
every completed fold and one combined `folds-01-50.zip` in `/kaggle/working`.

## After the complete run

Download the combined ZIP and review all 50 test-subject results. This completes
seed 42 for `O1-O2`; only after reviewing it should the other channel
configuration and seeds be scheduled.

The runner is resumable when a previous results ZIP is attached as a Kaggle
Dataset input. It keeps the best checkpoint and removes the large last-epoch
resume checkpoint after a fold completes successfully.
