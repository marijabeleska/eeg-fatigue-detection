# Codex instructions

Read `PROJECT_HANDOFF.md` completely before changing this repository.

- Preserve protocol `mpd-df-loso-5validation-threshold-v2`: 44 train subjects, 5 validation subjects, 1 unseen test subject.
- Never use test data for normalization, early stopping, model/epoch selection or threshold selection.
- Use the identical split manifest for every model, channel configuration and seed.
- Treat subject as the statistical unit; average seeds within each test subject before confidence intervals or paired tests.
- Keep per-fold predictions/metrics, but never commit raw EEG, datasets, `.zip`, `.tar`, `.pt`, checkpoints or large generated output trees.
- Existing classical-model results are old 48/1/1 protocol and are not a final fair comparison.
- The final LaBraM path is LOSO although shared training code lives in the grouped-CV module.
- Preserve unrelated user changes. Always inspect `git status` before staging or editing.
- On the second Figshare dataset, keep all sessions from one subject in the same partition and document label harmonization before training.
