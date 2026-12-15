# V2 development log

## Starting state

- Branch `main` at `57393e3`, with one untracked file, `notebooks.zip`. That archive is a
  copy of the repository including its `.git`. It was left untouched and uncommitted.
- All work is on the branch `v2-upgrade`. V1 files stay where they were.
- Machine: Intel i5-8365U (4 cores), 16 GB RAM, no GPU. This shaped the model sizes and
  the number of repeats.

## Milestone 1: audit and foundation

**Findings** are in `docs/AUDIT.md`. The decisive one: V1's 86.2% reproduces exactly but
comes from a split in which every subject is on both sides. On unseen subjects the same
model scores 71.2%.

**The raw dataset was recovered.** V1 did not include it and the report's DOI is dead. The
public Figshare file matches the V1 feature table to floating-point precision, so V2 can
work from real signals.

**Decisions**

- *PyTorch instead of TensorFlow.* Lighter on Windows with CPU only. The two V1
  architectures were ported.
- *Subject-independent evaluation is primary.* Random-window evaluation is kept, clearly
  labelled, because the gap between the two is the most useful finding.
- *The configuration was fixed before any V2 test score was computed.* Preprocessing and
  feature alternatives go into a separate ablation that does not choose the headline.
- *Grids were changed once, before any outer-fold score was looked at.* A timing run on one
  fold showed the inner search choosing edge values for the linear and SVM models (so
  those grids were widened) and tree grids that would have taken hours (so those were
  trimmed). It printed only inner-fold scores.
- *No class weighting.* Classes are exactly balanced overall and within every subject, so
  weighting would change nothing.
- *Platt calibration* is fitted on inner out-of-fold scores, grouped by subject.
- *EEGNet was the only model added.* It is built for small cross-subject EEG data. The V1
  CNN has about 395,000 weights for about 1,600 training windows.

## Milestone 2: experiments

- *Grouped 5-fold was not run for the three neural networks.* This was agreed during the
  run to save CPU time. It is a secondary check on the LOSO result, which all seven models
  have. The four feature-based models have it, and the interface shows "not run" for the rest.
