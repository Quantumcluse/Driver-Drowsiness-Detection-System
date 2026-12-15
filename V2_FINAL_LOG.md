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
- *EEGNet's two linear filters are applied in the opposite order to the paper* (space, then
  time), without the batch normalisation between them. The order of the filters does not
  change the result, which a test confirms. It made CPU training practical. Earlier EEGNet
  runs were discarded and repeated.
- *`loso_subject_norm` was run once per model*, because it is a secondary check.
- *The run was stopped once by low memory* (15 December, 22:57). Finished results were kept.
  `--resume` was added, and the remaining experiments ran one at a time.

**Outcome.** The SVM has the highest accuracy on unseen people (73.2% ± 7.3), but its lead is
not significant. All seven models lose 12 to 16 points compared with a random split
(Holm-adjusted p = 0.007). V2 did not raise XGBoost's accuracy on unseen people.

**Ablation.** Filtering, common average reference and the choice between V1 and V2 features
each move mean accuracy by less than 2 points. Absolute or relative power alone is about 3
points worse. Per-subject standardisation is the only large gain (5 to 7 points). The ablation
did not change the default configuration.

## Milestone 3: explainability

- *Swap importance works on the signal*, so all seven models are measured the same way.
  Swapping within one person keeps that person's signature intact.
- Each swap is computed once and shared by all models. The first version repeated the work for
  each model and was stopped after ten minutes.
- Alpha matters in every model, and theta about as much in the feature-based ones. In the 1D
  CNN and CNN-LSTM, delta matters slightly more than theta. Beta and gamma contribute almost
  nothing on their own, although XGBoost's SHAP values give gamma power features noticeable weight. The two
  methods answer different questions, so both are shown.

## Milestone 4: API

- Predictions on dataset windows use the saved model that never saw that person. Tests check
  that they equal the saved evaluation predictions.
- Uploads are validated for shape, channel names, missing values and flat channels. If an upload matches a dataset
  window, the response says so.

## Milestone 5: frontend

- React with hand-written SVG charts, so the traces and scalp maps could be designed for EEG.
- Every number comes from the API. Results that were not run are shown as "not run".
- `npm run e2e` compares the displayed metrics with the saved files, uses the main controls,
  and checks error, loading and missing-data states at five screen widths.

## Milestone 6: final checks

- Fixed while checking: traces clipped at the plot edge, the current menu item hidden on small
  screens, one API test that assumed the wrong subject, and one ambiguous browser-test selector.
- `drowsiness verify` recomputes every saved metric from the saved predictions.
- Nothing was deployed.
