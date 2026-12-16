# Technical audit of V1

V1 was a university project developed with Maryum Zahra. Its methods and results are described in
[V1.md](V1.md). This audit was written at the start of V2, the independent continuation.

Audited at commit `57393e3`. Every number below was measured on this repository; the
evidence is in `artifacts/results/legacy_v1.json` and can be regenerated with
`drowsiness legacy`.

## The short version

The published 86.2% XGBoost accuracy is real and reproduces exactly. It does not mean
what a reader would assume. All 11 people appear in both the training and the test
set, so it measures how well the model handles *more data from people it already
knows*. Tested on people it has never seen, the same model with the same features
scores **71.2% ± 9.7** (mean ± SD over 11 subjects), where chance is 50%.

## What V1 contained

| Item | Content |
|---|---|
| `notebooks/EEG_Drowsiness_Analysis.ipynb` | All code: features, 4 classical models, 2 Keras models, plots |
| `data/EEG_features.csv` | 2,022 windows × 270 features, plus label and subject |
| `models/best_xgboost_model.pkl` | Fitted XGBoost model |
| `reports/*.pdf` | Course report |

There was no package, configuration, test, backend or frontend to reuse. The raw data
was not included.

## Dataset

V1 names the dataset only loosely, and the DOI cited in the report does not resolve.
It is the **EEG driver drowsiness dataset** by Jian Cui
([figshare 14273687](https://figshare.com/articles/dataset/EEG_driver_drowsiness_dataset/14273687)).
Recomputing the V1 features from that file reproduces `data/EEG_features.csv` to
floating-point precision, with identical labels, so the identification is certain.
`tests/test_signal_features.py` keeps checking this.

- 2,022 windows, 11 subjects, 30 EEG channels, 3 s at 128 Hz, 1,011 windows per class.
- Extracted from the simulator study of Cao et al. (2019). The source authors had
  already filtered it to 1–50 Hz and removed ocular and muscle artifacts.
- Labels come from **reaction time** to lane drifts, not from an independent measure of
  sleepiness. Alert means under 1.5× the person's baseline reaction time, drowsy means
  over 2.5×, and everything in between was discarded.
- **Licence:** the Figshare record states none. The raw file is therefore downloaded
  from source and not redistributed here.

### Limits this puts on any result

- **Eleven people.** Any estimate of performance on new drivers is uncertain.
- **One session per person**, so "new person" and "new session" cannot be separated.
- **The ambiguous middle is missing.** Real driving includes the transitional states
  that were removed, so real performance would be lower.
- **Classes were balanced using the labels.** Drowsiness is rarer on the road, so
  precision here does not transfer.
- **No timestamps**, so onset detection and alarm latency cannot be studied.
- **Artifacts remain.** Subject 10 has about 4–8× the amplitude of most others, with
  peaks above 3,000 µV.

## How the 86.2% was obtained

| Question | Finding |
|---|---|
| Split | One stratified 80/20 split of windows, seed 42: 1,617 train, 405 test |
| Subjects in both halves | **All 11** |
| Reproducible? | Yes: 0.8617 by retraining, and 0.8617 from the shipped pickle |
| Preprocessing leakage? | No. The features are computed per window and XGBoost used no scaler |
| Tuned on the test set? | No evidence of it for XGBoost; the settings are ordinary defaults |
| Lucky seed? | No. 20 other random splits give 85.6% ± 1.9 |
| Generalises to new people? | **No. 71.2% ± 9.7 leave-one-subject-out, range 53.5%–86.2%** |

Why the split matters: a classifier trained on the same 270 features to say *which
person* a window came from is right **85.7%** of the time, against 15.5% for always
guessing the most common person. The features carry a strong personal signature, and a
random split lets a model use it.

| V1 model | Published | Reproduced | Unseen subjects (mean ± SD) |
|---|---|---|---|
| XGBoost | 86.2% | 86.2% | 71.2% ± 9.7 |
| Random forest | 84.0% | 84.0% | 72.4% ± 9.4 |
| SVM | 81.2% | 81.2% | 66.5% ± 15.0 |
| Logistic regression | 68.1% | 70.9% | 60.4% ± 18.6 |

Logistic regression does not reproduce because V1 ran it on unscaled features and its
solver never converged, so the answer depends on the library version.

Published leave-one-subject-out results on this dataset are in the same range: Cui et
al. (2021) report 73.2% for their single-channel CNN and 69.3% for an SVM.

## Other problems found

1. **The neural networks were early-stopped on the test set.** `validation_data` was
   the test split with `restore_best_weights=True`, so test labels chose the epoch. The
   reported CNN (80.0%) and CNN-LSTM (84.2%) accuracies are biased upwards.
2. **The V1 report (since removed from the repository) describes work that is not in the code.** It claims band-pass filtering,
   artifact removal, 2–5 s epoching, 128–256 Hz sampling and cross-validation. The
   notebook does none of these. Filtering and artifact removal were done by the dataset
   authors, and every window is 3 s at 128 Hz.
3. **The report claims real-time feasibility.** Nothing was tested in real time.
4. **Feature problems.** Standard deviation and variance duplicate each other. Band edges
   are inclusive at both ends, so 4, 8 and 13 Hz are counted twice. Raw power is
   strongly skewed and dominated by per-person amplitude.
5. **No uncertainty.** A single split, no intervals, no per-subject results.
6. **Unreadable features.** Names such as `feat137` hide the channel and band.
7. **Not runnable as committed.** Colab paths, unpinned dependencies, and cells executed
   out of order (counts 7, 1, 10, …).

## V2 architecture

```
configs/default.yaml      every parameter, copied into every result
src/drowsiness/
  data/                   download with checksum, validation
  signal.py, features.py  stateless per-window processing
  models/                 classical pipelines, PyTorch networks, saved bundles
  evaluation/             splits, metrics, runner, V1 reproduction, ablation, tests
  explain.py              band and channel swap importance, SHAP for XGBoost
  api/                    FastAPI, reads artifacts and runs inference
frontend/                 React + TypeScript
artifacts/                results with predictions, models, explanations
```

## Milestones

1. Audit, package foundation, V1 reproduction
2. Evaluation experiments
3. Explainability
4. API
5. Frontend
6. Documentation, screenshots, final verification
