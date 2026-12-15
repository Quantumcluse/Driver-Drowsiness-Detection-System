# Driver drowsiness detection from EEG

Classifies three seconds of brain activity as **alert** or **drowsy**, and measures how well
that works on people the model has never seen. It includes a tested Python package, seven
models, explanations, an API and an interactive research interface.

![Overview page](screenshots/01-overview.png)

**The main finding.** Version 1 of this project reported 86.2% accuracy. That number
reproduces exactly, but every person was in both the training and the test data. Tested on
unseen people, the same model scores 71.2%. All seven V2 models show the same drop, between
12 and 16 points.

This is an offline research demo. It is not a medical device or a driver safety system, has
not been clinically validated, and does not read a live headset, webcam or vehicle.

## Why EEG

Cameras see drowsiness once it shows on the face. EEG records the brain activity itself,
where drowsiness is associated with changes in slow rhythms such as theta and alpha. The
cost is practical: it needs electrodes on the scalp, and signals differ a lot between people.

## Results

Leave-one-subject-out: train on ten people, test on the eleventh, repeat for everyone.
Classes are balanced, so guessing scores 50%.

| Model | Accuracy per person (mean ± SD) | Pooled accuracy | Macro F1 | ROC-AUC | Random windows* |
|---|---|---|---|---|---|
| SVM (RBF) | 73.2% ± 7.3 | 74.1% | 0.741 | 0.779 | 89.2% |
| Random forest | 71.4% ± 10.3 | 72.8% | 0.728 | 0.784 | 83.6% |
| XGBoost | 71.0% ± 10.6 | 72.5% | 0.724 | 0.787 | 86.4% |
| Logistic regression | 70.9% ± 9.2 | 72.4% | 0.723 | 0.776 | 86.2% |
| EEGNet | 70.7% ± 11.1 | 71.5% | 0.715 | 0.764 | 85.0% |
| 1D CNN | 67.9% ± 12.4 | 69.3% | 0.693 | 0.747 | 80.5% |
| CNN-LSTM | 64.1% ± 11.6 | 65.1% | 0.650 | 0.678 | 80.5% |

\* Accuracy per person when windows are split at random, as in V1. People appear in both
training and test data, so this overstates performance. It is shown only for comparison.

- **The drop on unseen people is significant for all seven models** (Wilcoxon signed-rank
  across 11 people, Holm-adjusted p = 0.007).
- **No model is a proven winner.** The SVM has the highest accuracy, but its lead over the
  others is not significant (smallest adjusted p = 0.08).
- **V2 did not raise XGBoost's accuracy on new people** (71.0%, against 71.2% for V1). What
  improved is the validity of the evaluation, calibration, explanations and reproducibility.
- **Adapting to the person helps.** Standardising each person's features with their own
  unlabelled recording lifts the feature-based models to 76–77%. This is an optimistic
  bound, because it uses the person's whole session.
- **Results vary a lot between people.** The SVM ranges from 64% to 84%.

For context, the dataset's author reports 73.2% for a CNN on the same leave-one-subject-out
task. Every number here is recomputed from saved predictions by `drowsiness verify`.

## Dataset

[EEG driver drowsiness dataset](https://figshare.com/articles/dataset/EEG_driver_drowsiness_dataset/14273687)
by Jian Cui, derived from the driving-simulator recordings of Cao et al. (2019).

- 2,022 windows from 11 people, 1,011 per class, balanced within each person
- 30 channels, 3 seconds at 128 Hz, taken just before the car began to drift
- Labels come from how quickly the driver corrected the drift. Ambiguous cases were removed
- The authors had already filtered the signals to 1–50 Hz and removed artifacts

The source lists no licence, so the raw file is not redistributed here. `drowsiness download`
fetches it and checks its checksum.

## How it works

```mermaid
flowchart LR
  A[Raw windows<br/>30 × 384] --> B[Detrend<br/>1–45 Hz filter]
  B --> C[450 features] --> D[LR, SVM,<br/>random forest, XGBoost]
  B --> E[1D CNN, CNN-LSTM,<br/>EEGNet]
  D --> F[Subject-independent<br/>evaluation]
  E --> F
  F --> G[(Saved results,<br/>models, explanations)]
  G --> H[FastAPI] --> I[React interface]
```

**Preprocessing.** Each window is detrended and filtered on its own. Anything learned from
data, such as scaling, is fitted on the training people only.

**Features.** 15 per channel: log and relative power in five bands, slow/fast ratio, spectral
entropy, Hjorth mobility and complexity, and kurtosis.

**Evaluation.** Hyperparameters are tuned in an inner loop that also keeps people separate.
Probabilities are calibrated on inner out-of-fold scores. The networks stop early on held-out
*training* people. Confidence intervals resample people rather than windows.

| Protocol | Question it answers |
|---|---|
| `loso` (main) | How well does it work on a new person? |
| `group_kfold` | Does that hold when several people are held out? Feature-based models only |
| `loso_subject_norm` | How much could adapting to each person help? |
| `window_kfold` | How much does a random split inflate the result? |

**Explanations.** Swap importance replaces one band or channel with the same signal from
another window of the same person, and measures the loss in ROC-AUC on people the model has
not seen. XGBoost and logistic regression also have exact per-prediction contributions.
These show what a model relies on, not what causes drowsiness.

**Models rely on the slower rhythms.** Swapping alpha costs 0.09 to 0.13 ROC-AUC in every
model. Theta matters about as much in the feature-based models (0.11 to 0.13) and less in the
networks. Swapping beta or gamma costs almost nothing. No single electrode matters much, because
neighbouring electrodes carry similar signals.

## Run it

Needs Python 3.11 or newer and Node.js. Commands are for Windows PowerShell; on macOS or
Linux, activate with `source .venv/bin/activate`.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
drowsiness download            # 172 MB, once

cd frontend
npm ci
npm run build
cd ..

drowsiness serve               # open http://127.0.0.1:8000
```

Trained models and results are included, so nothing needs training first. API documentation
is at `/docs`. For frontend development, run `npm run dev` in `frontend` beside the server.

`requirements.lock` lists the exact package versions used for the saved results.

### Reproduce the experiments

```powershell
drowsiness legacy              # reproduce and test the V1 result
drowsiness run --protocol loso --models svm_rbf xgboost
drowsiness run --resume --protocol loso window_kfold loso_subject_norm
drowsiness run --resume --protocol group_kfold --models logistic_regression svm_rbf random_forest xgboost
drowsiness compare             # significance tests
drowsiness ablation            # preprocessing and feature choices
drowsiness train-final         # models used for uploaded files
drowsiness explain
drowsiness verify              # recompute every metric from saved predictions
```

A full run takes several hours on a four-core laptop. Settings are in `configs/default.yaml`
and are copied into every result.

### Test

```powershell
pytest
ruff check src tests
mypy
cd frontend; npm run e2e       # needs the server running, and Chrome
```

## Interface

| | |
|---|---|
| ![Signal explorer](screenshots/02-signal-explorer.png) **Signal explorer.** Real recordings, filters and scalp maps | ![Model laboratory](screenshots/03-model-laboratory.png) **Model laboratory.** Metrics, curves and confusion matrices |
| ![Explainability](screenshots/04-explainability.png) **Explainability.** Bands, channels and features | ![Prediction](screenshots/05-prediction.png) **Prediction.** Classify a held-out window or a CSV |

## Repository layout

```
configs/            all experiment settings
src/drowsiness/     data, signal processing, features, models, evaluation, API
frontend/           React and TypeScript interface, browser tests
tests/              unit, integration and API tests
artifacts/          saved results, predictions, models and explanations
docs/AUDIT.md       what was wrong with V1, and how that was checked
V2_FINAL_LOG.md     decisions made during development
notebooks/ reports/ V1, kept for reference and superseded
data/ models/       V1 feature table and model, still used to reproduce the V1 result
```

The V1 report describes filtering, artifact removal and cross-validation that its code did
not perform. Use this README and `docs/AUDIT.md` instead.

## Limitations

- Eleven people, one session each. Intervals are wide and small differences mean little.
- A driving simulator, not a road. Ambiguous moments were removed, so real use is harder.
- The labels reflect reaction time, which is a proxy for drowsiness.
- About 73% accuracy is far too low for a safety system.
- Uploaded files are scored by a model trained on all 11 people, so a window from this
  dataset will look better than a new person would.

**Next steps:** more people and sessions, testing on a second dataset, and adaptation that
needs only a short calibration recording.
