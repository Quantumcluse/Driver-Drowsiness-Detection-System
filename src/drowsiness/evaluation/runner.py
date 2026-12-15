"""Run one (protocol, model) experiment and save everything needed to check it."""

from __future__ import annotations

import json
import logging
import platform
import subprocess
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from drowsiness.config import RESULTS, ROOT, Config, config_hash
from drowsiness.data.dataset import EEGDataset
from drowsiness.evaluation.metrics import summarise
from drowsiness.evaluation.splits import (
    PROTOCOLS,
    early_stopping_split,
    inner_splits,
    outer_splits,
)
from drowsiness.features import extract
from drowsiness.models.classical import ClassicalClassifier
from drowsiness.models.deep import DeepClassifier
from drowsiness.models.registry import (
    CARD_BY_ID,
    Predictor,
    final_model_path,
    fold_model_path,
    make_classifier,
)
from drowsiness.signal import preprocess

log = logging.getLogger(__name__)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")


def provenance(config: Config) -> dict[str, Any]:
    git = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
    )
    packages = ("numpy", "scipy", "scikit-learn", "xgboost", "torch")
    return {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "config_hash": config_hash(config),
        "git_commit": git.stdout.strip() or None,
        "python": platform.python_version(),
        "packages": {p: version(p) for p in packages},
    }


def build_inputs(ds: EEGDataset, config: Config) -> dict[str, np.ndarray]:
    """Model inputs for all windows. Per-window operations only, so split-independent."""
    sfreq = config["dataset"]["sfreq"]
    S = preprocess(ds.X, config["preprocessing"], sfreq)
    return {"signals": S, "features": extract(S, config["features"], sfreq)[0]}


def subject_standardise(
    inputs: dict[str, np.ndarray], subjects: np.ndarray
) -> dict[str, np.ndarray]:
    """Standardise each person's data using only that person's unlabelled windows."""
    F, S = inputs["features"].copy(), inputs["signals"].copy()
    for s in np.unique(subjects):
        m = subjects == s
        F[m] = (F[m] - F[m].mean(0)) / (F[m].std(0) + 1e-12)
        q1, q3 = np.percentile(S[m], [25, 75], axis=(0, 2))
        S[m] = S[m] / ((q3 - q1)[:, None] / 1.349)
    return {"signals": S, "features": F}


def fit_classifier(
    name: str,
    data: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    config: Config,
    seed: int,
    grouped: bool,
) -> ClassicalClassifier | DeepClassifier:
    """Fit on training data only. Tuning, calibration and early stopping happen inside."""
    clf = make_classifier(name, config, seed)
    if isinstance(clf, ClassicalClassifier):
        inner = inner_splits(y, subjects, config["tuning"]["inner_folds"], grouped, seed)
        return clf.fit(data, y, inner)
    train, val = early_stopping_split(y, subjects, clf.spec["val_subjects"], grouped, seed)
    return clf.fit(data, y, train, val)


def run_experiment(protocol: str, model: str, ds: EEGDataset, config: Config) -> dict[str, Any]:
    grouped = PROTOCOLS[protocol]["subject_independent"]
    card = CARD_BY_ID[model]
    reps = config["protocols"][protocol]["repeats"]["stochastic" if card.stochastic else "default"]
    inputs = build_inputs(ds, config)
    if protocol == "loso_subject_norm":
        inputs = subject_standardise(inputs, ds.subjects)
    data = inputs["signals" if card.family == "deep" else "features"]
    del inputs  # the unused representation can be hundreds of megabytes

    rows, folds = [], []
    for repeat in range(reps):
        seed = config["seed"] + repeat
        splits = outer_splits(protocol, ds.y, ds.subjects, config, repeat)
        for k, (tr, te) in enumerate(splits):
            start = time.perf_counter()
            clf = fit_classifier(model, data[tr], ds.y[tr], ds.subjects[tr], config, seed, grouped)
            fit_s = time.perf_counter() - start
            start = time.perf_counter()
            p = clf.predict_proba(data[te])
            predict_ms = (time.perf_counter() - start) / len(te) * 1000
            acc = float(((p >= 0.5) == ds.y[te]).mean())
            test_subjects = np.unique(ds.subjects[te]).tolist()
            folds.append(
                {
                    "repeat": repeat,
                    "fold": k,
                    "test_subjects": test_subjects,
                    "n_train": len(tr),
                    "n_test": len(te),
                    "accuracy": acc,
                    "fit_seconds": round(fit_s, 2),
                    "predict_ms_per_window": round(predict_ms, 4),
                    **clf.info_,
                }
            )
            frame = {
                "repeat": repeat,
                "fold": k,
                "window": te,
                "subject": ds.subjects[te],
                "y_true": ds.y[te],
                "p_drowsy": p.round(6),
            }
            rows.append(pd.DataFrame(frame))
            log.info("%s/%s r%d f%d acc=%.3f %.1fs", protocol, model, repeat, k, acc, fit_s)
            if protocol == "loso" and repeat == 0:
                held_out = test_subjects[0]
                meta = {"model": model, "held_out_subject": held_out, "seed": seed}
                Predictor(clf, config, meta).save(fold_model_path(model, held_out))

    pred = pd.concat(rows, ignore_index=True)
    out = RESULTS / protocol / model
    out.mkdir(parents=True, exist_ok=True)
    pred.to_csv(out / "predictions.csv", index=False)
    result = {
        "protocol": protocol,
        "model": model,
        "repeats": reps,
        **summarise_predictions(pred, config),
        "folds": folds,
        "provenance": provenance(config),
        "config": config,
    }
    write_json(out / "result.json", result)
    return result


def summarise_predictions(pred: pd.DataFrame, config: Config) -> dict[str, Any]:
    return summarise(
        pred.y_true.to_numpy(),
        pred.p_drowsy.to_numpy(),
        pred.subject.to_numpy(),
        pred.repeat.to_numpy(),
        config["bootstrap_samples"],
        config["seed"],
    )


def train_final(model: str, ds: EEGDataset, config: Config) -> None:
    """Fit on all subjects, for windows from outside the dataset. Has no test score."""
    kind = "signals" if CARD_BY_ID[model].family == "deep" else "features"
    data = build_inputs(ds, config)[kind]
    clf = fit_classifier(model, data, ds.y, ds.subjects, config, config["seed"], grouped=True)
    meta = {"model": model, "held_out_subject": None, "seed": config["seed"]}
    Predictor(clf, config, meta).save(final_model_path(model))


def _matches(a: Any, b: Any) -> bool:
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(np.allclose(a[k], b[k], atol=1e-9) for k in a)
    return a == b


def verify_results() -> list[str]:
    """Recompute every saved metric from its saved predictions. Returns mismatches."""
    problems = []
    for path in sorted(RESULTS.glob("*/*/result.json")):
        saved = json.loads(path.read_text(encoding="utf-8"))
        fresh = summarise_predictions(pd.read_csv(path.parent / "predictions.csv"), saved["config"])
        for key in ("metrics", "confusion", "subject_accuracy", "ci95"):
            if not _matches(saved[key], fresh[key]):
                problems.append(f"{path.parent.relative_to(RESULTS)}: {key}")
    return problems
