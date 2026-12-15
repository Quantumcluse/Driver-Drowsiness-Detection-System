"""Re-run the V1 experiment as published, then test what its 86.2% means."""

from __future__ import annotations

import pickle
import warnings
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import (
    LeaveOneGroupOut,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from drowsiness.config import RESULTS, ROOT, Config
from drowsiness.data.dataset import EEGDataset
from drowsiness.evaluation.runner import provenance, write_json
from drowsiness.features import extract_v1

PUBLISHED = {
    "xgboost": 0.8617,
    "random_forest": 0.8395,
    "svm_rbf": 0.8123,
    "logistic_regression": 0.6815,
}


def _v1_model(name: str) -> Any:
    """The exact V1 settings."""
    if name == "xgboost":
        return XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            random_state=42,
            eval_metric="logloss",
        )
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    if name == "svm_rbf":
        return make_pipeline(StandardScaler(), SVC(C=1, gamma="scale", random_state=42))
    return LogisticRegression(solver="liblinear", random_state=42)


def _fit_score(name: str, X: np.ndarray, y: np.ndarray, tr: np.ndarray, te: np.ndarray) -> float:
    return float(accuracy_score(y[te], _v1_model(name).fit(X[tr], y[tr]).predict(X[te])))


def run_legacy(ds: EEGDataset, config: Config) -> dict[str, Any]:
    warnings.filterwarnings("ignore")  # V1's unscaled logistic regression never converges
    X, _ = extract_v1(ds.X, config["dataset"]["sfreq"])
    y, g = ds.y, ds.subjects
    everything = np.arange(len(y))
    tr, te = train_test_split(everything, test_size=0.2, random_state=42, stratify=y)

    models = {}
    for name, published in PUBLISHED.items():
        pred = _v1_model(name).fit(X[tr], y[tr]).predict(X[te])
        loso = [_fit_score(name, X, y, a, b) for a, b in LeaveOneGroupOut().split(X, y, g)]
        models[name] = {
            "published_accuracy": published,
            "holdout_accuracy": float(accuracy_score(y[te], pred)),
            "holdout_macro_f1": float(f1_score(y[te], pred, average="macro")),
            "holdout_confusion": confusion_matrix(y[te], pred).tolist(),
            "loso_accuracy_mean": float(np.mean(loso)),
            "loso_accuracy_std": float(np.std(loso, ddof=1)),
            "loso_accuracy_per_subject": [round(a, 4) for a in loso],
        }

    random_splits = []
    for seed in range(20):
        a, b = train_test_split(everything, test_size=0.2, random_state=seed, stratify=y)
        random_splits.append(_fit_score("xgboost", X, y, a, b))

    with open(ROOT / "models" / "best_xgboost_model.pkl", "rb") as fh:
        shipped = pickle.load(fh)
    probe = cross_val_predict(
        RandomForestClassifier(300, random_state=0, n_jobs=-1),
        X,
        g,
        cv=StratifiedKFold(5, shuffle=True, random_state=0),
    )
    result = {
        "split": {
            "n_train": len(tr),
            "n_test": len(te),
            "seed": 42,
            "subjects_in_both": len(set(g[tr]) & set(g[te])),
        },
        "models": models,
        "xgboost_20_random_splits": {
            "mean": float(np.mean(random_splits)),
            "std": float(np.std(random_splits, ddof=1)),
            "min": min(random_splits),
            "max": max(random_splits),
        },
        "shipped_pickle": {
            "holdout_accuracy": float(accuracy_score(y[te], shipped.predict(X[te]))),
            "train_accuracy": float(accuracy_score(y[tr], shipped.predict(X[tr]))),
        },
        "subject_identification": {
            "accuracy": float(accuracy_score(g, probe)),
            "majority_baseline": float(np.bincount(g).max() / len(g)),
        },
        "provenance": provenance(config),
    }
    write_json(RESULTS / "legacy_v1.json", result)
    return result
