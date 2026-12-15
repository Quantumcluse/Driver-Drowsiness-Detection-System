"""Feature-based classifiers: tuned scikit-learn pipelines with Platt calibration."""

from __future__ import annotations

import os
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

# scikit-learn 1.10 renames C to alpha = 1/C. C is kept so older versions also work.
warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)
os.environ.setdefault(  # the same filter for joblib worker processes
    "PYTHONWARNINGS", "ignore::FutureWarning:sklearn.linear_model._logistic"
)

JOBS = 4  # inner folds run in parallel; each estimator is single-threaded
Splits = Sequence[tuple[np.ndarray, np.ndarray]]


def build_pipeline(name: str, params: dict[str, Any], seed: int) -> Pipeline:
    """Scaling and selection sit inside the pipeline, so they only ever see training folds."""
    if name in ("logistic_regression", "svm_rbf"):
        clf = (
            LogisticRegression(max_iter=5000, **params)
            if name == "logistic_regression"
            else SVC(kernel="rbf", gamma="scale", **params)
        )
        return Pipeline(
            [("scale", StandardScaler()), ("select", SelectKBest(f_classif)), ("clf", clf)]
        )
    # Trees are invariant to monotone scaling and do their own selection.
    if name == "random_forest":
        return Pipeline([("clf", RandomForestClassifier(random_state=seed, n_jobs=1, **params))])
    if name == "xgboost":
        return Pipeline(
            [("clf", XGBClassifier(random_state=seed, n_jobs=1, eval_metric="logloss", **params))]
        )
    raise ValueError(f"Unknown classical model: {name!r}")


def _score_method(pipe: Pipeline) -> str:
    return "decision_function" if hasattr(pipe[-1], "decision_function") else "predict_proba"


def _to_logit(raw: np.ndarray) -> np.ndarray:
    """Unbounded score: the decision value, or the log-odds of a probability."""
    if raw.ndim == 1:
        return raw.astype(np.float64)
    p = np.clip(raw[:, 1].astype(np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class ClassicalClassifier:
    """Grid search on inner splits, then Platt scaling on inner out-of-fold scores.

    Outputs are calibrated probabilities. The 0.5 cut-off on them is the decision
    rule, so nothing about thresholds is chosen on test data.
    """

    input_kind = "features"

    def __init__(self, name: str, spec: dict[str, Any], seed: int, scoring: str = "roc_auc"):
        self.name, self.spec, self.seed, self.scoring = name, spec, seed, scoring

    def fit(self, F: np.ndarray, y: np.ndarray, inner: Splits) -> ClassicalClassifier:
        pipe = build_pipeline(self.name, self.spec.get("params", {}), self.seed)
        search = GridSearchCV(
            pipe, self.spec["grid"], scoring=self.scoring, cv=list(inner), n_jobs=JOBS
        )
        search.fit(F, y)
        self.pipeline_: Pipeline = search.best_estimator_
        self.info_: dict[str, Any] = {
            "best_params": {k.split("__")[-1]: v for k, v in search.best_params_.items()},
            "inner_score": float(search.best_score_),
        }
        oof = cross_val_predict(
            clone(self.pipeline_),
            F,
            y,
            cv=list(inner),
            method=_score_method(self.pipeline_),
            n_jobs=JOBS,
        )
        self.platt_ = LogisticRegression(C=1e6).fit(_to_logit(oof)[:, None], y)
        return self

    def decision(self, F: np.ndarray) -> np.ndarray:
        return _to_logit(getattr(self.pipeline_, _score_method(self.pipeline_))(F))

    def predict_proba(self, F: np.ndarray) -> np.ndarray:
        """Calibrated probability of the drowsy class."""
        return self.platt_.predict_proba(self.decision(F)[:, None])[:, 1]
