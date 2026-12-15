"""Model catalogue, plus the bundle that takes a raw EEG window to a probability."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from drowsiness.config import MODELS, Config
from drowsiness.features import extract
from drowsiness.models.classical import ClassicalClassifier
from drowsiness.models.deep import DeepClassifier
from drowsiness.signal import preprocess


@dataclass(frozen=True)
class ModelCard:
    id: str
    name: str
    family: str  # classical | deep
    stochastic: bool
    summary: str


CARDS = [
    ModelCard(
        "logistic_regression",
        "Logistic regression",
        "classical",
        False,
        "L2-regularised linear model on standardised features.",
    ),
    ModelCard(
        "svm_rbf",
        "SVM (RBF)",
        "classical",
        False,
        "Kernel classifier on standardised features.",
    ),
    ModelCard(
        "random_forest",
        "Random forest",
        "classical",
        True,
        "300 decorrelated decision trees.",
    ),
    ModelCard(
        "xgboost",
        "XGBoost",
        "classical",
        True,
        "Gradient-boosted shallow trees. The headline model of V1.",
    ),
    ModelCard(
        "cnn1d",
        "1D CNN",
        "deep",
        True,
        "V1 architecture: two temporal convolutions and a dense head.",
    ),
    ModelCard(
        "cnn_lstm",
        "CNN-LSTM",
        "deep",
        True,
        "V1 architecture: the same convolutions followed by an LSTM.",
    ),
    ModelCard(
        "eegnet",
        "EEGNet",
        "deep",
        True,
        "Compact depthwise-separable network designed for EEG.",
    ),
]
CARD_BY_ID = {c.id: c for c in CARDS}


def make_classifier(name: str, config: Config, seed: int) -> ClassicalClassifier | DeepClassifier:
    spec = config["models"][name]
    if CARD_BY_ID[name].family == "deep":
        return DeepClassifier(name, spec, seed)
    return ClassicalClassifier(name, spec, seed, config["tuning"]["scoring"])


@dataclass
class Predictor:
    """A fitted classifier saved together with the preprocessing it was trained on."""

    classifier: ClassicalClassifier | DeepClassifier
    config: Config
    metadata: dict[str, Any]

    def prepare(self, X: np.ndarray) -> np.ndarray:
        """Raw microvolt windows to the classifier's own input representation."""
        sfreq = self.config["dataset"]["sfreq"]
        S = preprocess(X, self.config["preprocessing"], sfreq)
        if self.classifier.input_kind == "signals":
            return S
        return extract(S, self.config["features"], sfreq)[0]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.classifier.predict_proba(self.prepare(X))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path: Path) -> Predictor:
        return joblib.load(path)


def fold_model_path(name: str, subject: int) -> Path:
    """Model trained on everyone except `subject`."""
    return MODELS / name / f"without_subject_{subject:02d}.joblib"


def final_model_path(name: str) -> Path:
    """Model trained on all 11 subjects, for data from outside the dataset."""
    return MODELS / name / "all_subjects.joblib"
