"""How much do preprocessing and feature choices matter for unseen subjects?

Two fixed, untuned models are run under LOSO for each variant. These numbers are
descriptive. They were not used to choose the headline configuration, because
picking the best variant by its LOSO score would be tuning on the test subjects.
"""

from __future__ import annotations

import copy
import logging
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut

from drowsiness.config import RESULTS, Config
from drowsiness.data.dataset import EEGDataset
from drowsiness.evaluation.runner import provenance, subject_standardise, write_json
from drowsiness.features import extract
from drowsiness.models.classical import build_pipeline
from drowsiness.signal import preprocess

log = logging.getLogger(__name__)

RAW = {"detrend": False, "bandpass": None, "reference": "none"}

# id, label, preprocessing overrides, feature set, feature subset, per-subject standardisation
VARIANTS: list[tuple[str, str, dict[str, Any], str, str | None, bool]] = [
    ("v1_features", "V1 features, no filtering", RAW, "v1", None, False),
    ("v2_unfiltered", "V2 features, no filtering", RAW, "v2", None, False),
    ("v2_default", "V2 features, 1–45 Hz (default)", {}, "v2", None, False),
    ("v2_car", "Default + common average reference", {"reference": "car"}, "v2", None, False),
    ("v2_log_power", "Only absolute log power", {}, "v2", "log_", False),
    ("v2_relative", "Only relative power", {}, "v2", "rel_", False),
    ("v2_subject_norm", "Default + per-subject standardisation", {}, "v2", None, True),
]
FIXED_MODELS: dict[str, dict[str, Any]] = {
    "logistic_regression": {"C": 0.001},
    "xgboost": {
        "n_estimators": 150,
        "max_depth": 2,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.3,
        "min_child_weight": 5,
        "max_bin": 64,
    },
}


def _loso(name: str, F: np.ndarray, ds: EEGDataset, seed: int) -> dict[str, Any]:
    acc, auc = [], []
    for tr, te in LeaveOneGroupOut().split(F, ds.y, ds.subjects):
        pipe = build_pipeline(name, FIXED_MODELS[name], seed)
        if name == "logistic_regression":
            pipe.set_params(select__k="all")
        p = pipe.fit(F[tr], ds.y[tr]).predict_proba(F[te])[:, 1]
        acc.append(float(((p >= 0.5) == ds.y[te]).mean()))
        auc.append(float(roc_auc_score(ds.y[te], p)))
    return {
        "accuracy_mean": float(np.mean(acc)),
        "accuracy_std": float(np.std(acc, ddof=1)),
        "auc_mean": float(np.mean(auc)),
        "auc_std": float(np.std(auc, ddof=1)),
    }


def run_ablation(ds: EEGDataset, config: Config) -> dict[str, Any]:
    sfreq = config["dataset"]["sfreq"]
    rows = []
    for vid, label, overrides, feature_set, prefix, norm in VARIANTS:
        cfg = copy.deepcopy(config)
        cfg["preprocessing"] |= overrides
        cfg["features"]["set"] = feature_set
        F, names = extract(preprocess(ds.X, cfg["preprocessing"], sfreq), cfg["features"], sfreq)
        if prefix:
            F = F[:, [i for i, n in enumerate(names) if n.split("|")[1].startswith(prefix)]]
        if norm:
            F = subject_standardise({"features": F, "signals": ds.X}, ds.subjects)["features"]
        scores = {m: _loso(m, F, ds, config["seed"]) for m in FIXED_MODELS}
        log.info("ablation %s %s", vid, {m: round(s["auc_mean"], 3) for m, s in scores.items()})
        rows.append({"id": vid, "label": label, "n_features": F.shape[1], "models": scores})
    result = {
        "protocol": "loso",
        "note": "Fixed, untuned models. Not used to select the headline configuration.",
        "model_settings": FIXED_MODELS,
        "variants": rows,
        "provenance": provenance(config),
    }
    write_json(RESULTS / "ablation.json", result)
    return result
