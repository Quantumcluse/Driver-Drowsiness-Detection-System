"""Explanations, always computed on subjects the explained model never saw.

Two complementary views:

1. Swap importance (all models). One frequency band or one channel of each window is
   replaced with the same part of another window from the same person, and the loss in
   ROC-AUC is measured. The swap happens in the raw signal, so feature-based and
   neural models are compared on equal terms.
2. Feature contributions (XGBoost, logistic regression). Exact additive attributions in
   log-odds: TreeSHAP for the trees, coefficient x standardised value for the linear
   model. Random forest gets impurity importance, which has no direction.

These describe what a model relies on. They are not evidence about brain mechanisms.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import xgboost as xgb
from scipy.stats import spearmanr, ttest_1samp
from sklearn.metrics import roc_auc_score

from drowsiness.config import EXPLANATIONS, Config
from drowsiness.data.dataset import CHANNELS, EEGDataset
from drowsiness.evaluation.runner import provenance, write_json
from drowsiness.features import extract
from drowsiness.models.classical import ClassicalClassifier
from drowsiness.models.registry import Predictor, fold_model_path
from drowsiness.signal import band_powers, preprocess, psd, swap_band

log = logging.getLogger(__name__)

ADDITIVE = ("xgboost", "logistic_regression")
N_SWAPS = 3
N_TOP = 15
N_POINTS = 300


def feature_names(config: Config) -> list[str]:
    dummy = np.random.default_rng(0).normal(size=(1, len(CHANNELS), 384))
    return extract(dummy, config["features"], config["dataset"]["sfreq"])[1]


def contributions(clf: ClassicalClassifier, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(contributions, baseline) in log-odds. Rows sum with the baseline to clf.decision(F)."""
    model = clf.pipeline_[-1]
    if clf.name == "xgboost":
        raw = model.get_booster().predict(xgb.DMatrix(F), pred_contribs=True)
        return raw[:, :-1].astype(np.float64), raw[:, -1].astype(np.float64)
    if clf.name == "logistic_regression":
        out = np.zeros_like(F)
        keep = clf.pipeline_["select"].get_support()
        out[:, keep] = clf.pipeline_["scale"].transform(F)[:, keep] * model.coef_[0]
        return out, np.full(len(F), model.intercept_[0])
    raise ValueError(f"{clf.name} has no exact additive explanation")


def _summary(drops: np.ndarray) -> dict[str, float]:
    return {"mean": float(drops.mean()), "std": float(drops.std(ddof=1))}


def swap_importance(name: str, ds: EEGDataset, config: Config) -> dict[str, Any]:
    """Loss of within-subject ROC-AUC when a band or channel is swapped between windows."""
    bands, sfreq = config["features"]["bands"], config["dataset"]["sfreq"]
    subjects = np.unique(ds.subjects)
    band_drop = np.zeros((len(subjects), len(bands)))
    channel_drop = np.zeros((len(subjects), len(CHANNELS)))
    for i, s in enumerate(subjects):
        model = Predictor.load(fold_model_path(name, s))
        X, y = ds.X[ds.subjects == s], ds.y[ds.subjects == s]
        base = roc_auc_score(y, model.predict_proba(X))
        rng = np.random.default_rng(config["seed"] + i)
        for _ in range(N_SWAPS):
            donor = X[rng.permutation(len(X))]
            for b, (lo, hi) in enumerate(bands.values()):
                p = model.predict_proba(swap_band(X, donor, lo, hi, sfreq))
                band_drop[i, b] += (base - roc_auc_score(y, p)) / N_SWAPS
            for c in range(len(CHANNELS)):
                swapped = X.copy()
                swapped[:, c] = donor[:, c]
                p = model.predict_proba(swapped)
                channel_drop[i, c] += (base - roc_auc_score(y, p)) / N_SWAPS
        log.info("swap importance %s, subject %d done", name, s)
    return {
        "metric": "Drop in within-subject ROC-AUC on held-out subjects",
        "bands": [{"band": b, **_summary(band_drop[:, j])} for j, b in enumerate(bands)],
        "channels": [
            {"channel": c, **_summary(channel_drop[:, j])} for j, c in enumerate(CHANNELS)
        ],
    }


def _grouped(scores: np.ndarray, names: list[str]) -> dict[str, list[dict[str, Any]]]:
    """Share of the total attribution per channel and per feature type."""
    total = scores.sum()
    out: dict[str, list[dict[str, Any]]] = {}
    for part, key in ((0, "by_channel"), (1, "by_type")):
        labels = np.array([n.split("|")[part] for n in names])
        out[key] = [
            {"name": str(label), "share": float(scores[labels == label].sum() / total)}
            for label in dict.fromkeys(labels)
        ]
    return out


def feature_importance(name: str, ds: EEGDataset, config: Config) -> dict[str, Any] | None:
    names = feature_names(config)
    if name == "random_forest":
        forests = []
        for s in np.unique(ds.subjects):
            clf = Predictor.load(fold_model_path(name, s)).classifier
            assert isinstance(clf, ClassicalClassifier)
            forests.append(clf.pipeline_[-1].feature_importances_)
        scores = np.mean(forests, axis=0)
        top = np.argsort(scores)[::-1][:N_TOP]
        return {
            "method": "Impurity importance, averaged over the 11 LOSO models",
            "signed": False,
            "top": [{"feature": names[j], "importance": float(scores[j])} for j in top],
            **_grouped(scores, names),
        }
    if name not in ADDITIVE:
        return None

    C, F = np.zeros((len(ds), len(names))), np.zeros((len(ds), len(names)))
    for s in np.unique(ds.subjects):
        m = ds.subjects == s
        model = Predictor.load(fold_model_path(name, s))
        assert isinstance(model.classifier, ClassicalClassifier)
        F[m] = model.prepare(ds.X[m])
        C[m], _ = contributions(model.classifier, F[m])
    scores = np.abs(C).mean(0)
    top = np.argsort(scores)[::-1][:N_TOP]
    sample = np.random.default_rng(config["seed"]).permutation(len(ds))[:N_POINTS]
    rows = []
    for j in top:
        rank = F[:, j].argsort().argsort() / (len(ds) - 1)  # 0 = lowest value, 1 = highest
        rows.append(
            {
                "feature": names[j],
                "importance": float(scores[j]),
                # > 0: higher values push towards "drowsy"
                "direction": float(spearmanr(F[:, j], C[:, j]).statistic),
                "points": [[round(float(C[i, j]), 4), round(float(rank[i]), 3)] for i in sample],
            }
        )
    method = "TreeSHAP values" if name == "xgboost" else "Coefficient × standardised feature value"
    return {
        "method": f"{method} (log-odds) on held-out subjects",
        "signed": True,
        "top": rows,
        **_grouped(scores, names),
    }


def class_contrast(ds: EEGDataset, config: Config) -> dict[str, Any]:
    """Model-free view: how log band power differs between a person's two states."""
    bands, sfreq = config["features"]["bands"], config["dataset"]["sfreq"]
    S = preprocess(ds.X, config["preprocessing"], sfreq)
    f, pxx = psd(S, sfreq, config["features"]["welch_segment"])
    db = 10 * np.log10(band_powers(f, pxx, bands) + 1e-12)
    keep = (f >= 1) & (f <= 45)
    log_psd = 10 * np.log10(pxx[..., keep] + 1e-12)
    subjects = np.unique(ds.subjects)

    def per_subject(values: np.ndarray, label: int) -> np.ndarray:
        return np.stack([values[(ds.subjects == s) & (ds.y == label)].mean(0) for s in subjects])

    diff = per_subject(db, 1) - per_subject(db, 0)  # subjects x channels x bands
    t = ttest_1samp(diff, 0, axis=0)
    spectra = {
        label: per_subject(log_psd, k).mean(0).round(3).tolist()
        for k, label in enumerate(("alert", "drowsy"))
    }
    return {
        "unit": "dB, drowsy minus alert, averaged over subjects",
        "channels": CHANNELS,
        "bands": [
            {
                "band": b,
                "range": bands[b],
                "difference": diff[..., j].mean(0).round(4).tolist(),
                "p_value": t.pvalue[:, j].round(5).tolist(),
            }
            for j, b in enumerate(bands)
        ],
        "psd": {"freqs": f[keep].tolist(), **spectra},
    }


def explain_model(name: str, ds: EEGDataset, config: Config) -> dict[str, Any]:
    result = {
        "model": name,
        "swap": swap_importance(name, ds, config),
        "features": feature_importance(name, ds, config),
        "provenance": provenance(config),
    }
    write_json(EXPLANATIONS / f"{name}.json", result)
    write_json(EXPLANATIONS / "class_contrast.json", class_contrast(ds, config))
    return result
