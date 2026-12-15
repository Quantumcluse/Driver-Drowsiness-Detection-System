"""Metrics, curves and uncertainty. Drowsy (1) is the positive class."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def _bins(p: np.ndarray, n: int) -> np.ndarray:
    return np.minimum((p * n).astype(int), n - 1)


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    idx = _bins(p, bins)
    gaps = [
        abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in np.unique(idx)
    ]
    return float(sum(gaps))


def classification_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    pred = (p >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(recall_score(y, pred, pos_label=0, zero_division=0)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
    }


def _thin(a: np.ndarray, b: np.ndarray, n: int = 150) -> tuple[list[float], list[float]]:
    keep = np.unique(np.linspace(0, len(a) - 1, n).astype(int))
    return np.round(a[keep], 4).tolist(), np.round(b[keep], 4).tolist()


def curves(y: np.ndarray, p: np.ndarray, bins: int = 10) -> dict[str, Any]:
    fpr, tpr = _thin(*roc_curve(y, p)[:2])
    precision, recall, _ = precision_recall_curve(y, p)
    rec, prec = _thin(recall[::-1], precision[::-1])
    idx = _bins(p, bins)
    return {
        "roc": {"fpr": fpr, "tpr": tpr},
        "pr": {"recall": rec, "precision": prec},
        "reliability": [
            {
                "predicted": round(float(p[idx == b].mean()), 4),
                "observed": round(float(y[idx == b].mean()), 4),
                "count": int((idx == b).sum()),
            }
            for b in np.unique(idx)
        ],
    }


def confusion(y: np.ndarray, p: np.ndarray) -> list[list[int]]:
    """Rows are true alert/drowsy, columns are predicted alert/drowsy."""
    return confusion_matrix(y, (p >= 0.5).astype(int), labels=[0, 1]).tolist()


def subject_bootstrap(
    y: np.ndarray, p: np.ndarray, subjects: np.ndarray, n: int, seed: int
) -> dict[str, list[float]]:
    """95% intervals from resampling whole subjects.

    Windows from one person are correlated. Resampling windows would treat 2022 of
    them as independent evidence, when there are only 11 independent people.
    """
    rng = np.random.default_rng(seed)
    ids = np.unique(subjects)
    rows = {s: np.flatnonzero(subjects == s) for s in ids}
    draws: dict[str, list[float]] = {"accuracy": [], "macro_f1": [], "roc_auc": []}
    for _ in range(n):
        idx = np.concatenate([rows[s] for s in rng.choice(ids, len(ids))])
        yy, pp = y[idx], p[idx]
        pred = (pp >= 0.5).astype(int)
        wrong = int((pred != yy).sum())
        hits = [int(((pred == c) & (yy == c)).sum()) for c in (0, 1)]
        draws["accuracy"].append(1 - wrong / len(yy))
        draws["macro_f1"].append(float(np.mean([2 * h / (2 * h + wrong) for h in hits])))
        draws["roc_auc"].append(float(roc_auc_score(yy, pp)))
    return {k: np.percentile(v, [2.5, 97.5]).round(4).tolist() for k, v in draws.items()}


def summarise(
    y: np.ndarray, p: np.ndarray, subjects: np.ndarray, repeats: np.ndarray, n_boot: int, seed: int
) -> dict[str, Any]:
    """Every reported number for one experiment, derived only from saved predictions.

    Repeats are pooled: each window appears once per repeat.
    """
    n_repeats = len(np.unique(repeats))
    per_subject = []
    for s in np.unique(subjects):
        m = subjects == s
        row = classification_metrics(y[m], p[m])
        per_subject.append(
            {
                "subject": int(s),
                "windows": int(m.sum() / n_repeats),
                **{k: row[k] for k in ("accuracy", "macro_f1", "recall", "precision", "roc_auc")},
            }
        )
    acc = np.array([r["accuracy"] for r in per_subject])
    return {
        "metrics": classification_metrics(y, p),
        "ci95": subject_bootstrap(y, p, subjects, n_boot, seed),
        "subject_accuracy": {
            "mean": float(acc.mean()),
            "std": float(acc.std(ddof=1)),
            "min": float(acc.min()),
            "max": float(acc.max()),
        },
        "repeat_accuracy": [
            classification_metrics(y[repeats == r], p[repeats == r])["accuracy"]
            for r in np.unique(repeats)
        ],
        "confusion": confusion(y, p),
        "curves": curves(y, p),
        "per_subject": per_subject,
    }
