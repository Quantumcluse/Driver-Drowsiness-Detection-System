"""Paired comparisons with the subject, not the window, as the unit of evidence."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

from drowsiness.config import RESULTS, Config
from drowsiness.evaluation.runner import provenance, write_json
from drowsiness.models.registry import CARDS


def holm(p: list[float]) -> list[float]:
    """Holm step-down adjustment for multiple comparisons."""
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted.tolist()


def _subject_accuracy(protocol: str) -> dict[str, np.ndarray]:
    out = {}
    for card in CARDS:
        path = RESULTS / protocol / card.id / "result.json"
        if path.exists():
            rows = json.loads(path.read_text(encoding="utf-8"))["per_subject"]
            out[card.id] = np.array([r["accuracy"] for r in rows])
    return out


def _test(a: np.ndarray, b: np.ndarray) -> float:
    return float(wilcoxon(a, b).pvalue) if np.any(a != b) else 1.0


def compare_models(config: Config) -> dict[str, Any]:
    loso, window = _subject_accuracy("loso"), _subject_accuracy("window_kfold")
    reference = max(loso, key=lambda m: loso[m].mean())
    others = [m for m in loso if m != reference]
    raw = [_test(loso[reference], loso[m]) for m in others]
    versus_best = [
        {
            "model": m,
            "mean_difference": float((loso[reference] - loso[m]).mean()),
            "subjects_better": int((loso[reference] > loso[m]).sum()),
            "p_value": p,
            "p_holm": q,
        }
        for m, p, q in zip(others, raw, holm(raw), strict=True)
    ]
    shared = [m for m in loso if m in window]
    raw = [_test(window[m], loso[m]) for m in shared]
    gap = [
        {
            "model": m,
            "window_kfold": float(window[m].mean()),
            "loso": float(loso[m].mean()),
            "gap": float((window[m] - loso[m]).mean()),
            "p_value": p,
            "p_holm": q,
        }
        for m, p, q in zip(shared, raw, holm(raw), strict=True)
    ]
    result = {
        "test": "Two-sided Wilcoxon signed-rank on per-subject accuracy (n = 11), Holm-adjusted",
        "reference_model": reference,
        "versus_best": versus_best,
        "leakage_gap": gap,
        "provenance": provenance(config),
    }
    write_json(RESULTS / "comparison.json", result)
    return result
