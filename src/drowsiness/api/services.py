"""Everything the endpoints need: artifact loading, signal views and inference."""

from __future__ import annotations

import io
import json
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from drowsiness.config import EXPLANATIONS, RESULTS, Config, load_config
from drowsiness.data.dataset import (
    CHANNELS,
    LABELS,
    N_CHANNELS,
    N_SAMPLES,
    DataValidationError,
    EEGDataset,
    load_dataset,
    validate_windows,
)
from drowsiness.evaluation.splits import PROTOCOLS
from drowsiness.explain import ADDITIVE, contributions, feature_names
from drowsiness.models.classical import ClassicalClassifier
from drowsiness.models.deep import count_parameters
from drowsiness.models.registry import (
    CARD_BY_ID,
    CARDS,
    Predictor,
    final_model_path,
    fold_model_path,
)
from drowsiness.signal import band_powers, preprocess, psd


class NotFoundError(LookupError):
    """The requested artifact, model or window does not exist."""


@lru_cache
def config() -> Config:
    return load_config()


@lru_cache
def dataset() -> EEGDataset:
    return load_dataset(config())


@lru_cache(maxsize=32)
def _predictor(model: str, held_out: int | None) -> Predictor:
    path = final_model_path(model) if held_out is None else fold_model_path(model, held_out)
    if not path.exists():
        raise NotFoundError(f"No trained weights for {model!r}. Run `drowsiness run` first.")
    return Predictor.load(path)


@lru_cache(maxsize=64)
def _read(path: str, _mtime: float) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def read_artifact(path: Any) -> Any:
    """Parsed JSON, re-read whenever the file changes on disk."""
    if not path.exists():
        raise NotFoundError(f"{path.name} has not been generated yet")
    return _read(str(path), path.stat().st_mtime)


def require_model(model: str) -> None:
    if model not in CARD_BY_ID:
        raise NotFoundError(f"Unknown model {model!r}. Available: {', '.join(CARD_BY_ID)}")


def ready_models() -> list[str]:
    return [c.id for c in CARDS if final_model_path(c.id).exists()]


def list_models() -> list[dict[str, Any]]:
    ready = ready_models()
    return [
        {
            "id": c.id,
            "name": c.name,
            "family": c.family,
            "summary": c.summary,
            "input": "30 × 384 filtered EEG samples" if c.family == "deep" else "450 features",
            "calibrated": c.family == "classical",
            "parameters": count_parameters(c.id) if c.family == "deep" else None,
            "explanations": (EXPLANATIONS / f"{c.id}.json").exists(),
            "ready": c.id in ready,
        }
        for c in CARDS
    ]


def list_protocols() -> list[dict[str, Any]]:
    return [{"id": k, **v} for k, v in PROTOCOLS.items()]


def list_experiments() -> list[dict[str, Any]]:
    rows = []
    for protocol in PROTOCOLS:
        for card in CARDS:
            path = RESULTS / protocol / card.id / "result.json"
            if not path.exists():
                continue
            r = read_artifact(path)
            rows.append(
                {
                    **{k: r[k] for k in ("protocol", "model", "repeats", "metrics", "ci95")},
                    "subject_accuracy": r["subject_accuracy"],
                    "fit_seconds": float(np.mean([f["fit_seconds"] for f in r["folds"]])),
                    "predict_ms_per_window": float(
                        np.mean([f["predict_ms_per_window"] for f in r["folds"]])
                    ),
                    **{k: r["provenance"][k] for k in ("created", "config_hash", "git_commit")},
                }
            )
    return rows


def experiment(protocol: str, model: str) -> dict[str, Any]:
    require_model(model)
    if protocol not in PROTOCOLS:
        raise NotFoundError(f"Unknown protocol {protocol!r}. Available: {', '.join(PROTOCOLS)}")
    return read_artifact(RESULTS / protocol / model / "result.json")


def dataset_info() -> dict[str, Any]:
    # The feature table ships with the repository, so this works without the raw data.
    from drowsiness.config import ROOT

    table = pd.read_csv(ROOT / "data" / "EEG_features.csv", usecols=["state", "subject"])
    counts = table.groupby(["subject", "state"]).size().unstack()
    return {
        "name": "EEG driver drowsiness dataset",
        "author": "Jian Cui",
        "url": "https://figshare.com/articles/dataset/EEG_driver_drowsiness_dataset/14273687",
        "source_study": "Cao et al. (2019), Multi-channel EEG recordings during a "
        "sustained-attention driving task, Scientific Data 6:19",
        "windows": len(table),
        "channels": CHANNELS,
        "sfreq": config()["dataset"]["sfreq"],
        "samples_per_window": N_SAMPLES,
        "subjects": [
            {"subject": int(s), "alert": int(r[0]), "drowsy": int(r[1])}
            for s, r in counts.iterrows()
        ],
        "bands": config()["features"]["bands"],
        "preprocessing": config()["preprocessing"],
        "limitations": [
            "11 people, one recording session each, in a driving simulator.",
            "Labels come from reaction time to lane drifts, not a clinical measure.",
            "Ambiguous intermediate states were removed by the dataset author.",
            "Classes were balanced. Drowsiness is much rarer in real driving.",
        ],
    }


def get_window(index: int) -> tuple[np.ndarray, int, int]:
    ds = dataset()
    if not 0 <= index < len(ds):
        raise NotFoundError(f"Window {index} does not exist (0 to {len(ds) - 1})")
    return ds.X[index], int(ds.y[index]), int(ds.subjects[index])


def signal_view(index: int, low: float, high: float, reference: str) -> dict[str, Any]:
    x, y, subject = get_window(index)
    cfg = config()
    sfreq = cfg["dataset"]["sfreq"]
    steps = cfg["preprocessing"] | {"bandpass": [low, high], "reference": reference}
    filtered = preprocess(x, steps, sfreq)
    # Spectra always use the configured pipeline, i.e. what the models see.
    f, pxx = psd(preprocess(x, cfg["preprocessing"], sfreq), sfreq, 128)
    bands = cfg["features"]["bands"]
    power = band_powers(f, pxx, bands)
    share = power / power.sum(-1, keepdims=True)
    keep = (f >= 1) & (f <= 45)
    return {
        "index": index,
        "subject": subject,
        "state": LABELS[y],
        "sfreq": sfreq,
        "channels": CHANNELS,
        "raw": x.round(2).tolist(),
        "filtered": filtered.round(2).tolist(),
        "filter": {"low": low, "high": high, "reference": reference},
        "psd_freqs": f[keep].tolist(),
        "psd_db": (10 * np.log10(pxx[:, keep] + 1e-12)).round(2).tolist(),
        "band_db": {
            b: (10 * np.log10(power[:, j] + 1e-12)).round(2).tolist() for j, b in enumerate(bands)
        },
        "band_share": {b: share[:, j].round(4).tolist() for j, b in enumerate(bands)},
    }


def window_csv(index: int) -> str:
    x, _, _ = get_window(index)
    return pd.DataFrame(x.T, columns=CHANNELS).to_csv(index=False, float_format="%.5f")


def parse_upload(content: bytes) -> np.ndarray:
    """CSV of one window: 384 rows x 30 channel columns, with or without a header."""
    try:
        frame = pd.read_csv(io.BytesIO(content), header=None, dtype=str)
        first = frame.iloc[0].str.strip()
        if pd.to_numeric(first, errors="coerce").isna().all():
            lookup = {c.lower(): c for c in CHANNELS}
            names = [lookup.get(str(v).lower()) for v in first]
            if None in names or len(set(names)) != N_CHANNELS:
                raise DataValidationError(f"Header must name these channels: {', '.join(CHANNELS)}")
            frame = frame.iloc[1:].set_axis(names, axis=1)[CHANNELS]
        values = frame.to_numpy(dtype=np.float64)
    except DataValidationError:
        raise
    except (ValueError, UnicodeDecodeError, pd.errors.ParserError) as exc:
        raise DataValidationError("The file is not a numeric CSV") from exc
    if values.shape != (N_SAMPLES, N_CHANNELS):
        raise DataValidationError(
            f"Expected {N_SAMPLES} rows × {N_CHANNELS} columns (3 s at 128 Hz), "
            f"got {values.shape[0]} × {values.shape[1]}"
        )
    return validate_windows(values.T)[0]


def _explain(predictor: Predictor, x: np.ndarray, n_top: int = 10) -> dict[str, Any] | None:
    clf = predictor.classifier
    if clf.name not in ADDITIVE or not isinstance(clf, ClassicalClassifier):
        return None
    values, base = contributions(clf, predictor.prepare(x[None]))
    row, names = values[0], feature_names(predictor.config)
    top = np.argsort(np.abs(row))[::-1][:n_top]
    channel = np.array([n.split("|")[0] for n in names])
    return {
        "baseline": float(base[0]),
        "top": [{"feature": names[j], "value": float(row[j])} for j in top],
        "by_channel": {c: float(row[channel == c].sum()) for c in CHANNELS},
        "remaining": float(row.sum() - row[top].sum()),
    }


def predict(x: np.ndarray, models: list[str], held_out: int | None) -> list[dict[str, Any]]:
    """Run models on one raw window. `held_out` selects weights that never saw that subject."""
    out = []
    for name in models:
        require_model(name)
        predictor = _predictor(name, held_out)
        p = float(predictor.predict_proba(x[None])[0])
        trained = "all 11 subjects" if held_out is None else f"10 subjects, without S{held_out}"
        out.append(
            {
                "model": name,
                "trained_on": trained,
                "p_drowsy": p,
                "predicted": LABELS[int(p >= 0.5)],
                "calibrated": CARD_BY_ID[name].family == "classical",
                "explanation": _explain(predictor, x),
            }
        )
    return out


def find_in_dataset(x: np.ndarray) -> int | None:
    """Index of a dataset window identical to x, if the dataset is available."""
    try:
        ds = dataset()
    except RuntimeError:
        return None
    hits = np.flatnonzero(np.abs(ds.X[:, :, :8] - x[:, :8]).max(axis=(1, 2)) < 1e-3)
    return int(hits[0]) if len(hits) else None
