"""Feature extraction: the original 270 features (v1) and the revised set (v2).

Both are computed per window, so they are safe to compute before splitting.
Scaling and selection, which do learn from data, live inside the model pipelines.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as sps
from scipy import stats

from drowsiness.config import Config
from drowsiness.data.dataset import CHANNELS
from drowsiness.signal import band_powers, psd

EPS = 1e-12
V1_BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}


def extract_v1(X: np.ndarray, sfreq: float) -> tuple[np.ndarray, list[str]]:
    """Exact reproduction of the original notebook's features, quirks included.

    Quirks: std and variance duplicate each other, band edges are counted in both
    neighbouring bands, and PSD bins are summed without the bin width.
    """
    time = np.stack(
        [X.mean(-1), X.std(-1), X.var(-1), stats.skew(X, axis=-1), stats.kurtosis(X, axis=-1)], -1
    )
    f, pxx = sps.welch(X, fs=sfreq, nperseg=256)
    band = np.stack([pxx[..., (f >= lo) & (f <= hi)].sum(-1) for lo, hi in V1_BANDS.values()], -1)
    names = [f"{c}|{s}" for c in CHANNELS for s in ("mean", "std", "var", "skew", "kurtosis")]
    names += [f"{c}|{b}" for c in CHANNELS for b in V1_BANDS]
    return np.hstack([time.reshape(len(X), -1), band.reshape(len(X), -1)]), names


def extract_v2(X: np.ndarray, cfg: Config, sfreq: float) -> tuple[np.ndarray, list[str]]:
    """15 features per channel, 450 in total.

    Band powers are log-transformed because raw EEG power is heavily right-skewed;
    relative powers remove overall amplitude, which varies between people for
    reasons unrelated to alertness (skull thickness, electrode impedance).
    """
    bands = cfg["bands"]
    f, pxx = psd(X, sfreq, cfg["welch_segment"])
    power = band_powers(f, pxx, bands)
    relative = power / (power.sum(-1, keepdims=True) + EPS)
    col = {name: i for i, name in enumerate(bands)}

    slow = power[..., col["theta"]] + power[..., col["alpha"]]
    ratio = np.log(slow + EPS) - np.log(power[..., col["beta"]] + EPS)

    lo, hi = min(b[0] for b in bands.values()), max(b[1] for b in bands.values())
    p = pxx[..., (f >= lo) & (f < hi)]
    p = p / (p.sum(-1, keepdims=True) + EPS)
    entropy = -(p * np.log(p + EPS)).sum(-1) / np.log(p.shape[-1])

    dx = np.diff(X, axis=-1)
    ddx = np.diff(dx, axis=-1)
    mobility = np.sqrt(dx.var(-1) / (X.var(-1) + EPS))
    complexity = np.sqrt(ddx.var(-1) / (dx.var(-1) + EPS)) / (mobility + EPS)

    scalars = [ratio, entropy, mobility, complexity, stats.kurtosis(X, axis=-1)]
    cube = np.concatenate([np.log(power + EPS), relative, np.stack(scalars, -1)], -1)
    kinds = [f"log_{b}" for b in bands] + [f"rel_{b}" for b in bands]
    kinds += ["slow_fast_ratio", "spectral_entropy", "hjorth_mobility", "hjorth_complexity"]
    kinds += ["kurtosis"]
    return cube.reshape(len(X), -1), [f"{c}|{k}" for c in CHANNELS for k in kinds]


def extract(X: np.ndarray, cfg: Config, sfreq: float) -> tuple[np.ndarray, list[str]]:
    if cfg["set"] == "v1":
        return extract_v1(X, sfreq)
    if cfg["set"] == "v2":
        return extract_v2(X, cfg, sfreq)
    raise ValueError(f"Unknown feature set: {cfg['set']!r}")
