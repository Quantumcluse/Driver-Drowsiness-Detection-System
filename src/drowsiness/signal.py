"""Stateless signal processing.

Every function maps each window independently of all others. Nothing here learns
from data, so applying it before a split cannot leak information.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as sps

from drowsiness.config import Config


def bandpass(X: np.ndarray, low: float, high: float, sfreq: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth band-pass with reflected edges."""
    sos = sps.butter(order, [low, high], btype="bandpass", fs=sfreq, output="sos")
    return sps.sosfiltfilt(sos, X, axis=-1, padtype="odd", padlen=min(X.shape[-1] - 1, 128))


def preprocess(X: np.ndarray, cfg: Config, sfreq: float) -> np.ndarray:
    """Apply the configured detrend, filter and re-reference steps. Returns a new array."""
    out = np.array(X, dtype=np.float64, copy=True)
    if cfg.get("detrend"):
        out = sps.detrend(out, axis=-1, type="linear")
    if band := cfg.get("bandpass"):
        out = bandpass(out, band[0], band[1], sfreq, cfg.get("filter_order", 4))
    reference = cfg.get("reference", "none")
    if reference == "car":
        out = out - out.mean(axis=-2, keepdims=True)
    elif reference != "none":
        raise ValueError(f"Unknown reference: {reference!r}")
    return out


def psd(X: np.ndarray, sfreq: float, segment: int) -> tuple[np.ndarray, np.ndarray]:
    """Welch power spectral density (Hann window, 50% overlap)."""
    return sps.welch(X, fs=sfreq, nperseg=segment, axis=-1)


def band_powers(freqs: np.ndarray, pxx: np.ndarray, bands: dict[str, list[float]]) -> np.ndarray:
    """Integrated power per band, shape (..., n_bands). Bands are half-open [low, high)."""
    df = freqs[1] - freqs[0]
    return np.stack(
        [pxx[..., (freqs >= lo) & (freqs < hi)].sum(-1) * df for lo, hi in bands.values()], -1
    )


def swap_band(
    X: np.ndarray, donor: np.ndarray, low: float, high: float, sfreq: float
) -> np.ndarray:
    """Replace the [low, high) content of X with that of `donor`, via the FFT.

    Used for signal-domain permutation importance.
    """
    freqs = np.fft.rfftfreq(X.shape[-1], 1 / sfreq)
    mask = (freqs >= low) & (freqs < high)
    FX, FD = np.fft.rfft(X, axis=-1), np.fft.rfft(donor, axis=-1)
    return np.fft.irfft(np.where(mask, FD, FX), n=X.shape[-1], axis=-1)
