"""Load and validate the Cui et al. EEG driver drowsiness dataset.

Channel order is the one published by the dataset author in
github.com/cuijiancorbin (LeaveOneOut_acc.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.io as sio

from drowsiness.config import ROOT, Config

CHANNELS = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FT7", "FC3", "FCz",
    "FC4", "FT8", "T3", "C3", "Cz", "C4", "T4", "TP7", "CP3", "CPz",
    "CP4", "TP8", "T5", "P3", "Pz", "P4", "T6", "O1", "Oz", "O2",
]  # fmt: skip
N_CHANNELS = len(CHANNELS)
N_SAMPLES = 384
SFREQ = 128
LABELS = {0: "alert", 1: "drowsy"}


class DataUnavailableError(RuntimeError):
    """Raised when the raw dataset has not been downloaded."""


class DataValidationError(ValueError):
    """Raised when an array does not look like the expected EEG data."""


@dataclass(frozen=True)
class EEGDataset:
    X: np.ndarray  # (windows, channels, samples), microvolts
    y: np.ndarray  # 0 alert, 1 drowsy
    subjects: np.ndarray  # 1..11; each subject contributes one recording session

    def __len__(self) -> int:
        return len(self.y)


def validate_windows(X: np.ndarray) -> np.ndarray:
    """Check shape and content of one window or a batch; returns a 3-D float array."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 2:
        X = X[None]
    if X.ndim != 3 or X.shape[1:] != (N_CHANNELS, N_SAMPLES):
        raise DataValidationError(
            f"Expected windows of {N_CHANNELS} channels x {N_SAMPLES} samples, got {X.shape}"
        )
    if not np.isfinite(X).all():
        raise DataValidationError("EEG contains NaN or infinite values")
    if (X.std(axis=-1) == 0).any():
        raise DataValidationError("At least one channel is constant (flat signal)")
    return X


def validate_dataset(ds: EEGDataset) -> None:
    validate_windows(ds.X)
    if not len(ds.X) == len(ds.y) == len(ds.subjects):
        raise DataValidationError("X, y and subjects have different lengths")
    if set(np.unique(ds.y)) != {0, 1}:
        raise DataValidationError("Labels must be 0 (alert) and 1 (drowsy)")
    for s in np.unique(ds.subjects):
        if len(np.unique(ds.y[ds.subjects == s])) != 2:
            raise DataValidationError(f"Subject {s} does not have both classes")


def load_dataset(config: Config) -> EEGDataset:
    path = ROOT / config["dataset"]["path"]
    if not path.exists():
        raise DataUnavailableError(f"{path} not found. Run `drowsiness download` first.")
    mat = sio.loadmat(path)
    ds = EEGDataset(
        X=mat["EEGsample"].astype(np.float64),
        y=mat["substate"].ravel().astype(int),
        subjects=mat["subindex"].ravel().astype(int),
    )
    ds.X.flags.writeable = False  # the raw signals are never modified in place
    validate_dataset(ds)
    return ds
