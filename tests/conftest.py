import copy

import numpy as np
import pytest

from drowsiness.config import ROOT, load_config
from drowsiness.data.dataset import N_CHANNELS, N_SAMPLES, EEGDataset, load_dataset


@pytest.fixture(scope="session")
def config():
    return load_config()


@pytest.fixture(scope="session")
def fast_config(config):
    """Same structure, minimal compute."""
    cfg = copy.deepcopy(config)
    cfg["bootstrap_samples"] = 50
    cfg["tuning"]["inner_folds"] = 2
    cfg["models"]["logistic_regression"]["grid"] = {"select__k": [60], "clf__C": [0.01]}
    cfg["models"]["eegnet"] |= {"max_epochs": 2, "val_subjects": 1}
    return cfg


@pytest.fixture(scope="session")
def synthetic():
    """Random numbers shaped like the dataset, with a 10 Hz tone in class 1.

    Only for checking code paths. No reported result uses synthetic data.
    """
    rng = np.random.default_rng(0)
    subjects = np.repeat(np.arange(1, 7), 20)
    y = np.tile(np.repeat([0, 1], 10), 6)
    X = rng.normal(0, 10, (len(y), N_CHANNELS, N_SAMPLES))
    tone = np.sin(2 * np.pi * 10 * np.arange(N_SAMPLES) / 128)
    X += y[:, None, None] * 12 * tone
    return EEGDataset(X, y, subjects)


@pytest.fixture(scope="session")
def real(config):
    if not (ROOT / config["dataset"]["path"]).exists():
        pytest.skip("raw dataset not downloaded")
    return load_dataset(config)
