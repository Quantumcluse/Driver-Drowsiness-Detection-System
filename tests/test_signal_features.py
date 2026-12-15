import numpy as np
import pandas as pd
import pytest

from drowsiness.config import ROOT
from drowsiness.data.dataset import (
    CHANNELS,
    DataValidationError,
    validate_windows,
)
from drowsiness.features import extract_v1, extract_v2
from drowsiness.signal import band_powers, bandpass, preprocess, psd, swap_band

T = np.arange(384) / 128


def tone(freq, amp=1.0):
    return amp * np.sin(2 * np.pi * freq * T)


def test_bandpass_keeps_passband_and_removes_drift():
    out = bandpass(tone(10) + tone(0.2, 50), 1, 45, 128)
    core = slice(64, -64)
    assert np.corrcoef(out[core], tone(10)[core])[0, 1] > 0.98


def test_preprocess_does_not_modify_input(synthetic, config):
    before = synthetic.X.copy()
    preprocess(synthetic.X, config["preprocessing"], 128)
    np.testing.assert_array_equal(before, synthetic.X)


def test_common_average_reference_sums_to_zero(synthetic):
    out = preprocess(synthetic.X[:3], {"reference": "car"}, 128)
    np.testing.assert_allclose(out.mean(axis=1), 0, atol=1e-10)


def test_unknown_reference_is_rejected(synthetic):
    with pytest.raises(ValueError, match="Unknown reference"):
        preprocess(synthetic.X[:1], {"reference": "nose"}, 128)


@pytest.mark.parametrize(
    ("freq", "band"), [(2, "delta"), (6, "theta"), (10, "alpha"), (20, "beta"), (38, "gamma")]
)
def test_tone_lands_in_its_band(config, freq, band):
    f, p = psd(tone(freq), 128, 128)
    bands = config["features"]["bands"]
    assert list(bands)[int(np.argmax(band_powers(f, p, bands)))] == band


def test_bands_partition_the_spectrum(config):
    f, p = psd(np.random.default_rng(0).normal(size=384), 128, 128)
    bands = config["features"]["bands"]
    total = p[(f >= 1) & (f < 45)].sum() * (f[1] - f[0])
    assert band_powers(f, p, bands).sum() == pytest.approx(total)


def test_swap_band_only_touches_that_band():
    mixed = swap_band(tone(10) + tone(20), tone(10, 5), 8, 12, 128)
    np.testing.assert_allclose(mixed, tone(10, 5) + tone(20), atol=1e-9)


def test_v2_features_are_named_finite_and_per_window(synthetic, config):
    F, names = extract_v2(synthetic.X, config["features"], 128)
    assert F.shape == (len(synthetic), 450) and len(set(names)) == 450
    assert np.isfinite(F).all()
    alone, _ = extract_v2(synthetic.X[5:6], config["features"], 128)
    np.testing.assert_allclose(alone[0], F[5])


def test_relative_power_ignores_amplitude(synthetic, config):
    a, names = extract_v2(synthetic.X[:4], config["features"], 128)
    b, _ = extract_v2(synthetic.X[:4] * 7, config["features"], 128)
    rel = [i for i, n in enumerate(names) if "|rel_" in n]
    np.testing.assert_allclose(a[:, rel], b[:, rel], rtol=1e-6)


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        (np.ones((30, 100)), "Expected windows"),
        (np.full((30, 384), np.nan), "NaN"),
        (np.zeros((30, 384)), "constant"),
    ],
)
def test_invalid_windows_are_rejected(bad, message):
    with pytest.raises(DataValidationError, match=message):
        validate_windows(bad)


def test_dataset_matches_published_description(real):
    assert real.X.shape == (2022, len(CHANNELS), 384)
    assert np.bincount(real.y).tolist() == [1011, 1011]
    assert np.bincount(real.subjects)[1:].tolist() == [
        188, 132, 150, 148, 224, 166, 102, 264, 314, 108, 226,
    ]  # fmt: skip


def test_v1_feature_table_comes_from_the_public_dataset(real):
    """Ties data/EEG_features.csv to the Figshare file, row by row."""
    table = pd.read_csv(ROOT / "data" / "EEG_features.csv")
    F, _ = extract_v1(real.X, 128)
    np.testing.assert_allclose(F, table.iloc[:, :270], rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(table.state, real.y)
    np.testing.assert_array_equal(table.subject, real.subjects)


def test_windows_do_not_overlap(real):
    """No 4-sample run on Oz is shared by two windows."""
    oz = np.round(real.X[:, CHANNELS.index("Oz")], 5)
    runs = np.lib.stride_tricks.sliding_window_view(oz, 4, axis=1).reshape(-1, 4)
    owner = np.repeat(np.arange(len(oz)), 381)
    _, inverse = np.unique(runs, axis=0, return_inverse=True)
    pairs = np.unique(np.column_stack([inverse.ravel(), owner]), axis=0)
    assert np.bincount(pairs[:, 0]).max() == 1
