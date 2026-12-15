import copy
import json

import numpy as np
import pandas as pd
import pytest
import torch

from drowsiness.evaluation import runner
from drowsiness.evaluation.metrics import (
    classification_metrics,
    confusion,
    expected_calibration_error,
    subject_bootstrap,
)
from drowsiness.evaluation.splits import (
    PROTOCOLS,
    assert_disjoint,
    early_stopping_split,
    inner_splits,
    outer_splits,
)
from drowsiness.models import registry
from drowsiness.models.deep import EEGNet
from drowsiness.models.registry import Predictor

GROUPED = [p for p, v in PROTOCOLS.items() if v["subject_independent"]]


@pytest.mark.parametrize("protocol", list(PROTOCOLS))
def test_every_window_is_tested_exactly_once(protocol, synthetic, config):
    splits = outer_splits(protocol, synthetic.y, synthetic.subjects, config, 0)
    tested = np.concatenate([te for _, te in splits])
    assert sorted(tested) == list(range(len(synthetic)))
    assert all(not set(tr) & set(te) for tr, te in splits)


@pytest.mark.parametrize("protocol", GROUPED)
def test_grouped_protocols_keep_subjects_apart_at_every_level(protocol, synthetic, config):
    y, g = synthetic.y, synthetic.subjects
    for tr, te in outer_splits(protocol, y, g, config, 1):
        assert not set(g[tr]) & set(g[te])
        for a, b in inner_splits(y[tr], g[tr], 2, True, 0):
            assert not set(g[tr][a]) & set(g[tr][b])
        a, b = early_stopping_split(y[tr], g[tr], 1, True, 0)
        assert not set(g[tr][a]) & set(g[tr][b])


def test_leak_guard_fires():
    with pytest.raises(AssertionError, match="Subject leakage"):
        assert_disjoint(np.array([1, 1, 2]), np.array([0]), np.array([1, 2]))


@pytest.mark.parametrize("model", ["logistic_regression", "eegnet"])
def test_changing_test_data_cannot_change_the_fitted_model(model, synthetic, fast_config):
    """End-to-end leakage check: corrupt the test subject, refit, compare predictions."""
    g, y = synthetic.subjects, synthetic.y
    tr, te = outer_splits("loso", y, g, fast_config, 0)[0]
    corrupted = synthetic.X.copy()
    corrupted[te] *= 1000
    outputs = []
    for X in (synthetic.X, corrupted):
        ds = type(synthetic)(X, y, g)
        kind = "signals" if model == "eegnet" else "features"
        data = runner.build_inputs(ds, fast_config)[kind]
        clf = runner.fit_classifier(model, data[tr], y[tr], g[tr], fast_config, 0, True)
        outputs.append(clf.predict_proba(data[tr]))
    np.testing.assert_allclose(outputs[0], outputs[1])


def test_metrics_on_a_known_case():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.6, 0.7, 0.8])
    m = classification_metrics(y, p)
    assert m["accuracy"] == 0.75 and m["recall"] == 1.0 and m["specificity"] == 0.5
    assert m["precision"] == pytest.approx(2 / 3) and m["roc_auc"] == 1.0
    assert confusion(y, p) == [[1, 1], [0, 2]]


def test_ece_is_zero_when_calibrated_and_large_when_not():
    y = np.array([0, 1] * 50)
    assert expected_calibration_error(y, np.full(100, 0.5)) == pytest.approx(0)
    assert expected_calibration_error(y, np.full(100, 0.99)) == pytest.approx(0.49)


def test_bootstrap_interval_contains_the_estimate():
    rng = np.random.default_rng(0)
    g, y = np.repeat(np.arange(8), 20), np.tile([0, 1], 80)
    p = np.clip(y * 0.3 + rng.uniform(0, 0.7, 160), 0, 1)
    low, high = subject_bootstrap(y, p, g, 200, 0)["accuracy"]
    assert low <= ((p >= 0.5) == y).mean() <= high


def test_experiment_round_trip(synthetic, fast_config, tmp_path, monkeypatch):
    """Run, save, verify, reload: the saved model reproduces the saved predictions."""
    monkeypatch.setattr(runner, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(registry, "MODELS", tmp_path / "models")
    cfg = copy.deepcopy(fast_config)
    result = runner.run_experiment("loso", "logistic_regression", synthetic, cfg)
    assert result["metrics"]["accuracy"] > 0.9  # the planted tone is easy to find
    assert runner.verify_results() == []

    pred = pd.read_csv(tmp_path / "results/loso/logistic_regression/predictions.csv")
    model = Predictor.load(registry.fold_model_path("logistic_regression", 3))
    assert model.metadata["held_out_subject"] == 3
    rows = pred[pred.subject == 3]
    fresh = model.predict_proba(synthetic.X[rows.window])
    np.testing.assert_allclose(fresh, rows.p_drowsy, atol=1e-5)

    path = tmp_path / "results/loso/logistic_regression/result.json"
    saved = json.loads(path.read_text())
    saved["metrics"]["accuracy"] -= 0.01
    path.write_text(json.dumps(saved))
    assert runner.verify_results(), "a tampered metric must be detected"


def test_eegnet_filter_order_is_equivalent():
    """Spatial-then-temporal equals the published temporal-then-spatial order."""
    torch.manual_seed(0)
    net, x = EEGNet(), torch.randn(2, 30, 384)
    temporal = torch.nn.functional.conv2d(
        torch.nn.functional.pad(x.unsqueeze(1), (31, 32)), net.temporal.weight.unsqueeze(2)
    )  # batch x 8 filters x 30 channels x time
    spatial = net.spatial.weight.reshape(8, 2, 30)
    expected = torch.einsum("bfct,fdc->bfdt", temporal, spatial).reshape(2, 16, 384)
    torch.testing.assert_close(net.filtered(x), expected, rtol=1e-4, atol=1e-5)
