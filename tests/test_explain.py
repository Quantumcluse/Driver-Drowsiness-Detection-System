import numpy as np
import pytest

from drowsiness.evaluation.compare import holm
from drowsiness.evaluation.runner import build_inputs, fit_classifier
from drowsiness.explain import contributions, feature_names


@pytest.mark.parametrize("model", ["xgboost", "logistic_regression"])
def test_contributions_sum_to_the_decision(model, synthetic, fast_config):
    F = build_inputs(synthetic, fast_config)["features"]
    clf = fit_classifier(model, F, synthetic.y, synthetic.subjects, fast_config, 0, True)
    values, baseline = contributions(clf, F)
    np.testing.assert_allclose(values.sum(1) + baseline, clf.decision(F), atol=1e-3)


def test_explanation_finds_the_planted_alpha_tone(synthetic, fast_config):
    F = build_inputs(synthetic, fast_config)["features"]
    clf = fit_classifier("xgboost", F, synthetic.y, synthetic.subjects, fast_config, 0, True)
    values, _ = contributions(clf, F)
    top = feature_names(fast_config)[int(np.abs(values).mean(0).argmax())]
    assert top.split("|")[1] in {
        "log_alpha", "rel_alpha", "rel_beta", "slow_fast_ratio", "spectral_entropy",
        "hjorth_mobility", "hjorth_complexity", "rel_gamma",
    }  # fmt: skip


def test_tree_models_have_no_fake_explanations(synthetic, fast_config):
    F = build_inputs(synthetic, fast_config)["features"]
    clf = fit_classifier("random_forest", F, synthetic.y, synthetic.subjects, fast_config, 0, True)
    with pytest.raises(ValueError, match="no exact additive explanation"):
        contributions(clf, F)


def test_holm_adjustment():
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert holm([0.9, 0.8]) == [1.0, 1.0]
