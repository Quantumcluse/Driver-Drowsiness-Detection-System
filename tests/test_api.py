"""API tests. They run against the real artifacts in the repository."""

import io
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from drowsiness.api import services
from drowsiness.api.main import app
from drowsiness.config import RESULTS
from drowsiness.data.dataset import CHANNELS, DataUnavailableError

client = TestClient(app)


@pytest.fixture
def needs_raw(real):
    return real


def upload(content: bytes, models="xgboost"):
    files = {"file": ("w.csv", io.BytesIO(content), "text/csv")}
    return client.post("/api/predict/upload", params={"models": models}, files=files)


def test_health_and_catalogue():
    assert client.get("/api/health").json()["version"]
    models = client.get("/api/models").json()
    assert {m["id"] for m in models} >= {"xgboost", "eegnet"}
    assert client.get("/api/protocols").json()[0]["id"] == "loso"


def test_dataset_counts():
    info = client.get("/api/dataset").json()
    assert info["windows"] == 2022 and len(info["subjects"]) == 11
    assert sum(s["alert"] for s in info["subjects"]) == 1011


def test_experiment_values_equal_saved_files():
    rows = client.get("/api/experiments").json()
    assert rows
    for row in rows:
        path = RESULTS / row["protocol"] / row["model"] / "result.json"
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert row["metrics"] == saved["metrics"]
        full = client.get(f"/api/experiments/{row['protocol']}/{row['model']}").json()
        assert full["confusion"] == saved["confusion"]


@pytest.mark.parametrize("path", ["comparison", "ablation", "legacy", "dataset/contrast"])
def test_reports_are_served(path):
    assert client.get(f"/api/{path}").status_code == 200


@pytest.mark.parametrize(
    "path",
    ["experiments/loso/nope", "experiments/nope/xgboost", "explanations/nope"],
)
def test_unknown_resources_give_404(path):
    r = client.get(f"/api/{path}")
    assert r.status_code == 404 and "Unknown" in r.json()["detail"]


def test_signal_window_is_the_real_recording(needs_raw):
    body = client.get("/api/windows/100", params={"low": 8, "high": 12}).json()
    np.testing.assert_allclose(body["raw"], needs_raw.X[100], atol=0.006)
    assert np.std(body["filtered"]) < np.std(body["raw"])
    share = np.array([body["band_share"][b] for b in body["band_share"]])
    np.testing.assert_allclose(share.sum(0), 1, atol=1e-3)


def test_signal_window_validation(needs_raw):
    assert client.get("/api/windows/99999").status_code == 404
    assert client.get("/api/windows/1", params={"low": 20, "high": 10}).status_code == 422
    assert client.get("/api/windows", params={"subject": 12}).status_code == 422


def test_windows_filter(needs_raw):
    rows = client.get("/api/windows", params={"subject": 7, "state": "drowsy"}).json()
    assert len(rows) == 51 and all(r["subject"] == 7 for r in rows)


def test_prediction_equals_the_saved_held_out_prediction(needs_raw):
    """The playground shows the same number the evaluation recorded."""
    for model in ("xgboost", "logistic_regression", "eegnet"):
        saved = pd.read_csv(RESULTS / "loso" / model / "predictions.csv")
        saved = saved[saved.repeat == 0].set_index("window")
        for index in (3, 700, 1800):
            r = client.post("/api/predict", json={"window": index, "models": [model]}).json()
            pred = r["predictions"][0]
            assert pred["p_drowsy"] == pytest.approx(saved.p_drowsy[index], abs=1e-4)
            assert f"without S{r['subject']}" in pred["trained_on"]


def test_explanation_adds_up_to_the_model_output(needs_raw):
    body = {"window": 500, "models": ["xgboost", "logistic_regression"]}
    for pred in client.post("/api/predict", json=body).json()["predictions"]:
        e = pred["explanation"]
        total = e["baseline"] + e["remaining"] + sum(c["value"] for c in e["top"])
        by_channel = e["baseline"] + sum(e["by_channel"].values())
        assert total == pytest.approx(by_channel, abs=1e-5)
        predictor = services._predictor(pred["model"], 5)
        x, _, subject = services.get_window(500)
        assert subject == 5
        assert total == pytest.approx(
            predictor.classifier.decision(predictor.prepare(x[None]))[0], abs=1e-3
        )


def test_prediction_validation(needs_raw):
    post = client.post
    assert post("/api/predict", json={"window": -1, "models": ["xgboost"]}).status_code == 422
    assert post("/api/predict", json={"window": 1, "models": []}).status_code == 422
    assert post("/api/predict", json={"window": 1, "models": ["nope"]}).status_code == 404


def test_upload_round_trip_warns_about_training_data(needs_raw):
    csv = client.get("/api/windows/10/csv").content
    body = upload(csv).json()
    assert body["source"] == "upload" and 0 <= body["predictions"][0]["p_drowsy"] <= 1
    assert any("window 10" in w for w in body["warnings"])


def test_upload_reorders_named_channels(needs_raw):
    frame = pd.read_csv(io.BytesIO(client.get("/api/windows/10/csv").content))
    shuffled = frame[CHANNELS[::-1]].to_csv(index=False).encode()
    a, b = upload(frame.to_csv(index=False).encode()).json(), upload(shuffled).json()
    assert a["predictions"] == b["predictions"]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"hello,world\n1,2", "Header must name"),
        (b"1,2,3\n4,5,6", "Expected 384 rows"),
        (b"", "not a numeric CSV"),
        (b"\x00\xff\xfe\x9d", "not a numeric CSV"),
        (("1," * 29 + "1\n").encode() * 384, "constant"),
    ],
)
def test_bad_uploads_are_rejected(content, message):
    r = upload(content)
    assert r.status_code == 422 and message in r.json()["detail"]


def test_oversized_upload_is_rejected():
    assert upload(b"1" * 2_000_001).status_code == 413


def test_missing_raw_data_gives_503(monkeypatch):
    def missing():
        raise DataUnavailableError("gone")

    monkeypatch.setattr(services, "dataset", missing)
    r = client.get("/api/windows/0")
    assert r.status_code == 503 and "drowsiness download" in r.json()["detail"]
