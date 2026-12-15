"""Request and response models for the typed endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

State = Literal["alert", "drowsy"]


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    raw_data_available: bool
    experiments: int
    models_ready: list[str]


class Metrics(BaseModel):
    accuracy: float
    precision: float
    recall: float
    specificity: float
    macro_f1: float
    roc_auc: float
    pr_auc: float
    brier: float
    ece: float


class SubjectAccuracy(BaseModel):
    mean: float
    std: float
    min: float
    max: float


class ModelInfo(BaseModel):
    id: str
    name: str
    family: Literal["classical", "deep"]
    summary: str
    input: str
    calibrated: bool
    parameters: int | None = Field(description="Trainable weights, for neural networks")
    explanations: bool
    ready: bool = Field(description="Trained weights are available for prediction")


class Protocol(BaseModel):
    id: str
    name: str
    short: str
    subject_independent: bool
    description: str


class ExperimentSummary(BaseModel):
    protocol: str
    model: str
    repeats: int
    metrics: Metrics
    ci95: dict[str, list[float]]
    subject_accuracy: SubjectAccuracy
    fit_seconds: float = Field(description="Mean per fold, including tuning")
    predict_ms_per_window: float
    created: str
    config_hash: str
    git_commit: str | None


class WindowRef(BaseModel):
    index: int
    subject: int
    state: State


class SignalWindow(BaseModel):
    index: int
    subject: int
    state: State
    sfreq: int
    channels: list[str]
    raw: list[list[float]]
    filtered: list[list[float]]
    filter: dict[str, float | str]
    psd_freqs: list[float]
    psd_db: list[list[float]]
    band_db: dict[str, list[float]]
    band_share: dict[str, list[float]]


class PredictRequest(BaseModel):
    window: int = Field(ge=0, description="Index of a dataset window")
    models: list[str] = Field(min_length=1, max_length=10)


class Contribution(BaseModel):
    feature: str
    value: float = Field(description="Log-odds; positive pushes towards drowsy")


class Explanation(BaseModel):
    baseline: float
    top: list[Contribution]
    by_channel: dict[str, float]
    remaining: float = Field(description="Sum of all contributions not listed in `top`")


class Prediction(BaseModel):
    model: str
    trained_on: str
    p_drowsy: float
    predicted: State
    calibrated: bool
    explanation: Explanation | None


class PredictResponse(BaseModel):
    source: Literal["dataset", "upload"]
    window: int | None
    subject: int | None
    actual: State | None
    predictions: list[Prediction]
    warnings: list[str]
