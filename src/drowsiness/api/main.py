"""HTTP layer. Serves saved experiment artifacts and offline, per-window inference."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from drowsiness import __version__
from drowsiness.api import services
from drowsiness.api.schemas import (
    ExperimentSummary,
    Health,
    ModelInfo,
    PredictRequest,
    PredictResponse,
    Protocol,
    SignalWindow,
    WindowRef,
)
from drowsiness.config import EXPLANATIONS, RESULTS, ROOT
from drowsiness.data.dataset import LABELS, DataUnavailableError, DataValidationError

MAX_UPLOAD_BYTES = 2_000_000

app = FastAPI(
    title="EEG drowsiness research API",
    version=__version__,
    description="Offline evaluation results and single-window inference. This is a research "
    "demonstration. It does not process live EEG and is not a validated safety system.",
)
app.add_middleware(GZipMiddleware, minimum_size=2000)


@app.exception_handler(services.NotFoundError)
def _not_found(_: Request, exc: services.NotFoundError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=404)


@app.exception_handler(DataUnavailableError)
def _no_data(_: Request, exc: DataUnavailableError) -> JSONResponse:
    detail = "The raw EEG dataset is not installed. Run `drowsiness download`, then retry."
    return JSONResponse({"detail": detail}, status_code=503)


@app.exception_handler(DataValidationError)
def _bad_data(_: Request, exc: DataValidationError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=422)


@app.get("/api/health", response_model=Health)
def health() -> dict[str, Any]:
    raw = (ROOT / services.config()["dataset"]["path"]).exists()
    ready, experiments = services.ready_models(), len(services.list_experiments())
    return {
        "status": "ok" if raw and ready and experiments else "degraded",
        "version": __version__,
        "raw_data_available": raw,
        "experiments": experiments,
        "models_ready": ready,
    }


@app.get("/api/dataset")
def dataset_info() -> dict[str, Any]:
    return services.dataset_info()


@app.get("/api/dataset/contrast")
def class_contrast() -> dict[str, Any]:
    """Band power difference between states, per channel. Involves no model."""
    return services.read_artifact(EXPLANATIONS / "class_contrast.json")


@app.get("/api/models", response_model=list[ModelInfo])
def models() -> list[dict[str, Any]]:
    return services.list_models()


@app.get("/api/protocols", response_model=list[Protocol])
def protocols() -> list[dict[str, Any]]:
    return services.list_protocols()


@app.get("/api/experiments", response_model=list[ExperimentSummary])
def experiments() -> list[dict[str, Any]]:
    return services.list_experiments()


@app.get("/api/experiments/{protocol}/{model}")
def experiment(protocol: str, model: str) -> dict[str, Any]:
    """Full record: metrics, confusion matrix, curves, per-subject rows, folds, config."""
    return services.experiment(protocol, model)


@app.get("/api/comparison")
def comparison() -> dict[str, Any]:
    return services.read_artifact(RESULTS / "comparison.json")


@app.get("/api/ablation")
def ablation() -> dict[str, Any]:
    return services.read_artifact(RESULTS / "ablation.json")


@app.get("/api/legacy")
def legacy() -> dict[str, Any]:
    """Reproduction of the original project's published result."""
    return services.read_artifact(RESULTS / "legacy_v1.json")


@app.get("/api/explanations/{model}")
def explanation(model: str) -> dict[str, Any]:
    services.require_model(model)
    return services.read_artifact(EXPLANATIONS / f"{model}.json")


@app.get("/api/windows", response_model=list[WindowRef])
def windows(
    subject: Annotated[int | None, Query(ge=1, le=11)] = None,
    state: Literal["alert", "drowsy"] | None = None,
) -> list[dict[str, Any]]:
    ds = services.dataset()
    return [
        {"index": i, "subject": int(s), "state": LABELS[int(y)]}
        for i, (s, y) in enumerate(zip(ds.subjects, ds.y, strict=True))
        if (subject is None or s == subject) and (state is None or LABELS[int(y)] == state)
    ]


@app.get("/api/windows/{index}", response_model=SignalWindow)
def window(
    index: int,
    low: Annotated[float, Query(ge=0.5, le=50)] = 1.0,
    high: Annotated[float, Query(ge=2, le=60)] = 45.0,
    reference: Literal["none", "car"] = "none",
) -> dict[str, Any]:
    if high - low < 1:
        raise HTTPException(422, "The upper cut-off must be at least 1 Hz above the lower one")
    return services.signal_view(index, low, high, reference)


@app.get("/api/windows/{index}/csv")
def window_csv(index: int) -> Response:
    """One dataset window in the format that the upload endpoint accepts."""
    headers = {"Content-Disposition": f'attachment; filename="eeg_window_{index}.csv"'}
    return Response(services.window_csv(index), media_type="text/csv", headers=headers)


@app.post("/api/predict", response_model=PredictResponse)
def predict(body: PredictRequest) -> dict[str, Any]:
    """Classify a dataset window with weights that never saw that window's subject."""
    x, y, subject = services.get_window(body.window)
    return {
        "source": "dataset",
        "window": body.window,
        "subject": subject,
        "actual": LABELS[y],
        "predictions": services.predict(x, body.models, held_out=subject),
        "warnings": [],
    }


@app.post("/api/predict/upload", response_model=PredictResponse)
def predict_upload(
    file: Annotated[UploadFile, File(description="384 rows × 30 channels, microvolts")],
    models: Annotated[list[str], Query(min_length=1, max_length=10)],
) -> dict[str, Any]:
    """Classify an uploaded window with weights trained on all 11 subjects."""
    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "The file is larger than 2 MB")
    x = services.parse_upload(content)
    warnings = [
        "Probabilities are only meaningful for EEG recorded and cleaned like the training "
        "data: same 30 channels, 128 Hz, microvolts, 1–50 Hz."
    ]
    if (match := services.find_in_dataset(x)) is not None:
        warnings.append(
            f"This is dataset window {match}, which the all-subjects model was trained on, so "
            "the result is optimistic. Select it from the dataset for a held-out prediction."
        )
    return {
        "source": "upload",
        "window": None,
        "subject": None,
        "actual": None,
        "predictions": services.predict(x, models, held_out=None),
        "warnings": warnings,
    }


# Serve the production frontend build, if present, from the same origin.
if (dist := ROOT / "frontend" / "dist").is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
