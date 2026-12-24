import time
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger("uvicorn.error")
MODEL_STATUS = os.getenv("MODEL_STATUS", "iris_onnx_v1.0")
MODEL_PATH = Path(__file__).with_name("iris_model.onnx")


PREDICTIONS_COUNTER = Counter(
    "predictions_total", "Successful Iris predictions",
    ["predicted_class", "model_version"])
INFERENCE_LATENCY = Histogram(
    "inference_duration_seconds", "Prediction latency in seconds",
    buckets=[.001, .005, .01, .025, .05, .1, .25, .5, 1, float("inf")])
for cls in range(3):
    PREDICTIONS_COUNTER.labels(str(cls), MODEL_STATUS)


class IrisRequestData(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    sepal_length: float = Field(gt=0)
    sepal_width: float = Field(gt=0)
    petal_length: float = Field(gt=0)
    petal_width: float = Field(gt=0)


class IrisResponseData(BaseModel):
    predicted_class: int = Field(ge=0, le=2)
    probabilities: list[float] = Field(min_length=3, max_length=3)
    model_status: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading ONNX model into RAM: %s", MODEL_PATH)
    app.state.session = ort.InferenceSession(
        str(MODEL_PATH), providers=["CPUExecutionProvider"]
    )
    logger.info("ONNX model ready: %s", MODEL_STATUS)
    try:
        yield
    finally:
        app.state.session = None
        logger.info("ONNX session released")


app = FastAPI(title="Iris inference API", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    if getattr(request.app.state, "session", None) is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    return {"status": "ready", "model_status": MODEL_STATUS}


@app.post("/v1/predict", response_model=IrisResponseData)
def predict(data: IrisRequestData, request: Request):
    session = getattr(request.app.state, "session", None)
    if session is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    start = time.perf_counter()
    features = np.array([[
        data.sepal_length, data.sepal_width,
        data.petal_length, data.petal_width,
    ]], dtype=np.float32)
    outputs = session.run(None, {session.get_inputs()[0].name: features})
    scores = outputs[1][0]
    probabilities = (
        [float(scores[i]) for i in range(3)]
        if isinstance(scores, dict) else scores.tolist()
    )
    label = int(outputs[0][0])
    INFERENCE_LATENCY.observe(time.perf_counter() - start)
    PREDICTIONS_COUNTER.labels(str(label), MODEL_STATUS).inc()
    return {
        "predicted_class": label,
        "probabilities": probabilities,
        "model_status": MODEL_STATUS,
    }

@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})
