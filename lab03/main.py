import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger("uvicorn.error")
MODEL_STATUS = os.getenv("MODEL_STATUS", "iris_onnx_v1.0")
MODEL_PATH = Path(__file__).with_name("iris_model.onnx")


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
    features = np.array([[
        data.sepal_length, data.sepal_width,
        data.petal_length, data.petal_width,
    ]], dtype=np.float32)
    outputs = session.run(None, {session.get_inputs()[0].name: features})
    scores = outputs[1][0]
    values = np.asarray([scores[i] for i in range(3)], dtype=np.float64)
    if not np.isfinite(values).all() or values.min() < -1e-6 or values.max() > 1 + 1e-6:
        raise HTTPException(status_code=500, detail="Invalid model scores")
    values = values.clip(0, 1)
    if not values.sum():
        raise HTTPException(status_code=500, detail="Empty probability distribution")
    probabilities = (values / values.sum()).tolist()
    return {
        "predicted_class": int(outputs[0][0]),
        "probabilities": probabilities,
        "model_status": MODEL_STATUS,
    }
