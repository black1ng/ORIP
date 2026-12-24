from pathlib import Path
from typing import List
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
import onnxruntime as ort
import numpy as np
from fastapi import FastAPI


class IrisRequestData(BaseModel):
    sepal_length: float = Field(..., gt=0, description="Длина чашелистика в см", example=5.1)
    sepal_width: float = Field(..., gt=0, description="Ширина чашелистика в см", example=3.5)
    petal_length: float = Field(..., gt=0, description="Длина лепестка в см", example=1.4)
    petal_width: float = Field(..., gt=0, description="Ширина лепестка в см", example=0.2)


class IrisResponseData(BaseModel):
    predicted_class: int = Field(..., description="Индекс предсказанного класса (0, 1 или 2)")
    probabilities: List[float] = Field(..., description="Вектор вероятностей распределения по классам")
    model_status: str = Field(..., description="Системный статус и идентификатор версии инференса")


onnx_session = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global onnx_session
    print("Инициализация сервера: загрузка графа ONNX в оперативную память...")
    onnx_session = ort.InferenceSession(str(Path(__file__).with_name("iris_model.onnx")))
    try:
        yield
    finally:
        print("Остановка сервера: освобождение ресурсов памяти...")
        onnx_session = None


app = FastAPI(title="Iris API", version="1.0", lifespan=lifespan)


@app.post("/v1/predict", response_model=IrisResponseData)
def predict(data: IrisRequestData):
    input_array = np.array([[
        data.sepal_length,
        data.sepal_width,
        data.petal_length,
        data.petal_width
    ]], dtype=np.float32)
    input_name = onnx_session.get_inputs()[0].name
    raw_predictions = onnx_session.run(None, {input_name: input_array})
    predicted_class = int(raw_predictions[0][0])
    # При суммировании голосов деревьев float32 даёт погрешность порядка 1e-7.
    scores = np.clip(raw_predictions[1][0].astype(np.float64), 0.0, 1.0)
    probabilities = (scores / scores.sum()).tolist()
    return {
        "predicted_class": predicted_class,
        "probabilities": probabilities,
        "model_status": "iris_onnx_v1.0"
    }
