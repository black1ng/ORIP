# Iris · от обучения модели до REST API

Курский государственный университет · Основы развертывания интеллектуальных приложений

Алиев А. М. · группа 410

| Работа | Реализация | Отчёт |
|---|---|---|
| 01 · Версионирование и обучение | [DVC](data/dataset.csv.dvc) · [MLflow](train.py) · [ONNX](export_onnx.py) | [PDF](reports/lab01.pdf) · [Word](reports/lab01.docx) |
| 02 · REST API и контейнеризация | [FastAPI](main.py) · [Docker](Dockerfile) · [Postman](iris.postman_collection.json) | [PDF](reports/lab02.pdf) · [Word](reports/lab02.docx) |

## Запуск API в Docker

Модель `iris_model.onnx` уже в репозитории. Из корня проекта с запущенным Docker и свободным портом 8000:

```shell
docker build -t iris_api_service:v1.0 .
docker run -d --name iris_app_container -p 127.0.0.1:8000:8000 iris_api_service:v1.0
docker logs iris_app_container
```

Откройте [Swagger UI](http://127.0.0.1:8000/docs) → `POST /v1/predict` → **Try it out**. Четыре размера цветка задаются в сантиметрах.

```json
{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
```

```json
{"predicted_class": 0, "probabilities": [1.0, 0.0, 0.0], "model_status": "iris_onnx_v1.0"}
```

Классы по порядку: **0** — setosa, **1** — versicolor, **2** — virginica. При `petal_width: -1` или `"abc"` сервер возвращает HTTP 422.

### Проверки

В Python 3.11 запустите клиент для пяти последовательных запросов. Для шести проверок ответа импортируйте [коллекцию](iris.postman_collection.json) в Postman или выполните последнюю команду с Postman CLI.

```shell
python -m pip install -r requirements-client.txt
python client_test.py
postman collection run iris.postman_collection.json
```

Остановка и удаление тестового контейнера: `docker rm -f iris_app_container`. Для запуска без Docker установите `python -m pip install -r requirements.txt` в отдельном окружении и выполните `python -m uvicorn main:app --port 8000`.

## ЛР1 · Воспроизведение обучения

Датасет Iris (153 строки, 4 признака, 3 класса) версионируется в DVC,
эксперименты логируются в MLflow, лучшая модель экспортируется в ONNX.

### Установка

```
python -m venv .venv
.venv\Scripts\activate
pip install dvc "mlflow==2.8.1" "sqlalchemy<2.1" scikit-learn pandas numpy onnx onnxruntime skl2onnx matplotlib
```

### Запуск

1. Получить версию 2.0 из DVC-хранилища: `dvc pull`. В `.dvc/config` указан локальный путь автора. На другом компьютере понадобится копия хранилища и настройка `dvc remote modify --local myremote url ПУТЬ`. Скрипт `python make_dataset.py` создаёт только исходные 150 строк версии 1.0.
2. Запустить сервер MLflow:
   `mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlflow_artifacts --host 127.0.0.1 --port 5000`
3. Обучить модель: `python train.py`
4. Зарегистрировать модель в Model Registry под именем `iris_production_model`
   и перевести в стадию Staging (через MLflow UI).
5. Экспортировать в ONNX: `python export_onnx.py`
6. Проверить инференс: `python inference_onnx.py`
