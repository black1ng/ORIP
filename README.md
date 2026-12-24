# ОРИП · Классификация ирисов

Курский государственный университет · Основы развертывания интеллектуальных приложений

Алиев А. М. · группа 410

| Работа | Реализация | Отчёт |
|---|---|---|
| 01 · Версионирование и обучение | [DVC](data/dataset.csv.dvc) · [MLflow](train.py) · [ONNX](export_onnx.py) | [PDF](reports/lab01.pdf) · [Word](reports/lab01.docx) |
| 02 · REST API и контейнеризация | [FastAPI](main.py) · [Docker](Dockerfile) · [Postman](iris.postman_collection.json) | [PDF](reports/lab02.pdf) · [Word](reports/lab02.docx) |
| 04 · Мониторинг и дрейф данных | [Prometheus и Grafana](lab04/docker-compose.yml) · [Locust](lab04/locustfile.py) · [Evidently](lab04/drift_detector.py) | [PDF](reports/lab04.pdf) · [Word](reports/lab04.docx) |

## ЛР4 · Мониторинг

Python 3.11, Docker Desktop, PowerShell. Из корня репозитория:

```powershell
cd lab04
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lab.txt
.\run-lab4.ps1
```

Скрипт запускает тесты, Docker Compose и два прогона Locust по 150 секунд. В первом все запросы одинаковые. Во втором около 90 % запросов содержат изменённые размеры цветка. CSV сохраняются в `evidence/`, результаты сравнения с Iris — в `data_drift_report.html` и `data_drift_report.json`. При повторном запуске эти файлы перезаписываются.

[Метрики API](http://127.0.0.1:8001/metrics) · [Prometheus](http://127.0.0.1:9090/targets) · [Grafana](http://127.0.0.1:3000/d/iris-lab4/mlops-inference-telemetry) · [Locust во время теста](http://127.0.0.1:8089)

Остановка из `lab04`: `docker compose stop`.

## ЛР2 · API в Docker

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

Клиент отправляет пять запросов. Для проверки через Postman импортируйте [коллекцию](iris.postman_collection.json) или запустите Postman CLI.

```shell
python -m pip install -r requirements-client.txt
python client_test.py
postman collection run iris.postman_collection.json
```

Остановка и удаление тестового контейнера: `docker rm -f iris_app_container`. Для запуска без Docker установите `python -m pip install -r requirements.txt` в отдельном окружении и выполните `python -m uvicorn main:app --port 8000`.

## ЛР1 · Воспроизведение обучения

Iris v2.0: 153 наблюдения, 4 признака, 3 класса. В `train.py` заданы параметры зарегистрированной модели: 150 деревьев, максимальная глубина 15.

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
