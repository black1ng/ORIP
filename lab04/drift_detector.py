import json
from pathlib import Path

import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report
from sklearn.datasets import load_iris

FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
ALERT_THRESHOLD = 0.50


def detect_drift():
    reference = pd.DataFrame(load_iris().data, columns=FEATURES)
    source = Path("evidence/drift_requests.csv")
    if not source.exists():
        raise SystemExit("Сначала выполните прогон Locust с PHASE=drift.")
    requests = pd.read_csv(source)[FEATURES]
    if len(requests) < 150 or requests.isna().any().any():
        raise ValueError("Нужно минимум 150 полных наблюдений.")
    current = requests.sample(n=min(500, len(requests)), random_state=42)
    print(f"Эталон Iris — {len(reference)}. Выборка Locust — {len(current)}.")
    preset = DataDriftPreset(stattest="ks", stattest_threshold=0.05)
    report = Report(metrics=[preset])
    report.run(reference_data=reference, current_data=current,
               column_mapping=ColumnMapping(numerical_features=FEATURES))
    return report


if __name__ == "__main__":
    report = detect_drift()
    report.save_html("data_drift_report.html")
    raw = report.json()
    Path("data_drift_report.json").write_text(raw, encoding="utf-8")
    metrics = json.loads(raw)["metrics"][0]["result"]
    total = metrics["number_of_columns"]
    drifted = metrics["number_of_drifted_columns"]
    share = metrics["share_of_drifted_columns"]
    print("Сохранён файл data_drift_report.html")
    print(f"Признаков с дрейфом — {drifted} из {total} ({share:.2%}).")
    print(f"Порог оповещения — {ALERT_THRESHOLD:.0%}.")
    if share >= ALERT_THRESHOLD:
        print("КРИТИЧЕСКИЙ АЛЕРТ — ОБНАРУЖЕН СДВИГ КОВАРИАТ (DATA DRIFT)")
    else:
        print("Доля признаков с дрейфом ниже порога.")
