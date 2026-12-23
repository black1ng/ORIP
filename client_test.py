import time
import requests

API_URL = "http://127.0.0.1:8000/v1/predict"
payload = {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2
}


def send_request():
    start_time = time.perf_counter()
    response = requests.post(API_URL, json=payload, timeout=10)
    latency = (time.perf_counter() - start_time) * 1000
    if response.status_code == 200:
        data = response.json()
        if data["predicted_class"] != 0 or abs(sum(data["probabilities"]) - 1) > 1e-5:
            raise ValueError(f"Некорректный результат: {data}")
        print(f"[УСПЕХ] Статус: {response.status_code} | Задержка (Latency): {latency:.2f} мс")
        print(f" Предсказание модели: Класс {data['predicted_class']}| Статус: {data['model_status']}\n")
    else:
        raise RuntimeError(f"Статус: {response.status_code} | Ответ: {response.text}")


if __name__ == '__main__':
    print("Старт автоматического тестирования ИИ-микросервиса...\n")
    for i in range(5):
        print(f"Отправка запроса №{i + 1}...")
        send_request()
        if i < 4:
            time.sleep(0.5)
