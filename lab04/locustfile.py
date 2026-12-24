import csv
import os
import random
import time
from pathlib import Path

from locust import HttpUser, between, events, task

phase = os.getenv("PHASE", "normal")
if phase not in {"normal", "drift"}:
    raise ValueError("PHASE must be normal or drift")
folder = Path("evidence")
folder.mkdir(exist_ok=True)
columns = ["sepal_length", "sepal_width", "petal_length", "petal_width"]


@events.test_start.add_listener
def begin(environment, **kwargs):
    global stream, writer
    stream = (folder / f"{phase}_requests.csv").open("w", newline="")
    writer = csv.writer(stream)
    writer.writerow(["time_ms", *columns, "predicted_class"])


@events.test_stop.add_listener
def finish(environment, **kwargs):
    stream.close()


class IrisUser(HttpUser):
    wait_time = between(0.5, 2.0)

    def send(self, values):
        result = self.client.post("/v1/predict", json=dict(zip(columns, values)))
        if result.status_code == 200:
            label = result.json()["predicted_class"]
            writer.writerow([time.time_ns() // 1000000, *values, label])

    @task(1)
    def send_normal_request(self):
        self.send([5.1, 3.5, 1.4, 0.2])

    if phase == "drift":
        @task(9)
        def send_drifted_request(self):
            noise = random.gauss(0, 0.5)
            self.send([12.4 + noise, 8.5, 15.0, 4.8 + noise])
