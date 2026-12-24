from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

import main

PAYLOAD = dict(sepal_length=5.1, sepal_width=3.5,
               petal_length=1.4, petal_width=0.2)


@pytest.fixture
def session():
    stub = MagicMock()
    stub.get_inputs.return_value = [SimpleNamespace(name="features")]
    stub.run.return_value = [np.array([0]), np.array([[0.9, 0.1, 0.0]])]
    return stub


@pytest.fixture
def client(monkeypatch, session):
    monkeypatch.setattr(main.ort, "InferenceSession", lambda *a, **k: session)
    with TestClient(main.app) as test_client:
        yield test_client
    assert main.app.state.session is None


def test_predict_success(client, session):
    response = client.post("/v1/predict", json=PAYLOAD)
    assert response.status_code == 200
    assert response.json() == {
        "predicted_class": 0, "probabilities": [0.9, 0.1, 0.0],
        "model_status": main.MODEL_STATUS,
    }
    features = session.run.call_args.args[1]["features"]
    assert features.shape == (1, 4)
    assert features.dtype == np.float32
    np.testing.assert_allclose(features, [[5.1, 3.5, 1.4, 0.2]])


@pytest.mark.parametrize("payload", [
    {}, {**PAYLOAD, "sepal_length": -5.1},
    {**PAYLOAD, "petal_width": 0},
    {**PAYLOAD, "petal_width": "string_data"},
    {**PAYLOAD, "petal_width": None},
    {**PAYLOAD, "unexpected": 1},
])
def test_predict_validation_error(client, session, payload):
    assert client.post("/v1/predict", json=payload).status_code == 422
    session.run.assert_not_called()


def test_metrics_only_include_valid_predictions(client):
    from prometheus_client.parser import text_string_to_metric_families

    def counts():
        response = client.get("/metrics")
        assert response.status_code == 200
        samples = [s for group in text_string_to_metric_families(response.text)
                   for s in group.samples]
        assert any(s.name == "inference_duration_seconds_bucket" and
                   s.labels["le"] == "+Inf" for s in samples)
        return (next(s.value for s in samples if s.name == "predictions_total"
                     and s.labels == dict(predicted_class="0", model_version=main.MODEL_STATUS)),
                next(s.value for s in samples if s.name == "inference_duration_seconds_count"))

    before = counts()
    assert client.post("/v1/predict", json={}).status_code == 422
    assert counts() == before
    assert client.post("/v1/predict", json=PAYLOAD).status_code == 200
    assert counts() == tuple(n + 1 for n in before)


def test_predict_malformed_json(client, session):
    response = client.post("/v1/predict", content="{broken",
                           headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    session.run.assert_not_called()


def test_health(client):
    assert client.get("/health").json()["status"] == "ready"


def test_unloaded_model():
    with TestClient(main.app) as client:
        main.app.state.session = None
        assert client.get("/health").status_code == 503
        assert client.post("/v1/predict", json=PAYLOAD).status_code == 503


@pytest.mark.integration
def test_real_model():
    with TestClient(main.app) as client:
        response = client.post("/v1/predict", json=PAYLOAD)
        assert response.status_code == 200
        result = response.json()
        assert result["predicted_class"] == 0
        assert len(result["probabilities"]) == 3
        assert all(-1e-6 <= p <= 1 + 1e-6 for p in result["probabilities"])
        assert sum(result["probabilities"]) == pytest.approx(1, abs=1e-5)
