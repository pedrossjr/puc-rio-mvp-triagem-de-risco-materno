from __future__ import annotations

import pytest

from app import create_app

VALID_PAYLOAD = {
    "age": 25,
    "systolic_bp": 130,
    "diastolic_bp": 80,
    "blood_sugar": 15.0,
    "body_temp": 98.0,
    "heart_rate": 86,
}


@pytest.fixture(scope="module")
def client():
    app = create_app()
    app.config.update(TESTING=True)
    with app.test_client() as test_client:
        yield test_client


def test_health_reports_model_loaded(client):
    response = client.get("/health")

    assert response.status_code == 200
    body = response.get_json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_model_info_exposes_contract_and_metrics(client):
    response = client.get("/model-info")

    assert response.status_code == 200
    body = response.get_json()
    assert body["model"]["name"]
    assert body["model"]["version"]
    assert body["metrics"]["accuracy"] > 0
    assert set(body["thresholds"]) == {
        "accuracy",
        "balanced_accuracy",
        "f1",
        "recall_high_risk",
        "roc_auc",
    }
    assert [feature["name"] for feature in body["features"]] == [
        "age",
        "systolic_bp",
        "diastolic_bp",
        "blood_sugar",
        "body_temp",
        "heart_rate",
    ]


def test_predict_returns_expected_contract(client):
    response = client.post("/predict", json=VALID_PAYLOAD)

    assert response.status_code == 200
    body = response.get_json()
    assert body["prediction"] in (0, 1)
    assert body["risk_level"] in ("high", "not_high")
    assert body["risk_label"] in ("Risco elevado", "Risco não elevado")
    assert 0.0 <= body["probability_high_risk"] <= 1.0
    assert set(body["probabilities"]) == {"not_high_risk", "high_risk"}
    assert body["probabilities"]["not_high_risk"] + body["probabilities"]["high_risk"] == pytest.approx(1.0)
    assert body["model"]["name"]
    assert "não substitui" in body["disclaimer"]


def test_predict_ignores_extra_fields(client):
    payload = {**VALID_PAYLOAD, "nome": "paciente", "campo_desconhecido": 123}

    response = client.post("/predict", json=payload)

    assert response.status_code == 200


def test_predict_rejects_missing_field(client):
    payload = dict(VALID_PAYLOAD)
    del payload["heart_rate"]

    response = client.post("/predict", json=payload)

    assert response.status_code == 400
    body = response.get_json()
    assert body["error"] == "validation_error"
    assert "heart_rate" in body["details"]


def test_predict_rejects_non_numeric_value(client):
    payload = {**VALID_PAYLOAD, "age": "vinte e cinco"}

    response = client.post("/predict", json=payload)

    assert response.status_code == 400
    body = response.get_json()
    assert body["error"] == "validation_error"
    assert "age" in body["details"]


def test_predict_rejects_boolean_value(client):
    payload = {**VALID_PAYLOAD, "age": True}

    response = client.post("/predict", json=payload)

    assert response.status_code == 400
    assert "age" in response.get_json()["details"]


def test_predict_rejects_out_of_range_value(client):
    payload = {**VALID_PAYLOAD, "systolic_bp": 500}

    response = client.post("/predict", json=payload)

    assert response.status_code == 400
    body = response.get_json()
    assert body["error"] == "validation_error"
    assert "systolic_bp" in body["details"]


def test_predict_rejects_non_json_content_type(client):
    response = client.post(
        "/predict",
        data="age=25",
        content_type="application/x-www-form-urlencoded",
    )

    assert response.status_code == 415
    body = response.get_json()
    assert body["error"] == "unsupported_media_type"


def test_predict_rejects_invalid_json_body(client):
    response = client.post(
        "/predict",
        data="{not valid json",
        content_type="application/json",
    )

    assert response.status_code == 400
    body = response.get_json()
    assert body["error"] == "validation_error"
    assert "body" in body["details"]
