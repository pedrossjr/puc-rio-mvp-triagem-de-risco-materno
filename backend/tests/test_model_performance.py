from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score,
)

BACKEND_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BACKEND_DIR / "models" / "maternal_health_risk_model.joblib"
METRICS_PATH = BACKEND_DIR / "models" / "model_metrics.json"
HOLDOUT_PATH = BACKEND_DIR / "data" / "holdout.csv"

FEATURES = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
TARGET = "target"


@pytest.fixture(scope="module")
def artifacts():
    assert MODEL_PATH.exists(), (
        f"Artefato ausente: {MODEL_PATH}. Execute o notebook para gerá-lo."
    )
    assert METRICS_PATH.exists(), (
        f"Metadados ausentes: {METRICS_PATH}. Execute o notebook para gerá-los."
    )
    assert HOLDOUT_PATH.exists(), (
        f"Holdout ausente: {HOLDOUT_PATH}. Execute o notebook para gerá-lo."
    )

    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    holdout = pd.read_csv(HOLDOUT_PATH)
    return model, metadata, holdout


def test_metadata_describes_the_api_contract(artifacts):
    _, metadata, _ = artifacts

    assert metadata["model"]["name"]
    assert metadata["model"]["version"]
    assert metadata["features"] == FEATURES
    assert metadata["classes"] == [0, 1]
    assert metadata["target"]["positive_class"] == 1
    assert set(metadata["thresholds"]) == {
        "accuracy",
        "balanced_accuracy",
        "f1",
        "recall_high_risk",
        "roc_auc",
    }


def test_holdout_has_expected_columns_and_classes(artifacts):
    _, _, holdout = artifacts

    assert list(holdout.columns) == FEATURES + [TARGET]
    assert len(holdout) > 0
    assert set(holdout[TARGET].unique()) == {0, 1}


def test_model_outputs_valid_probabilities(artifacts):
    model, _, holdout = artifacts

    probabilities = model.predict_proba(holdout[FEATURES])
    assert probabilities.shape == (len(holdout), 2)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0.0) & (probabilities <= 1.0)).all()
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def test_model_meets_deployment_thresholds(artifacts):
    """Gate de implantação: um modelo pior que os thresholds deve falhar no CI."""
    model, metadata, holdout = artifacts

    X = holdout[FEATURES]
    y = holdout[TARGET]
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    observed = {
        "accuracy": accuracy_score(y, predictions),
        "balanced_accuracy": balanced_accuracy_score(y, predictions),
        "f1": f1_score(y, predictions),
        "recall_high_risk": recall_score(y, predictions),
        "roc_auc": roc_auc_score(y, probabilities),
    }
    thresholds = metadata["thresholds"]

    failures = {
        metric: {
            "observado": round(float(value), 4),
            "minimo": thresholds[metric],
        }
        for metric, value in observed.items()
        if value < thresholds[metric]
    }

    assert not failures, f"Métricas abaixo do mínimo de implantação: {failures}"
