from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from validation import DISCLAIMER, FEATURE_SPECS

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "maternal_health_risk_model.joblib"
DEFAULT_METRICS_PATH = BASE_DIR / "models" / "model_metrics.json"


class ModelService:
    """Carrega o pipeline treinado e concentra a lógica de predição."""

    def __init__(
        self,
        model_path: Path | str = DEFAULT_MODEL_PATH,
        metrics_path: Path | str = DEFAULT_METRICS_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.metrics_path = Path(metrics_path)
        self.model: Any | None = None
        self.metadata: dict[str, Any] = {}
        self.feature_names: list[str] = []
        self._load()

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def _load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Modelo não encontrado em {self.model_path}. "
                "Execute o notebook para gerar o artefato."
            )
        if not self.metrics_path.exists():
            raise FileNotFoundError(
                f"Metadados não encontrados em {self.metrics_path}. "
                "Execute o notebook para gerar o artefato."
            )

        self.metadata = json.loads(self.metrics_path.read_text(encoding="utf-8"))
        self.feature_names = list(self.metadata.get("features", []))

        expected_features = [spec["model_name"] for spec in FEATURE_SPECS.values()]
        if self.feature_names != expected_features:
            raise ValueError(
                "As features do modelo não correspondem ao contrato da API. "
                f"Esperado: {expected_features}. Encontrado: {self.feature_names}."
            )

        self.model = joblib.load(self.model_path)
        if not hasattr(self.model, "predict") or not hasattr(self.model, "predict_proba"):
            raise ValueError("O artefato carregado não é um classificador com predict_proba.")

    def _to_model_frame(self, payload: dict[str, float]) -> pd.DataFrame:
        row = {
            spec["model_name"]: payload[name]
            for name, spec in FEATURE_SPECS.items()
        }
        return pd.DataFrame([row], columns=self.feature_names)

    def predict(self, payload: dict[str, float]) -> dict[str, Any]:
        frame = self._to_model_frame(payload)
        probabilities = self.model.predict_proba(frame)[0]

        classes = getattr(self.model, "classes_", None)
        if classes is None:
            classes = self.model.named_steps["clf"].classes_

        class_list = [int(value) for value in classes]
        if 1 not in class_list:
            raise ValueError("O modelo não possui a classe positiva esperada (1).")

        high_index = class_list.index(1)
        probability_high = float(probabilities[high_index])
        prediction = int(self.model.predict(frame)[0])

        model_info = self.metadata.get("model", {})
        return {
            "prediction": prediction,
            "risk_level": "high" if prediction == 1 else "not_high",
            "risk_label": "Risco elevado" if prediction == 1 else "Risco não elevado",
            "probability_high_risk": round(probability_high, 4),
            "probabilities": {
                "not_high_risk": round(1.0 - probability_high, 4),
                "high_risk": round(probability_high, 4),
            },
            "model": {
                "name": model_info.get("name", "unknown"),
                "version": model_info.get("version", "unknown"),
            },
            "disclaimer": DISCLAIMER,
        }

    def info(self) -> dict[str, Any]:
        return {
            "model": self.metadata.get("model", {}),
            "target": self.metadata.get("target", {}),
            "features": [
                {
                    "name": name,
                    "label": spec["label"],
                    "unit": spec["unit"],
                    "min": spec["min"],
                    "max": spec["max"],
                }
                for name, spec in FEATURE_SPECS.items()
            ],
            "metrics": self.metadata.get("metrics", {}),
            "thresholds": self.metadata.get("thresholds", {}),
            "classes": self.metadata.get("classes", [0, 1]),
            "dataset": self.metadata.get("dataset", {}),
        }
