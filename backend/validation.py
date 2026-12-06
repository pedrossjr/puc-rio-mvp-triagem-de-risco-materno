from __future__ import annotations

import math
from typing import Any

DISCLAIMER = "Apoio à triagem; não substitui avaliação médica."

# Contrato público da API -> metadados de validação e nome da coluna no modelo.
FEATURE_SPECS: dict[str, dict[str, Any]] = {
    "age": {
        "model_name": "Age",
        "label": "Idade",
        "unit": "anos",
        "min": 10,
        "max": 70,
    },
    "systolic_bp": {
        "model_name": "SystolicBP",
        "label": "Pressão sistólica",
        "unit": "mmHg",
        "min": 60,
        "max": 200,
    },
    "diastolic_bp": {
        "model_name": "DiastolicBP",
        "label": "Pressão diastólica",
        "unit": "mmHg",
        "min": 40,
        "max": 140,
    },
    "blood_sugar": {
        "model_name": "BS",
        "label": "Glicemia",
        "unit": "mmol/L",
        "min": 1,
        "max": 30,
    },
    "body_temp": {
        "model_name": "BodyTemp",
        "label": "Temperatura corporal",
        "unit": "°F",
        "min": 90,
        "max": 110,
    },
    "heart_rate": {
        "model_name": "HeartRate",
        "label": "Frequência cardíaca",
        "unit": "bpm",
        "min": 30,
        "max": 180,
    },
}


def validate_payload(payload: Any) -> tuple[dict[str, float], dict[str, str]]:
    """Valida o corpo JSON e devolve (dados_limpos, erros_por_campo)."""
    if not isinstance(payload, dict):
        return {}, {"body": "envie um objeto JSON com os seis sinais vitais"}

    clean: dict[str, float] = {}
    errors: dict[str, str] = {}

    for name, spec in FEATURE_SPECS.items():
        if name not in payload:
            errors[name] = "campo obrigatório"
            continue

        value = payload[name]
        # bool é subclasse de int em Python; não deve ser aceito como número.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors[name] = "deve ser um número"
            continue

        number = float(value)
        if not math.isfinite(number):
            errors[name] = "deve ser um número finito"
            continue

        if not spec["min"] <= number <= spec["max"]:
            errors[name] = (
                f"deve estar entre {spec['min']} e {spec['max']} {spec['unit']}"
            )
            continue

        clean[name] = number

    return clean, errors
