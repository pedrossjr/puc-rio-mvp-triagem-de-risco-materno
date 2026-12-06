from __future__ import annotations

from flask import Flask, jsonify, request
from flask_cors import CORS

from model_service import ModelService
from validation import validate_payload


def create_app(model_service: ModelService | None = None) -> Flask:
    app = Flask(__name__)
    # CORS liberado apenas para a demonstração local. Em produção, restrinja as origens.
    CORS(app, resources={r"/*": {"origins": "*"}})

    service = model_service or ModelService()
    app.config["MODEL_SERVICE"] = service

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "model_loaded": service.is_loaded})

    @app.get("/model-info")
    def model_info():
        return jsonify(service.info())

    @app.post("/predict")
    def predict():
        if not request.is_json:
            return (
                jsonify(
                    {
                        "error": "unsupported_media_type",
                        "message": "Envie o corpo com Content-Type: application/json.",
                    }
                ),
                415,
            )

        payload = request.get_json(silent=True)
        clean, errors = validate_payload(payload)
        if errors:
            return (
                jsonify(
                    {
                        "error": "validation_error",
                        "message": "Dados inválidos.",
                        "details": errors,
                    }
                ),
                400,
            )

        try:
            return jsonify(service.predict(clean))
        except Exception:
            # Não registramos o payload clínico; apenas a exceção para diagnóstico.
            app.logger.exception("Falha ao executar a predição")
            return (
                jsonify(
                    {
                        "error": "prediction_error",
                        "message": "Não foi possível calcular o risco.",
                    }
                ),
                500,
            )

    return app


app = create_app()


if __name__ == "__main__":
    # Debug desativado por padrão: evita expor o depurador interativo.
    app.run(host="127.0.0.1", port=5000, debug=False)
