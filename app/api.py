"""HTTP routes: health, readiness, model metadata, and predictions."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from flask import Blueprint, jsonify, request

from app.model import CLASS_NAMES, FEATURE_NAMES, ModelNotLoadedError, classifier
from app.schemas import ValidationError, parse_predict_payload

logger = logging.getLogger(__name__)

bp = Blueprint("api", __name__)

METRICS_PATH = Path(__file__).resolve().parent.parent / "models" / "metrics.json"


@bp.get("/")
def index() -> tuple[dict, int]:
    return {
        "service": "ml-cicd-pipeline",
        "endpoints": ["/health", "/ready", "/metadata", "/predict"],
    }, 200


@bp.get("/health")
def health() -> tuple[dict, int]:
    """Liveness — process is up. Used by Docker HEALTHCHECK."""
    return {"status": "ok"}, 200


@bp.get("/ready")
def ready() -> tuple[dict, int]:
    """Readiness — model is loaded and able to serve predictions."""
    if classifier.is_loaded:
        return {"status": "ready", "model_loaded": True}, 200
    return {"status": "not_ready", "model_loaded": False}, 503


@bp.get("/metadata")
def metadata() -> tuple[dict, int]:
    info: dict = {
        "features": list(FEATURE_NAMES),
        "classes": list(CLASS_NAMES),
        "model_loaded": classifier.is_loaded,
    }
    if METRICS_PATH.exists():
        try:
            info["metrics"] = json.loads(METRICS_PATH.read_text())
        except json.JSONDecodeError:
            logger.warning("metrics.json is malformed; ignoring.")
    return info, 200


@bp.post("/predict")
def predict():
    payload = request.get_json(silent=True)
    try:
        features = parse_predict_payload(payload)
    except ValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    try:
        result = classifier.predict(features)
    except ModelNotLoadedError as exc:
        return jsonify({"error": str(exc)}), 503

    return jsonify(result), 200
