"""Lightweight request validation (no pydantic dep needed)."""

from __future__ import annotations

from app.model import FEATURE_NAMES


class ValidationError(ValueError):
    """Raised when an incoming payload fails validation."""


def parse_predict_payload(payload: object) -> list[float]:
    """Validate a /predict payload and return the feature vector.

    Accepts either:
      {"features": [v1, v2, ...]}                 (positional)
      {"features": {"mean_radius": v1, ...}}      (keyed by name)
    """
    if not isinstance(payload, dict):
        raise ValidationError("Request body must be a JSON object.")

    if "features" not in payload:
        raise ValidationError("Missing required field 'features'.")

    features = payload["features"]
    expected = len(FEATURE_NAMES)

    if isinstance(features, list):
        if len(features) != expected:
            raise ValidationError(f"Expected {expected} features, got {len(features)}.")
        values = features
    elif isinstance(features, dict):
        missing = [name for name in FEATURE_NAMES if name not in features]
        if missing:
            raise ValidationError(f"Missing feature(s): {', '.join(missing)}.")
        values = [features[name] for name in FEATURE_NAMES]
    else:
        raise ValidationError("'features' must be a list or an object.")

    try:
        return [float(v) for v in values]
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"All features must be numeric: {exc}") from exc
