"""Model loading + inference wrapper.

The classifier is a scikit-learn pipeline trained by ``train_model.py`` on the
breast-cancer dataset (binary classification: malignant vs benign).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = MODELS_DIR / "model.joblib"

# Order must match training feature order. Kept here so the API can validate
# incoming payloads without loading sklearn just for the column names.
FEATURE_NAMES: tuple[str, ...] = (
    "mean_radius",
    "mean_texture",
    "mean_perimeter",
    "mean_area",
    "mean_smoothness",
    "mean_compactness",
    "mean_concavity",
    "mean_concave_points",
    "mean_symmetry",
    "mean_fractal_dimension",
)

CLASS_NAMES: tuple[str, ...] = ("malignant", "benign")


class ModelNotLoadedError(RuntimeError):
    """Raised when predict() is called before the model is loaded."""


class Classifier:
    """Thin wrapper around the persisted sklearn pipeline."""

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        self.model_path = model_path
        self._pipeline: Any | None = None

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None

    def load(self) -> None:
        if self._pipeline is not None:
            return
        if not self.model_path.exists():
            logger.warning("Model file %s not found; skipping load", self.model_path)
            return
        logger.info("Loading model from %s", self.model_path)
        self._pipeline = joblib.load(self.model_path)

    def predict(self, features: list[float]) -> dict[str, Any]:
        if self._pipeline is None:
            raise ModelNotLoadedError(
                f"Model not loaded. Train it first: python train_model.py "
                f"(expected at {self.model_path})"
            )
        x = np.asarray(features, dtype=float).reshape(1, -1)
        proba = self._pipeline.predict_proba(x)[0]
        idx = int(np.argmax(proba))
        return {
            "label": CLASS_NAMES[idx],
            "label_index": idx,
            "confidence": float(proba[idx]),
            "probabilities": {CLASS_NAMES[i]: float(p) for i, p in enumerate(proba)},
        }


# Module-level singleton so the Flask app and tests share state.
classifier = Classifier()
