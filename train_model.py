"""Train the classifier and persist it to models/model.joblib.

Usage:
    python train_model.py
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.model import FEATURE_NAMES

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("train")

MODELS_DIR = Path(__file__).resolve().parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODELS_DIR / "model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

# Use only the 10 "mean" features to keep the API payload small and the
# feature set easy to document. Indices match sklearn's load_breast_cancer().
MEAN_FEATURE_INDICES = list(range(10))


def main() -> None:
    logger.info("Loading breast cancer dataset...")
    data = load_breast_cancer()
    X = data.data[:, MEAN_FEATURE_INDICES]
    y = data.target

    assert X.shape[1] == len(FEATURE_NAMES), (
        f"Feature count mismatch: dataset has {X.shape[1]} cols, "
        f"FEATURE_NAMES has {len(FEATURE_NAMES)}"
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )

    logger.info("Fitting LogisticRegression pipeline...")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    f1 = float(f1_score(y_test, y_pred))
    report = classification_report(
        y_test, y_pred, target_names=["malignant", "benign"], output_dict=True
    )

    logger.info("Accuracy: %.4f", acc)
    logger.info("F1     : %.4f", f1)

    joblib.dump(pipeline, MODEL_PATH)
    logger.info("Saved model -> %s", MODEL_PATH)

    metrics = {
        "accuracy": acc,
        "f1": f1,
        "classification_report": report,
        "n_train": int(X_train.shape[0]),
        "n_test": int(X_test.shape[0]),
        "feature_names": list(FEATURE_NAMES),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    logger.info("Saved metrics -> %s", METRICS_PATH)


if __name__ == "__main__":
    main()
