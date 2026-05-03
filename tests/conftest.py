"""Shared pytest fixtures.

The model is trained once per test session into a tmp directory and the
classifier singleton is repointed at it. Tests stay deterministic and don't
depend on a pre-existing models/model.joblib.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pytest
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app import create_app
from app.model import classifier


@pytest.fixture(scope="session")
def trained_model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out_dir = tmp_path_factory.mktemp("models")
    out_path = out_dir / "model.joblib"

    data = load_breast_cancer()
    X = data.data[:, :10]
    y = data.target

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    pipeline.fit(X, y)
    joblib.dump(pipeline, out_path)
    return out_path


@pytest.fixture
def app(trained_model_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Reset the classifier singleton so create_app() loads our test model.
    classifier._pipeline = None
    monkeypatch.setattr(classifier, "model_path", trained_model_path)
    flask_app = create_app()
    flask_app.config.update(TESTING=True)
    yield flask_app
    classifier._pipeline = None


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def sample_features() -> list[float]:
    """A representative benign sample (first benign row of the dataset)."""
    data = load_breast_cancer()
    benign_idx = int((data.target == 1).nonzero()[0][0])
    return list(map(float, data.data[benign_idx, :10]))
